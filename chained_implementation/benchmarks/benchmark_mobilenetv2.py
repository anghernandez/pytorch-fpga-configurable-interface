"""Benchmark experimental MobileNetV2 Chained (FP32, Kria KV260).

Ejecutar desde la raíz de chained_implementation:
  PYTHONPATH=.:src/python python3 benchmarks/benchmark_mobilenetv2.py

El perfilado detallado de inferencia se activa únicamente con --profile-xrt.
La construcción inicial se perfila aparte, en todos los modos. El calentamiento
se realiza sin perfilado ni monitoreo.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import statistics
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch
import torchvision
from PIL import Image
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

import fpga_dag
from fpga_graph import FpgaGraph
from models.FpgaMobileNetV2 import FpgaMobileNetV2

ORIGINAL_XCLBIN_SHA = "4629c2195fd13fd7a2605c387d47feaa7077aa828d7517dc271dc791aa958571"
BASELINE_WEIGHTS_SHA = "bdbc66464578c49ec8cd0e7e51e28b7c8b3c2aba5a05619b88e303927c300a47"
CLASSES = 1000

class ResourceMonitor:
    def __init__(self, interval=0.05):
        self.interval = interval
        self.process = psutil.Process()
        self.stop_event = threading.Event()
        self.samples = []
        self.errors = []

        self.power_path = None

        for directory in Path("/sys/class/hwmon").glob("hwmon*"):
            name = directory / "name"

            if (
                name.exists()
                and name.read_text().strip() == "ina260_u14"
            ):
                candidate = directory / "power1_input"

                if candidate.exists():
                    self.power_path = candidate
                    break

        if self.power_path is None:
            raise RuntimeError("No se encontró el sensor ina260_u14.")

    def sample(self):
        power_w = float(
            self.power_path.read_text().strip()
        ) / 1_000_000

        rss_mib = self.process.memory_info().rss / (1024 ** 2)

        self.samples.append((
            time.perf_counter(),
            power_w,
            rss_mib
        ))

    def worker(self):
        while not self.stop_event.wait(self.interval):
            try:
                self.sample()
            except Exception as error:
                self.errors.append(str(error))
                break

    def start(self):
        self.sample()
        self.cpu_start = self.process.cpu_times()
        self.wall_start = time.perf_counter()

        self.thread = threading.Thread(
            target=self.worker,
            daemon=True
        )
        self.thread.start()

    def stop(self):
        wall_end = time.perf_counter()
        cpu_end = self.process.cpu_times()

        self.stop_event.set()
        self.thread.join()
        self.sample()

        if self.errors:
            raise RuntimeError(
                "Error de monitoreo: " + "; ".join(self.errors)
            )

        duration = self.samples[-1][0] - self.samples[0][0]

        # Energía estimada sobre la ventana de monitoreo.
        energy_j = sum(
            (second[0] - first[0])
            * (first[1] + second[1]) / 2
            for first, second in zip(
                self.samples,
                self.samples[1:]
            )
        )

        cpu_seconds = (
            cpu_end.user + cpu_end.system
            - self.cpu_start.user - self.cpu_start.system
        )

        cpu_percent = (
            100 * cpu_seconds / (wall_end - self.wall_start)
        )
        logical_cpus = psutil.cpu_count(logical=True) or 1

        return {
            "monitor_window_seconds": duration,
            "power_som_mean_w": energy_j / duration,
            "power_som_peak_sampled_w": max(
                sample[1] for sample in self.samples
            ),
            "energy_som_monitor_j": energy_j,
            "cpu_process_percent": cpu_percent,
            "cpu_process_machine_percent": (
                cpu_percent / logical_cpus
            ),
            "rss_mean_sampled_mib": statistics.mean(
                sample[2] for sample in self.samples
            ),
            "rss_peak_sampled_mib": max(
                sample[2] for sample in self.samples
            ),
            "monitor_samples": len(self.samples)
        }


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def save_rows(path, rows):
    if not rows:
        return
    # Escritura atómica: conservar el último archivo completo si hay un fallo.
    tmp = path.with_name(path.name + ".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def save_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def percentile(values, q):
    values = sorted(values)
    i = (len(values) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return values[lo] + (values[hi] - values[lo]) * (i - lo)


def stats(values):
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values), "max": max(values),
        "p50": percentile(values, 0.50), "p95": percentile(values, 0.95),
        "count": len(values),
    }


def summarize_runs(rows):
    exclude = {"repetition", "batch_size", "images", "batches", "padded_images",
               "inflight_batches", "same_predictions_as_first"}
    return {
        key: stats([row[key] for row in rows])
        for key, val in rows[0].items()
        if key not in exclude and type(val) in (int, float)
        and all(type(row.get(key)) in (int, float) for row in rows)
    }


def summarize_operations(rows, metrics, by_node=False, wall_ms=None):
    groups = defaultdict(list)
    for row in rows:
        key = (row["operation"], row["node_id"]) if by_node else (row["operation"],)
        groups[key].append(row)
    output = []
    for key, group in sorted(groups.items()):
        result = {"operation": key[0], "samples": len(group)}
        if by_node:
            result["node_id"] = key[1]
        for metric in metrics:
            if all(metric in row for row in group):
                values = [float(row[metric]) for row in group]
                result.update({f"{metric}_{k}": v for k, v in stats(values).items()})
                # En pipeline esta suma es trabajo acumulado, NO tiempo de pared.
                result[f"{metric}_sum"] = sum(values)
        if wall_ms is not None:
            for metric in ("node_ms", "wrapper_ms", "launch_ms", "wait_ms"):
                if f"{metric}_sum" in result:
                    result[f"{metric}_percent_total"] = 100 * result[f"{metric}_sum"] / wall_ms
        output.append(result)
    return output


SEQUENTIAL_METRICS = ("node_ms", "wrapper_ms", "node_preparation_ms", "completion_ms",
                      "launch_ms", "wait_ms", "launch_count", "wait_count",
                      "wrapper_residual_ms")
PIPELINE_METRICS = ("queue_ms", "preparation_ms", "launch_ms", "wait_ms",
                    "mutex_acquire_ms", "mutex_held_ms", "completion_ms", "latency_ms")


def export_profile(mode, path):
    if mode == "sequential":
        fpga_dag.export_sequential_profiles(str(path))
    else:
        fpga_dag.export_pipeline_profiles(str(path))


def collect_runtime_profile(directory, repetition, batches, input_bytes, output_bytes, reuse_delta):
    """Lee estadísticas de una sola repetición, fuera de la región medida."""
    runtime = fpga_dag.runtime_profile()
    transfers = fpga_dag.transfer_profile()
    if runtime["parameters"]["loaded"] or runtime["graph_finalizations"]:
        raise RuntimeError("Se recargaron parámetros o se finalizó el DAG durante la inferencia")
    if runtime["buffers"]["reused"] != reuse_delta:
        raise RuntimeError("Contadores de reutilización inconsistentes")
    metrics = {f"bo_{key}": value for key, value in runtime["buffers"].items()}
    save_json(directory / f"runtime_profile_rep{repetition}.json", runtime)
    for direction, key, expected_bytes in (("h2d", "uploads", input_bytes),
                                           ("d2h", "downloads", output_bytes)):
        samples = transfers[key]
        if len(samples) != batches or sum(r["logical_bytes"] for r in samples) != expected_bytes:
            raise RuntimeError(f"Transferencias {direction} inconsistentes")
        for sample in samples:
            if sample["bo_capacity_bytes"] < sample["logical_bytes"]:
                raise RuntimeError("Capacidad BO inferior al tamaño lógico")
            if any(not math.isfinite(v) or v < 0 for k, v in sample.items() if k != "id"):
                raise RuntimeError("Métrica de transferencia inválida")
        save_rows(directory / f"{direction}_rep{repetition}.csv", [
            {"repetition": repetition, "batch_index": i, **sample}
            for i, sample in enumerate(samples)])
        metrics[f"{direction}_calls"] = len(samples)
        for field in ("logical_bytes", "bo_capacity_bytes", "preparation_ms", "allocation_ms",
                      "copy_ms", "sync_ms", "release_ms", "total_ms"):
            metrics[f"{direction}_{field}_sum"] = sum(r[field] for r in samples)
    return metrics


def process_profile(directory, repetition, mode, batch_size, valid_counts, operation_count, elapsed):
    path = directory / f"{mode}_profile_rep{repetition}.csv"
    export_profile(mode, path)
    if not path.is_file():
        raise RuntimeError("El runtime no generó el perfil esperado")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_batch = defaultdict(list)
    typed = []
    for row in rows:
        parsed = {
            key: (int(val) if key in ("batch_id", "node_id", "launch_count", "wait_count")
                  else val if key == "operation" else float(val))
            for key, val in row.items()
        }
        for key, val in parsed.items():
            if isinstance(val, float) and (not math.isfinite(val) or val < 0):
                raise RuntimeError(f"Métrica de runtime inválida: {key}={val}")
        if mode == "sequential":
            if parsed.get("launch_count") != 1 or parsed.get("wait_count") != 1:
                raise RuntimeError("Se esperaba un lanzamiento y una espera por nodo")
            parsed["wrapper_residual_ms"] = (parsed["wrapper_ms"] - parsed["launch_ms"] - parsed["wait_ms"])
            # El CSV de C++ redondea los tiempos: no ocultar pequeñas diferencias de redondeo.
        parsed["repetition"] = repetition
        by_batch[parsed["batch_id"]].append(parsed)
        typed.append(parsed)
    if set(by_batch) != set(range(len(valid_counts))):
        raise RuntimeError("Cantidad o IDs de batches incorrectos en perfil")
    batch_rows = []
    for idx, group in sorted(by_batch.items()):
        if len(group) != operation_count or set(r["node_id"] for r in group) != set(range(operation_count)):
            raise RuntimeError(f"Batch {idx}: nodos incorrectos en perfil")
        result = {"repetition": repetition, "batch_index": idx,
                  "batch_size": batch_size, "valid_images": valid_counts[idx],
                  "operation_count": len(group)}
        if mode == "sequential":
            # Las columnas de grafo están repetidas en todas las filas del batch.
            for metric in ("validation_ms", "preparation_ms", "closing_ms", "total_ms"):
                values = {r[metric] for r in group}
                if len(values) != 1:
                    raise RuntimeError(f"Batch {idx}: {metric} inconsistente")
                result[metric] = values.pop()
            result["node_ms_sum"] = sum(r["node_ms"] for r in group)
            result["wrapper_ms_sum"] = sum(r["wrapper_ms"] for r in group)
            result["node_preparation_ms_sum"] = sum(r["node_preparation_ms"] for r in group)
            result["completion_ms_sum"] = sum(r["completion_ms"] for r in group)
            for metric in ("launch_ms", "wait_ms", "launch_count", "wait_count", "wrapper_residual_ms"):
                result[f"{metric}_sum"] = sum(r[metric] for r in group)
            if result["total_ms"] <= 0:
                raise RuntimeError("Tiempo de grafo no positivo")
            result["throughput_graph_images_s"] = valid_counts[idx] * 1000 / result["total_ms"]
        else:
            # pipeline_total_ms pertenece a toda la sesión, no a un batch.
            # No se presenta como latencia individual ni se suma entre nodos.
            result["node_latency_ms_sum_not_walltime"] = sum(r["latency_ms"] for r in group)
        batch_rows.append(result)
    save_rows(directory / f"xrt_layers_rep{repetition}.csv", typed)
    save_rows(directory / f"xrt_batches_rep{repetition}.csv", batch_rows)
    metrics = SEQUENTIAL_METRICS if mode == "sequential" else PIPELINE_METRICS
    wall_ms = elapsed * 1000 if mode == "sequential" else None
    save_rows(directory / f"xrt_operations_rep{repetition}.csv",
              summarize_operations(typed, metrics, wall_ms=wall_ms))
    save_rows(directory / f"xrt_nodes_rep{repetition}.csv",
              summarize_operations(typed, metrics, by_node=True, wall_ms=wall_ms))
    return typed, batch_rows


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=root / "weights/mobilenetv2_imagenet1k_v1.pth")
    parser.add_argument("--data", type=Path, default=root / "test_images/imagenet128")
    parser.add_argument("--expected-operations", type=int, default=None,
                        help="Cantidad de nodos esperada, una vez verificada.")
    parser.add_argument("--expected-xclbin-sha256", default=ORIGINAL_XCLBIN_SHA,
                        help="Hash del xclbin de la versión experimental elegida.")
    parser.add_argument("--limit", "--images", dest="images", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--inflight-batches", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rest", type=float, default=5.0)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--mode", choices=("sequential", "pipeline", "both"), default="sequential")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--profile-xrt", action="store_true",
                        help="Activar y exportar perfiles personalizados de inferencia.")
    args = parser.parse_args()
    if min(args.images, args.batch_size, args.repeats, args.threads, args.inflight_batches) < 1:
        parser.error("Imágenes, batch, repeticiones, hilos e inflight deben ser positivos")
    if args.warmup < 0 or not math.isfinite(args.rest) or args.rest < 0:
        parser.error("Calentamiento y descanso inválidos")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("Tolerancia inválida")
    if args.images % args.batch_size:
        parser.error("Para comparar con Baseline, images debe ser múltiplo de batch-size")
    if args.expected_operations is not None and args.expected_operations < 1:
        parser.error("--expected-operations debe ser positivo")
    torch.set_num_threads(args.threads)
    measurement_mode = ("xrt_profile_monitored" if args.monitor and args.profile_xrt
                        else "xrt_profile" if args.profile_xrt
                        else "monitored" if args.monitor else "timing")
    modes = ["sequential", "pipeline"] if args.mode == "both" else [args.mode]
    required_api = ("set_profiling_enabled", "profiling_enabled", "reset_runtime_profile",
                    "runtime_profile", "initialization_profile", "transfer_profile", "pooled_buffer_count")
    missing = [name for name in required_api if not callable(getattr(fpga_dag, name, None))]
    if missing:
        raise RuntimeError(f"Módulo fpga_dag desactualizado: faltan {missing}; archivo={fpga_dag.__file__}")

    xclbin = Path("/lib/firmware/xilinx/fpga_accelerators/fpga_kernels.xclbin")
    xclbin_sha = sha256_file(xclbin)
    if xclbin_sha != args.expected_xclbin_sha256.lower():
        raise RuntimeError(f"xclbin inesperado: {xclbin_sha}; esperado: {args.expected_xclbin_sha256}")
    data_dir = args.data.resolve()
    labels_path = data_dir / "labels.csv"
    weights_path = args.weights.resolve()
    weights_sha = sha256_file(weights_path)
    if weights_sha != BASELINE_WEIGHTS_SHA:
        raise RuntimeError(f"Pesos distintos de los verificados para Baseline: {weights_sha}")
    labels_sha = sha256_file(labels_path)
    with labels_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"image", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("labels.csv debe contener image,label")
        records = [{"image": row["image"], "label": int(row["label"])} for row in reader]
    if args.images > len(records):
        parser.error("La cantidad solicitada supera las imágenes disponibles")
    records = records[:args.images]
    if len({r["image"] for r in records}) != args.images:
        raise ValueError("Nombres de imágenes duplicados")
    baseline_data = root.parent / "baseline/test_images/imagenet128"
    baseline_labels = baseline_data / "labels.csv"
    baseline_labels_sha = sha256_file(baseline_labels) if baseline_labels.is_file() else None
    if baseline_labels_sha is not None and baseline_labels_sha != labels_sha:
        raise RuntimeError("labels.csv difiere de Baseline")
    baseline_match = True if baseline_labels_sha is not None else None
    if baseline_match is None:
        print("ADVERTENCIA: no se encontró el manifiesto Baseline para comprobar imágenes", flush=True)
    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()
    print(f"Preparando {args.images} imágenes; batch={args.batch_size}", flush=True)
    memory_before = psutil.virtual_memory().available
    try:
        cma_memory = {line.split(":", 1)[0]: int(line.split()[1]) * 1024
                      for line in Path("/proc/meminfo").read_text().splitlines()
                      if line.startswith(("CmaTotal:", "CmaFree:"))}
    except (OSError, ValueError, IndexError):
        cma_memory = {}
    # Una sola reserva para las imágenes, sin duplicar el conjunto al apilarlo.
    images = torch.empty((args.images, 3, 224, 224), dtype=torch.float32)
    manifest = []
    for i, record in enumerate(records):
        if not 0 <= record["label"] < CLASSES:
            raise ValueError(f"Etiqueta inválida: {record}")
        image_path = data_dir / record["image"]
        image_sha = sha256_file(image_path)
        if baseline_match is not None and sha256_file(baseline_data / record["image"]) != image_sha:
            raise RuntimeError(f"Imagen distinta de Baseline: {record['image']}")
        with Image.open(image_path) as image:
            tensor = preprocess(image.convert("RGB"))
        if tuple(tensor.shape) != (3, 224, 224) or tensor.dtype != torch.float32:
            raise RuntimeError("Forma o precisión de imagen incorrecta")
        images[i].copy_(tensor)
        manifest.append({"dataset_index": i, "image": record["image"],
                         "true_label": record["label"], "sha256": image_sha,
                         "normalized_fp32_sha256": sha256_tensor(tensor)})
    labels = torch.tensor([r["label"] for r in records], dtype=torch.long)
    input_batches = list(images.split(args.batch_size))
    valid_counts = [batch.shape[0] for batch in input_batches]
    print("Calculando referencia PyTorch fuera del cronómetro...", flush=True)
    reference = mobilenet_v2(weights=None).cpu().eval()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    reference.load_state_dict(state, strict=True)
    del state
    with torch.inference_mode():
        expected = torch.cat([reference(batch) for batch in input_batches])
    if tuple(expected.shape) != (args.images, CLASSES) or not torch.isfinite(expected).all().item():
        raise RuntimeError("Referencia PyTorch inválida")
    prediction_pytorch = expected.argmax(dim=1)
    accuracy_pytorch = 100 * prediction_pytorch.eq(labels).sum().item() / args.images
    fpga_model = FpgaMobileNetV2(num_classes=CLASSES).eval()
    fpga_model.load_pytorch_weights(reference)
    del reference
    print(f"Accuracy PyTorch: {accuracy_pytorch:.2f}%", flush=True)
    print(f"Memoria disponible antes del DAG: {psutil.virtual_memory().available / 2**20:.1f} MiB", flush=True)
    if args.batch_size >= 32:
        print("ADVERTENCIA: verificar capacidad de BO/CMA con una prueba reducida antes de la corrida oficial", flush=True)
    # Registrar versión instalada sin depender de xclbinutil.
    try:
        xrt_packages = subprocess.check_output(["dpkg-query", "-W", "-f=${Package} ${Version}\\n", "xrt"],
                                               text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        xrt_packages = None
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dirs = {mode: root / "results/mobilenetv2"
                / f"{run_id}_b{args.batch_size}_{mode}_{measurement_mode}" for mode in modes}
    results = {mode: [] for mode in modes}
    all_profiles = {mode: [] for mode in modes}
    all_batch_times = {mode: [] for mode in modes}
    python_rows = {mode: [] for mode in modes}
    warmup_rows = {mode: [] for mode in modes}
    first_predictions = {}
    first_node_types = {}
    for directory in run_dirs.values():
        directory.mkdir(parents=True, exist_ok=False)
        save_rows(directory / "image_manifest.csv", manifest)
        save_json(directory / "classes.json", weights.meta["categories"])

    try:
        example_input = torch.zeros_like(input_batches[0])
        with torch.inference_mode():
            build_start = time.perf_counter()
            graph = FpgaGraph(profiling_enabled=True).build(fpga_model, example_input)
            build_elapsed = time.perf_counter() - build_start
        operation_count = graph._counter
        parameter_count = graph._parameter_counter
        persistent_count = fpga_dag.buffer_count()
        if (operation_count <= 0 or parameter_count <= 0 or persistent_count != parameter_count
                or (args.expected_operations is not None and operation_count != args.expected_operations)):
            raise RuntimeError(f"DAG inesperado: nodos={operation_count}, "
                               f"parámetros={parameter_count}, buffers={persistent_count}")
        params = []
        for name, array, kernel, index, key in graph._pending_parameters:
            params.append({"parameter_id": name, "role": key[1], "kernel": kernel,
                           "argument_index": index, "elements": int(array.size),
                           "logical_bytes": int(array.nbytes)})
        if len(params) != parameter_count:
            raise RuntimeError("Cantidad de parámetros pendientes inconsistente")
        del example_input
        build_runtime = fpga_dag.runtime_profile()
        build_python = graph.build_profile()
        if build_runtime["parameters"]["loaded"] != parameter_count or build_runtime["graph_finalizations"] != 1:
            raise RuntimeError("Estadísticas de construcción inconsistentes")
        if build_runtime["parameters"]["logical_bytes"] != sum(p["logical_bytes"] for p in params):
            raise RuntimeError("Bytes de parámetros inconsistentes")
        setup = {
            "initialization_profile_ms": fpga_dag.initialization_profile(),
            "python_build_profile_ms": {key: value * 1000 for key, value in build_python.items()},
            "runtime_build_profile": build_runtime,
            "graph_build_including_initial_parameter_load_ms": build_elapsed * 1000,
            "initialization_xrt_may_be_included": True,
            "operation_count": operation_count,
            "persistent_buffers": persistent_count,
            "parameter_count": parameter_count,
            "initial_parameter_logical_bytes": sum(p["logical_bytes"] for p in params),
            "initial_parameter_copy_calls_expected": parameter_count,
            "initial_parameter_h2d_calls_expected": parameter_count,
            "note": "Perfiles anidados: no sumar tiempos Python, runtime y parámetros entre sí. Inicialización XRT incluida en build si se creó allí el singleton."
        }
        input_bytes = sum(batch.numel() * batch.element_size() for batch in input_batches)
        output_bytes = args.images * CLASSES * 4
        logical_movement = {
            "input_copy_calls_expected": len(input_batches),
            "output_copy_calls_expected": len(input_batches),
            "h2d_calls_expected": len(input_batches),
            "d2h_calls_expected": len(input_batches),
            "input_logical_bytes": input_bytes,
            "output_logical_bytes": output_bytes,
            "parameter_copy_calls_during_inference_expected": 0,
            "intermediate_host_sync_calls_expected": 0,
            "note": "Deducido del código revisado; no es un contador de hardware. "
                    "Los BO reutilizados pueden tener mayor capacidad que el tensor."
        }
        print(f"DAG: {operation_count} nodos; {parameter_count} parámetros; "
              f"build: {build_elapsed * 1000:.3f} ms", flush=True)
        print(f"Accuracy PyTorch: {accuracy_pytorch:.2f}%", flush=True)
        for mode, directory in run_dirs.items():
            config = {
                "model": "MobileNetV2", "implementation": "fpga_chained",
                "execution_mode": mode, "measurement_mode": measurement_mode,
                "requested_execution_mode": args.mode,
                "fpga_module": str(fpga_dag.__file__),
                "fpga_module_sha256": sha256_file(fpga_dag.__file__),
                "xclbin_path": str(xclbin), "xclbin_sha256": xclbin_sha,
                "torch_version": str(torch.__version__),
                "weights_path": str(args.weights.resolve()), "weights_sha256": weights_sha,
                "baseline_weights_sha256": BASELINE_WEIGHTS_SHA,
                "baseline_weights_match": weights_sha == BASELINE_WEIGHTS_SHA,
                "baseline_images_match": baseline_match,
                "baseline_labels_csv_sha256": baseline_labels_sha,
                "dataset": "ImageNet128", "data_path": str(data_dir),
                "dataset_directory": str(data_dir), "labels_csv_sha256": labels_sha,
                "indices": list(range(args.images)),
                "image_manifest_sha256": sha256_file(directory / "image_manifest.csv"),
                "sample_order": "First rows of labels.csv, without shuffling",
                "preprocessing": str(preprocess),
                "weight_reference": "MobileNet_V2_Weights.IMAGENET1K_V1",
                "torchvision_version": str(torchvision.__version__),
                "python_version": platform.python_version(), "platform": platform.platform(),
                "xrt_package_version": xrt_packages,
                "expected_xclbin_sha256": args.expected_xclbin_sha256.lower(),
                "available_memory_before_input_bytes": memory_before,
                "cma_memory_before_input_bytes": cma_memory,
                "os_release": platform.freedesktop_os_release() if hasattr(platform, "freedesktop_os_release") else None,
                "expected_operations_per_batch": args.expected_operations,
                "precision": "FP32", "batch_size": args.batch_size,
                "images": args.images, "batches": len(input_batches), "padded_images": 0,
                "repeats": args.repeats, "threads": torch.get_num_threads(),
                "interop_threads": torch.get_num_interop_threads(),
                "warmup_full_passes": args.warmup, "rest_seconds": args.rest,
                "inflight_batches": args.inflight_batches if mode == "pipeline" else None,
                "accuracy_pytorch_percent": accuracy_pytorch, "tolerance": args.tolerance,
                "monitor": args.monitor,
                "monitor_interval_seconds": 0.05 if args.monitor else None,
                "power_scope": "Kria SOM; ina260_u14" if args.monitor else None,
                "cpu_scope": "Proceso benchmark, incluido hilo de monitoreo" if args.monitor else None,
                "memory_scope": "RSS del proceso; valores muestreados" if args.monitor else None,
                "energy_scope": "Ventana de monitoreo que rodea la inferencia" if args.monitor else None,
                "profile_xrt": args.profile_xrt,
                "runtime_custom_profile_recording_actual": args.profile_xrt,
                "python_internal_profile_recording_actual": args.profile_xrt,
                "timing_without_internal_profile": not args.profile_xrt,
                "build_profile_enabled": True,
                "warmup_profile_enabled": False,
                "profile_scope_note": "Se desactiva el perfilado detallado, no los relojes funcionales del pipeline ni el cronómetro externo.",
                "timing_scope": "graph.run_batches; incluye preparación, upload, "
                                "ejecución, download y conversión; excluye build y validación",
                "graph_build_ms": build_elapsed * 1000,
                "operation_count": operation_count, "parameter_count": parameter_count,
                "persistent_buffers": persistent_count,
                "graph_build_shared_between_modes": args.mode == "both",
                "batch_latency_scope": "Tiempo de grafo C++ por batch solo en sequential con profile-xrt; en timing se informa el promedio amortizado de pared.",
                "missing_metrics": ["latencia interna IP FPGA", "tráfico físico de memoria",
                                    "latencia individual por batch en timing sin instrumentación"],
                "transfer_scope_note": "sync mide la llamada XRT desde el host; capacidad BO no equivale a tráfico físico medido.",
            }
            save_json(directory / "config.json", config)
            save_json(directory / "graph_setup.json", setup)
            save_json(directory / "logical_movement.json", logical_movement)
            save_rows(directory / "parameters.csv", params)
            print(f"{mode}: {directory}", flush=True)

        def evaluate(mode, warmup):
            monitor = ResourceMonitor(interval=0.05) if args.monitor and not warmup else None
            resources = {}
            reuse_before = fpga_dag.reuse_count()
            with torch.inference_mode():
                if monitor is not None:
                    monitor.start()
                try:
                    begin = time.perf_counter()
                    outputs = graph.run_batches(input_batches, mode=mode,
                                                max_inflight=args.inflight_batches)
                    elapsed = time.perf_counter() - begin
                finally:
                    if monitor is not None:
                        resources = monitor.stop()
                reuse_after = fpga_dag.reuse_count()
                if len(outputs) != len(input_batches):
                    raise RuntimeError("Cantidad incorrecta de salidas")
                if any(tuple(output.shape) != (args.batch_size, CLASSES) for output in outputs):
                    raise RuntimeError("Forma de salida incorrecta")
                if fpga_dag.buffer_count() != persistent_count:
                    raise RuntimeError("Quedaron buffers temporales activos")
                actual = torch.cat(outputs)
                if actual.shape != expected.shape or not torch.isfinite(actual).all().item():
                    raise RuntimeError("Salida FPGA inválida")
                difference = actual.to(torch.float64) - expected.to(torch.float64)
                maximum = difference.abs().max().item()
                outside = difference.abs().amax(dim=1).gt(args.tolerance).sum().item()
                rmse = difference.square().mean().sqrt().item()
                predictions = actual.argmax(dim=1)
                if outside:
                    raise RuntimeError(f"{mode}: {outside} imágenes fuera de tolerancia; "
                                       f"máximo={maximum:.6e}")
            return elapsed, predictions, rmse, maximum, resources, monitor, reuse_after - reuse_before

        for round_index in range(args.warmup + args.repeats):
            warmup = round_index < args.warmup
            repetition = round_index + 1 if warmup else round_index - args.warmup + 1
            ordered_modes = modes if round_index % 2 == 0 else modes[::-1]
            for mode in ordered_modes:
                directory = run_dirs[mode]
                if not warmup or round_index > 0 or mode != ordered_modes[0]:
                    time.sleep(args.rest)
                # Reiniciar estadísticas sin vaciar el pool ni los parámetros persistentes.
                graph.set_profiling_enabled(args.profile_xrt and not warmup)
                if fpga_dag.profiling_enabled() != (args.profile_xrt and not warmup):
                    raise RuntimeError("El control del perfilado no coincide con el modo solicitado")
                fpga_dag.reset_runtime_profile()
                pool_before = fpga_dag.pooled_buffer_count()
                print(f"{'Warmup' if warmup else 'Rep'} {repetition} | {mode} | iniciando {args.images} imágenes", flush=True)
                elapsed, predictions, rmse, maximum, resources, monitor, reuse_delta = evaluate(mode, warmup)
                pool_after = fpga_dag.pooled_buffer_count()
                if not warmup and pool_after != pool_before:
                    print(f"ADVERTENCIA: pool cambió de {pool_before} a {pool_after}", flush=True)
                if warmup or not args.profile_xrt:
                    off = fpga_dag.runtime_profile()
                    transfer_off = fpga_dag.transfer_profile()
                    if (graph._profile or any(off["buffers"].values()) or any(off["parameters"].values())
                            or off["graph_finalizations"] or off["graph_finalize_ms"]
                            or transfer_off["uploads"] or transfer_off["downloads"]):
                        raise RuntimeError("Se registraron perfiles estando desactivados")
                correct = predictions.eq(labels).sum().item()
                different = predictions.ne(prediction_pytorch).sum().item()
                if warmup:
                    warmup_rows[mode].append({"repetition": repetition, "total_seconds": elapsed,
                                              "accuracy_percent": 100 * correct / args.images,
                                              "pooled_buffers_before": pool_before,
                                              "pooled_buffers_after": pool_after})
                    save_rows(directory / "warmup.csv", warmup_rows[mode])
                    print(f"Warmup {repetition} | {mode} | {elapsed:.6f} s | "
                          f"Accuracy: {100 * correct / args.images:.2f}%", flush=True)
                    continue

                if mode not in first_predictions:
                    first_predictions[mode] = predictions.clone()
                row = {"repetition": repetition, "implementation": "fpga_chained",
                       "mode": measurement_mode, "execution_mode": mode,
                       "batch_size": args.batch_size, "images": args.images,
                       "batches": len(input_batches), "padded_images": 0,
                       "total_seconds": elapsed,
                       "amortized_ms_per_image": elapsed * 1000 / args.images,
                       "throughput_images_s": args.images / elapsed,
                       "correct": correct, "accuracy_percent": 100 * correct / args.images,
                       "same_predictions_as_first": torch.equal(predictions, first_predictions[mode]),
                       "different_predictions_vs_pytorch": different,
                       "rmse_logits": rmse, "max_abs_error_logits": maximum,
                       "mean_wall_ms_per_batch_amortized": elapsed * 1000 / len(input_batches),
                       "buffer_reuses": reuse_delta,
                       "pooled_buffers_before": pool_before,
                       "pooled_buffers_after": pool_after,
                       "input_logical_bytes": input_bytes,
                       "output_logical_bytes": output_bytes,
                       "logical_io_bytes_per_image": (input_bytes + output_bytes) / args.images,
                       "logical_host_copy_bytes_expected": input_bytes + output_bytes,
                       "logical_sync_tensor_bytes_expected": input_bytes + output_bytes,
                       "input_copy_calls_expected": len(input_batches),
                       "output_copy_calls_expected": len(input_batches),
                       "h2d_calls_expected": len(input_batches),
                       "d2h_calls_expected": len(input_batches),
                       "parameter_copy_calls_during_inference_expected": 0,
                       "intermediate_host_sync_calls_expected": 0}
                row.update(resources)
                if monitor is not None:
                    row["energy_som_monitor_j_per_image"] = resources["energy_som_monitor_j"] / args.images
                    row["monitor_effective_interval_ms"] = (
                        resources["monitor_window_seconds"] * 1000 / (resources["monitor_samples"] - 1))
                    row["monitor_window_over_inference"] = resources["monitor_window_seconds"] / elapsed
                    row["monitor_max_sample_gap_ms"] = max(
                        (b[0] - a[0]) * 1000 for a, b in zip(monitor.samples, monitor.samples[1:]))
                    if elapsed >= 0.2 and resources["monitor_samples"] <= 2:
                        print("ADVERTENCIA: no hay muestras intermedias; "
                              "verificar GIL y módulo compilado.", flush=True)
                # Conservar las métricas principales antes de procesar el perfil.
                results[mode].append(row)
                save_rows(directory / "runs.csv", results[mode])
                save_json(directory / "summary.json", summarize_runs(results[mode]))
                save_rows(directory / f"predictions_rep{repetition}.csv", [
                    {"dataset_index": i, "true_label": int(labels[i]),
                     "image": records[i]["image"], "prediction": int(predictions[i]),
                     "prediction_pytorch": int(prediction_pytorch[i])}
                    for i in range(args.images)])
                confusion = torch.bincount(labels * CLASSES + predictions,
                                           minlength=CLASSES**2).reshape(CLASSES, CLASSES)
                # Escribir por filas evita un millón de entradas en diccionarios Python.
                confusion_path = directory / f"confusion_rep{repetition}.csv"
                tmp = confusion_path.with_suffix(".csv.tmp")
                with tmp.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["true_label"] + [f"pred_{j}" for j in range(CLASSES)])
                    for i in range(CLASSES):
                        writer.writerow([i] + confusion[i].tolist())
                tmp.replace(confusion_path)
                del confusion
                if monitor is not None:
                    first_time = monitor.samples[0][0]
                    save_rows(directory / f"monitor_rep{repetition}.csv", [
                        {"elapsed_seconds": t - first_time, "power_som_w": p, "rss_mib": rss}
                        for t, p, rss in monitor.samples])
                if args.profile_xrt:
                    row.update(collect_runtime_profile(directory, repetition, len(input_batches),
                                                       input_bytes, output_bytes, reuse_delta))
                    row["xrt_host_copies_ms"] = row["h2d_copy_ms_sum"] + row["d2h_copy_ms_sum"]
                    row["xrt_sync_ms"] = row["h2d_sync_ms_sum"] + row["d2h_sync_ms_sum"]
                    row["xrt_data_movement_ms"] = row["xrt_host_copies_ms"] + row["xrt_sync_ms"]
                    row["xrt_data_movement_ms_per_image"] = row["xrt_data_movement_ms"] / args.images
                    row["xrt_data_movement_percent_total"] = 100 * row["xrt_data_movement_ms"] / (elapsed * 1000)
                    profile = graph._profile.copy()
                    python_total = sum(profile.values())
                    python_row = {"repetition": repetition, "execution_mode": mode,
                                  "images": args.images, "batch_size": args.batch_size,
                                  **{f"{key}_ms": value * 1000 for key, value in profile.items()},
                                  "total_profile_ms": python_total * 1000,
                                  "unaccounted_ms": (elapsed - python_total) * 1000}
                    python_rows[mode].append(python_row)
                    save_rows(directory / "python_profile.csv", python_rows[mode])
                    typed, batch_rows = process_profile(directory, repetition, mode,
                                                        args.batch_size, valid_counts, operation_count, elapsed)
                    node_types = {}
                    for node in typed:
                        previous = node_types.setdefault(node["node_id"], node["operation"])
                        if previous != node["operation"]:
                            raise RuntimeError("Tipo de operación inconsistente para un nodo")
                    if mode in first_node_types and first_node_types[mode] != node_types:
                        raise RuntimeError("Tipos de nodo distintos entre repeticiones")
                    if mode not in first_node_types:
                        first_node_types[mode] = node_types
                        save_rows(directory / "graph_nodes.csv", [
                            {"node_id": i, "operation": op} for i, op in sorted(node_types.items())])
                        print(f"Nodos FPGA por batch: {len(node_types)}", flush=True)
                    all_profiles[mode].extend(typed)
                    metrics = SEQUENTIAL_METRICS if mode == "sequential" else PIPELINE_METRICS
                    wall_ms = (1000 * sum(r["total_seconds"] for r in results[mode])
                               if mode == "sequential" else None)
                    save_rows(directory / "xrt_operations_summary.csv",
                              summarize_operations(all_profiles[mode], metrics, wall_ms=wall_ms))
                    save_rows(directory / "xrt_nodes_summary.csv",
                              summarize_operations(all_profiles[mode], metrics, by_node=True, wall_ms=wall_ms))
                    # Las métricas Python de upload/download son regiones compuestas;
                    # no representan exclusivamente transferencias físicas.
                    row["upload_region_ms"] = profile["upload"] * 1000
                    row["download_region_ms"] = profile["download"] * 1000
                    row["upload_download_region_percent"] = 100 * (profile["upload"] + profile["download"]) / elapsed
                    row["graph_execution_region_ms"] = profile["execution"] * 1000
                    if mode == "sequential":
                        all_batch_times[mode].extend(r["total_ms"] for r in batch_rows)
                        save_json(directory / "xrt_batch_graph_summary.json", stats(all_batch_times[mode]))
                        batch_stats = stats([r["total_ms"] for r in batch_rows])
                        row.update({f"runtime_batch_graph_ms_{k}": v for k, v in batch_stats.items()})
                        row["runtime_graph_ms_sum"] = sum(r["total_ms"] for r in batch_rows)
                        row["xrt_operation_count_per_batch"] = operation_count
                        row["xrt_operation_count"] = len(typed)
                        row["runtime_node_ms_sum"] = sum(r["node_ms_sum"] for r in batch_rows)
                        row["runtime_wrapper_region_ms_sum"] = sum(r["wrapper_ms_sum"] for r in batch_rows)
                        row["runtime_completion_ms_sum"] = sum(r["completion_ms_sum"] for r in batch_rows)
                        for metric in ("launch_ms", "wait_ms", "launch_count", "wait_count", "wrapper_residual_ms"):
                            row[f"runtime_{metric}_sum"] = sum(r[f"{metric}_sum"] for r in batch_rows)
                        row["python_execution_minus_runtime_graph_ms"] = (
                            row["graph_execution_region_ms"] - row["runtime_graph_ms_sum"])
                    save_rows(directory / "runs.csv", results[mode])
                    save_json(directory / "summary.json", summarize_runs(results[mode]))
                print(f"Rep {repetition}/{args.repeats} | {mode} | {elapsed:.6f} s | "
                      f"{row['amortized_ms_per_image']:.3f} ms/img | "
                      f"Accuracy: {row['accuracy_percent']:.2f}% | "
                      f"Iguales a rep. 1: {row['same_predictions_as_first']} | "
                      f"RMSE: {rmse:.3e}", flush=True)
                if monitor is not None:
                    print(f"  SOM: {resources['power_som_mean_w']:.3f} W | "
                          f"Energía: {resources['energy_som_monitor_j']:.3f} J | "
                          f"CPU: {resources['cpu_process_machine_percent']:.1f}% | "
                          f"RSS pico: {resources['rss_peak_sampled_mib']:.1f} MiB | "
                          f"Muestras: {resources['monitor_samples']}", flush=True)
        for mode in modes:
            mean = statistics.mean(row["total_seconds"] for row in results[mode])
            print(f"{mode}: {mean:.6f} s promedio | {run_dirs[mode]}", flush=True)
        if args.mode == "both":
            seq = statistics.mean(row["total_seconds"] for row in results["sequential"])
            pipe = statistics.mean(row["total_seconds"] for row in results["pipeline"])
            print(f"Aceleración pipeline: {seq / pipe:.3f}x", flush=True)
    finally:
        fpga_dag.shutdown()
    print("PASS: validación numérica y cierre completados.", flush=True)


if __name__ == "__main__":
    main()