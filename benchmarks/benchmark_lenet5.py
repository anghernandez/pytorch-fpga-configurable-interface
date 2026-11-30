"""Benchmark experimental LeNet-5 Chained (FP32, Kria KV260).

Ejecutar desde la raíz de chained_implementation:
  PYTHONPATH=.:src/python python3 benchmarks/benchmark_lenet5.py

El perfilado detallado de inferencia se activa únicamente con --profile-xrt.
La construcción inicial se perfila aparte, en todos los modos. El calentamiento
se realiza sin perfilado ni monitoreo.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch
from torch import nn
from torchvision import datasets, transforms

import fpga_dag
from fpga_graph import FpgaGraph
from models.FpgaLeNet5 import FpgaLeNet5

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


class ReferenceLeNet5(nn.Module):

    def __init__(self):
        super().__init__()

        # Extracción de características
        self.features = nn.Sequential(
            nn.Conv2d(
                1, 6, 5,
                stride=1,
                padding=2,
                bias=True
            ),
            nn.Tanh(),
            nn.AvgPool2d(2, stride=2),

            nn.Conv2d(
                6, 16, 5,
                stride=1,
                padding=0,
                bias=True
            ),
            nn.Tanh(),
            nn.AvgPool2d(2, stride=2),
        )

        # Clasificación
        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(16 * 5 * 5, 120),
            nn.Tanh(),

            nn.Linear(120, 84),
            nn.Tanh(),

            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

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


def summarize_operations(rows, metrics, by_node=False):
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


def process_profile(directory, repetition, mode, batch_size, valid_counts, operation_count):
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
    save_rows(directory / f"xrt_operations_rep{repetition}.csv",
              summarize_operations(typed, metrics))
    save_rows(directory / f"xrt_nodes_rep{repetition}.csv",
              summarize_operations(typed, metrics, by_node=True))
    return typed, batch_rows


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=root / "weights/lenet5_reference.pth")
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--limit", "--images", dest="images", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--inflight-batches", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rest", type=float, default=5.0)
    parser.add_argument("--tolerance", type=float, default=1e-4)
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

    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize((0.1307,), (0.3081,))])
    dataset = datasets.MNIST(root=str(args.data), train=False,
                             transform=transform, download=args.download)
    if args.images > len(dataset):
        parser.error("La cantidad solicitada supera el conjunto de prueba")
    samples = [dataset[i] for i in range(args.images)]
    images = torch.stack([sample[0] for sample in samples])
    labels = torch.tensor([sample[1] for sample in samples])
    input_batches = list(images.split(args.batch_size))
    valid_counts = [batch.shape[0] for batch in input_batches]
    weights_sha = sha256_file(args.weights)
    manifest = [{"dataset_index": i, "true_label": int(labels[i]),
                 "raw_image_sha256": sha256_tensor(dataset.data[i]),
                 "normalized_fp32_sha256": sha256_tensor(images[i])}
                for i in range(args.images)]
    # Verificar contra Baseline si sus archivos están disponibles.
    baseline_root = root.parent / "baseline"
    baseline_weights = baseline_root / "weights/lenet5_reference.pth"
    baseline_weights_sha = sha256_file(baseline_weights) if baseline_weights.is_file() else None
    if baseline_weights_sha is not None and baseline_weights_sha != weights_sha:
        raise RuntimeError("Los pesos no coinciden con Baseline")
    baseline_data = baseline_root / "data"
    baseline_match = None
    if baseline_data.is_dir():
        try:
            baseline_dataset = datasets.MNIST(root=str(baseline_data), train=False,
                                              transform=transform, download=False)
        except RuntimeError:
            baseline_dataset = None
        if baseline_dataset is not None:
            baseline_match = all(
                int(baseline_dataset.targets[i]) == row["true_label"]
                and sha256_tensor(baseline_dataset.data[i]) == row["raw_image_sha256"]
                and sha256_tensor(baseline_dataset[i][0]) == row["normalized_fp32_sha256"]
                for i, row in enumerate(manifest))
            if not baseline_match:
                raise RuntimeError("Las imágenes o etiquetas no coinciden con Baseline")

    reference = ReferenceLeNet5().eval()
    state = torch.load(str(args.weights), map_location="cpu", weights_only=True)
    reference.load_state_dict(state, strict=True)
    with torch.inference_mode():
        expected = torch.cat([reference(batch) for batch in input_batches])
    prediction_pytorch = expected.argmax(dim=1)
    accuracy_pytorch = 100 * prediction_pytorch.eq(labels).sum().item() / args.images
    del reference, state
    fpga_model = FpgaLeNet5().eval()
    fpga_model.load_pytorch_weights(str(args.weights))

    xclbin = Path("/lib/firmware/xilinx/fpga_accelerators/fpga_kernels.xclbin")
    xclbin_sha = sha256_file(xclbin) if xclbin.is_file() else None
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dirs = {mode: root / "results/lenet5"
                / f"{run_id}_b{args.batch_size}_{mode}_{measurement_mode}" for mode in modes}
    results = {mode: [] for mode in modes}
    all_profiles = {mode: [] for mode in modes}
    python_rows = {mode: [] for mode in modes}
    first_predictions = {}
    for directory in run_dirs.values():
        directory.mkdir(parents=True, exist_ok=False)
        save_rows(directory / "image_manifest.csv", manifest)

    try:
        example_input = torch.zeros(args.batch_size, 1, 28, 28, dtype=torch.float32)
        with torch.inference_mode():
            build_start = time.perf_counter()
            graph = FpgaGraph(profiling_enabled=True).build(fpga_model, example_input)
            build_elapsed = time.perf_counter() - build_start
        operation_count = graph._counter
        parameter_count = graph._parameter_counter
        persistent_count = fpga_dag.buffer_count()
        if operation_count != 11 or parameter_count != 10 or persistent_count != parameter_count:
            raise RuntimeError(f"DAG inesperado: nodos={operation_count}, "
                               f"parámetros={parameter_count}, buffers={persistent_count}")
        params = []
        for name, array, kernel, index, key in graph._pending_parameters:
            params.append({"parameter_id": name, "role": key[1], "kernel": kernel,
                           "argument_index": index, "elements": int(array.size),
                           "logical_bytes": int(array.nbytes)})
        if len(params) != parameter_count:
            raise RuntimeError("Cantidad de parámetros pendientes inconsistente")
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
        output_bytes = args.images * 10 * 4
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
                "model": "LeNet5", "implementation": "fpga_chained",
                "execution_mode": mode, "measurement_mode": measurement_mode,
                "requested_execution_mode": args.mode,
                "fpga_module": str(fpga_dag.__file__),
                "fpga_module_sha256": sha256_file(fpga_dag.__file__),
                "xclbin_path": str(xclbin), "xclbin_sha256": xclbin_sha,
                "torch_version": str(torch.__version__),
                "weights_path": str(args.weights.resolve()), "weights_sha256": weights_sha,
                "baseline_weights_sha256": baseline_weights_sha,
                "baseline_weights_match": None if baseline_weights_sha is None else True,
                "baseline_mnist_match": baseline_match,
                "dataset": "MNIST test", "data_path": str(args.data.resolve()),
                "indices": list(range(args.images)),
                "image_manifest_sha256": sha256_file(directory / "image_manifest.csv"),
                "normalization_mean": 0.1307, "normalization_std": 0.3081,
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
                "missing_metrics": ["latencia interna IP FPGA", "tráfico físico de memoria"],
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
                if any(tuple(output.shape) != (args.batch_size, 10) for output in outputs):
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
                elapsed, predictions, rmse, maximum, resources, monitor, reuse_delta = evaluate(mode, warmup)
                pool_after = fpga_dag.pooled_buffer_count()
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
                     "prediction": int(predictions[i]), "prediction_pytorch": int(prediction_pytorch[i])}
                    for i in range(args.images)])
                confusion = torch.bincount(labels * 10 + predictions, minlength=100).reshape(10, 10)
                save_rows(directory / f"confusion_rep{repetition}.csv", [
                    {"true_label": i, **{f"pred_{j}": int(confusion[i, j]) for j in range(10)}}
                    for i in range(10)])
                if monitor is not None:
                    first_time = monitor.samples[0][0]
                    save_rows(directory / f"monitor_rep{repetition}.csv", [
                        {"elapsed_seconds": t - first_time, "power_som_w": p, "rss_mib": rss}
                        for t, p, rss in monitor.samples])
                if args.profile_xrt:
                    row.update(collect_runtime_profile(directory, repetition, len(input_batches),
                                                       input_bytes, output_bytes, reuse_delta))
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
                                                        args.batch_size, valid_counts, operation_count)
                    all_profiles[mode].extend(typed)
                    metrics = SEQUENTIAL_METRICS if mode == "sequential" else PIPELINE_METRICS
                    save_rows(directory / "xrt_operations_summary.csv",
                              summarize_operations(all_profiles[mode], metrics))
                    save_rows(directory / "xrt_nodes_summary.csv",
                              summarize_operations(all_profiles[mode], metrics, by_node=True))
                    # Las métricas Python de upload/download son regiones compuestas;
                    # no representan exclusivamente transferencias físicas.
                    row["upload_region_ms"] = profile["upload"] * 1000
                    row["download_region_ms"] = profile["download"] * 1000
                    row["upload_download_region_percent"] = 100 * (profile["upload"] + profile["download"]) / elapsed
                    row["graph_execution_region_ms"] = profile["execution"] * 1000
                    if mode == "sequential":
                        row["runtime_graph_ms_sum"] = sum(r["total_ms"] for r in batch_rows)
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