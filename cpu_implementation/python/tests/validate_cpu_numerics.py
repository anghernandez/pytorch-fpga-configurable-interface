import csv
import argparse
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import torch
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image

from models.LeNet5 import LeNet5
from models.CppLeNet5 import CppLeNet5
from models.CppMobileNetV2 import CppMobileNetV2


ROOT = Path(__file__).resolve().parents[2]

IMAGES = 128
BATCHES = [1, 8, 32, 64]


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_lenet5():

    weights = ROOT / "weights/lenet5_reference.pth"

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    dataset = datasets.MNIST(
        root=str(ROOT / "data"),
        train=False,
        transform=transform,
        download=False
    )

    samples = [dataset[i] for i in range(IMAGES)]

    images = torch.stack([x for x, _ in samples])
    labels = torch.tensor([y for _, y in samples])

    reference = LeNet5().cpu().eval()

    reference.load_state_dict(
        torch.load(
            weights,
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    cpp = CppLeNet5().cpu()
    cpp.load_pytorch_weights(str(weights))
    cpp.eval()

    return reference, cpp, images, labels, weights


def prepare_mobilenetv2():

    weights = ROOT / "weights/mobilenetv2_imagenet1k_v1.pth"

    data_dir = (
        ROOT / "test_images/imagenet128"
    )

    with (data_dir / "labels.csv").open() as file:
        records = list(csv.DictReader(file))[:IMAGES]

    if len(records) != IMAGES:
        raise RuntimeError("Cantidad de imágenes incorrecta")

    preprocess = MobileNet_V2_Weights.IMAGENET1K_V1.transforms()

    images = []

    for record in records:
        with Image.open(data_dir / record["image"]) as image:
            images.append(preprocess(image.convert("RGB")))

    images = torch.stack(images)

    labels = torch.tensor([
        int(record["label"]) for record in records
    ])

    reference = mobilenet_v2(weights=None)

    reference.load_state_dict(
        torch.load(
            weights,
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    reference.cpu().eval()

    cpp = CppMobileNetV2(num_classes=1000).cpu()
    cpp.load_pytorch_weights(reference)
    cpp.eval()

    return reference, cpp, images, labels, weights


def validate(model_name, prepare, output_dir):

    print(f"\n===== {model_name} =====", flush=True)

    reference, cpp, images, labels, weights = prepare()

    results = []

    for batch_size in BATCHES:

        print(f"\nBatch {batch_size}", flush=True)

        reference_outputs = []
        cpp_outputs = []

        with torch.inference_mode():

            for batch in images.split(batch_size):

                expected = reference(batch)
                actual = cpp(batch)

                if expected.shape != actual.shape:
                    raise RuntimeError("Dimensiones incompatibles")

                if not torch.isfinite(expected).all():
                    raise RuntimeError("Logits PyTorch inválidos")

                if not torch.isfinite(actual).all():
                    raise RuntimeError("Logits C++ inválidos")

                reference_outputs.append(expected)
                cpp_outputs.append(actual)

        expected = torch.cat(reference_outputs)
        actual = torch.cat(cpp_outputs)

        # FP64 únicamente para calcular el error numérico.
        # La inferencia se mantiene en FP32.
        difference = actual.double() - expected.double()

        rmse = difference.square().mean().sqrt().item()
        max_error = difference.abs().max().item()

        pred_reference = expected.argmax(dim=1)
        pred_cpp = actual.argmax(dim=1)

        different = pred_reference.ne(pred_cpp).sum().item()

        accuracy_reference = (
            100 * pred_reference.eq(labels).sum().item() / IMAGES
        )

        accuracy_cpp = (
            100 * pred_cpp.eq(labels).sum().item() / IMAGES
        )

        row = {
            "model": model_name,
            "implementation": "cpu_cpp",
            "reference": "cpu_pytorch",
            "batch_size": batch_size,
            "images": IMAGES,
            "precision": "FP32",
            "torch_version": str(torch.__version__),
            "threads": torch.get_num_threads(),
            "weights_sha256": sha256_file(weights),
            "rmse_logits": rmse,
            "max_abs_error_logits": max_error,
            "different_predictions_vs_pytorch": different,
            "accuracy_pytorch_percent": accuracy_reference,
            "accuracy_cpp_percent": accuracy_cpp
        }

        results.append(row)

        # Guardar después de cada batch.
        with (output_dir / f"{model_name}_validation.csv").open(
            "w", newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(row.keys())
            )

            writer.writeheader()
            writer.writerows(results)

        print(f"RMSE:              {rmse:.8e}")
        print(f"Error máximo:      {max_error:.8e}")
        print(f"Pred. diferentes:  {different}/{IMAGES}")
        print(f"Accuracy PyTorch:  {accuracy_reference:.4f}%")
        print(f"Accuracy C++:      {accuracy_cpp:.4f}%")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["lenet5", "mobilenetv2", "both"],
        default="both"
    )

    args = parser.parse_args()

    torch.set_num_threads(4)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output_dir = ROOT / "results/cpu_numerical_validation" / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)

    if args.model in ("lenet5", "both"):
        validate("lenet5", prepare_lenet5, output_dir)

    if args.model in ("mobilenetv2", "both"):
        validate("mobilenetv2", prepare_mobilenetv2, output_dir)

    print(f"\nResultados: {output_dir}")


if __name__ == "__main__":
    main()
