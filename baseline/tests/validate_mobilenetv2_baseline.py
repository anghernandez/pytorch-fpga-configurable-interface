import argparse
import csv
import json
import hashlib
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from models.FpgaMobileNetV2 import FpgaMobileNetV2

parser = argparse.ArgumentParser()
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--images", type=int, default=128)
parser.add_argument(
    "--weights",
    type=Path,
    default=Path("weights/mobilenetv2_imagenet1k_v1.pth")
)
args = parser.parse_args()

torch.set_num_threads(4)

image_dir = Path("test_images/imagenet128")

with (image_dir / "labels.csv").open() as file:
    rows = list(csv.DictReader(file))[:args.images]

assert len(rows) == args.images

weights = MobileNet_V2_Weights.IMAGENET1K_V1
preprocess = weights.transforms()

images = []

for row in rows:
    with Image.open(image_dir / row["image"]) as image:
        images.append(preprocess(image.convert("RGB")))

images = torch.stack(images)
labels = torch.tensor([int(row["label"]) for row in rows])

# Referencia PyTorch
pytorch_model = mobilenet_v2(weights=None)

pytorch_model.load_state_dict(
    torch.load(
        str(args.weights),
        map_location="cpu",
        weights_only=True
    )
)

pytorch_model.eval()

# Implementacion Baseline
fpga_model = FpgaMobileNetV2(num_classes=1000)
fpga_model.load_pytorch_weights(pytorch_model)
fpga_model.eval()

outputs_torch = []
outputs_fpga = []

batches = list(images.split(args.batch_size))

print("===== VALIDACION MOBILENETV2 BASELINE =====")
print("Imagenes:", args.images)
print("Batch:", args.batch_size)
print("Pesos SHA256:", hashlib.sha256(
    args.weights.read_bytes()
).hexdigest())

with torch.inference_mode():
    for index, batch in enumerate(batches, start=1):

        print(
            f"Procesando batch {index}/{len(batches)}",
            flush=True
        )

        output_torch = pytorch_model(batch)
        output_fpga = fpga_model(batch, verbose=False)

        assert output_torch.shape == (len(batch), 1000)
        assert output_fpga.shape == output_torch.shape
        assert torch.isfinite(output_torch).all()
        assert torch.isfinite(output_fpga).all()

        outputs_torch.append(output_torch.cpu())
        outputs_fpga.append(output_fpga.cpu())

        print(
            f"Batch {index}/{len(batches)} completado",
            flush=True
        )

output_torch = torch.cat(outputs_torch)
output_fpga = torch.cat(outputs_fpga)

difference = output_fpga.double() - output_torch.double()

predictions_torch = output_torch.argmax(dim=1)
predictions_fpga = output_fpga.argmax(dim=1)

results = {
    "batch_size": args.batch_size,
    "images": args.images,
    "weights_sha256": hashlib.sha256(
        args.weights.read_bytes()
    ).hexdigest(),
    "rmse_logits": difference.square().mean().sqrt().item(),
    "mae_logits": difference.abs().mean().item(),
    "max_abs_error_logits": difference.abs().max().item(),
    "different_predictions_vs_pytorch": (
        predictions_torch != predictions_fpga
    ).sum().item(),
    "accuracy_pytorch_percent": (
        100 * (predictions_torch == labels).sum().item()
        / args.images
    ),
    "accuracy_fpga_percent": (
        100 * (predictions_fpga == labels).sum().item()
        / args.images
    )
}

output_dir = Path("results/numerical_validation")
output_dir.mkdir(parents=True, exist_ok=True)

torch.save(
    {
        "pytorch_logits": output_torch,
        "fpga_logits": output_fpga,
        "labels": labels
    },
    output_dir / f"mobilenetv2_b{args.batch_size}_logits.pt"
)

(output_dir / f"mobilenetv2_b{args.batch_size}.json").write_text(
    json.dumps(results, indent=2)
)

print(json.dumps(results, indent=2))
