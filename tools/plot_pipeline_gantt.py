import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def main():

    parser = argparse.ArgumentParser(
        description="Visualización temporal del pipeline FPGA"
    )

    parser.add_argument("csv", type=Path)

    parser.add_argument("--output", type=Path, default=None)

    parser.add_argument(
        "--xlim", nargs=2, type=float, default=None,
        metavar=("START", "END")
    )

    parser.add_argument(
        "--title",
        default="FPGA Pipeline Execution Timeline"
    )

    args = parser.parse_args()

    # Load execution trace

    with args.csv.open(newline="", encoding="utf-8") as file:
        operations = list(csv.DictReader(file))

    if not operations:
        parser.error("El archivo CSV no contiene operaciones")

    operations.sort(
        key=lambda row: float(row["launch_at_ms"])
    )

    # Identify workers and batches

    workers = list(dict.fromkeys(
        row["operation"] for row in operations
    ))

    positions = {
        name: index
        for index, name in enumerate(reversed(workers))
    }

    batches = sorted({
        int(row["batch_id"]) for row in operations
    })

    cmap = plt.get_cmap("tab20")

    colors = {
        batch: cmap(index % cmap.N)
        for index, batch in enumerate(batches)
    }

    print("Operaciones:", len(operations))
    print("Batches:", len(batches))
    print("Trabajadores:", len(workers))

    # Generate timeline

    fig, ax = plt.subplots(
        figsize=(18, max(6, len(workers) * 0.7))
    )

    for row in operations:

        batch = int(row["batch_id"])
        operation = row["operation"]

        start = float(row["launch_at_ms"])
        end = float(row["wait_end_at_ms"])

        ax.barh(
            positions[operation],
            end - start,
            left=start,
            height=0.7,
            color=colors[batch],
            edgecolor="none"
        )

    # Configure axes

    ax.set_yticks(range(len(workers)))
    ax.set_yticklabels(list(reversed(workers)))

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Kernel worker")
    ax.set_title(args.title)

    if args.xlim is not None:
        ax.set_xlim(*args.xlim)

    ax.set_axisbelow(True)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    # Batch legend

    legend = [
        Patch(
            facecolor=colors[batch],
            label=f"Batch {batch}"
        )
        for batch in batches
    ]

    ax.legend(
        handles=legend,
        title="Batches",
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        ncol=max(1, (len(batches) + 15) // 16)
    )

    # Save figure

    output = args.output or args.csv.with_suffix(".png")

    output.parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Gráfico generado:", output)


if __name__ == "__main__":
    main()
