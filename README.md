# FPGA Baseline Implementation

Experimental FPGA reference implementation for the
Configurable PyTorch–FPGA Interface, developed as part
of a graduation project in Electronic Engineering at
the Instituto Tecnológico de Costa Rica (TEC), in
collaboration with ECASLab.

## Overview

The baseline implementation integrates PyTorch with FPGA
accelerators through C++ wrappers, pybind11 and the
Xilinx Runtime (XRT).

Each accelerated operation is executed independently,
with intermediate data transferred between host memory
and the FPGA.

This implementation serves as the experimental reference
for evaluating the chained and pipelined execution
approaches of the final configurable interface.

## Supported neural networks

- LeNet-5
- MobileNetV2

## Supported FPGA operations

- Conv2d
- Average Pooling
- Linear
- Tanh
- Pointwise Convolution
- Depthwise Convolution
- Batch Normalization
- ReLU6
- Layer Addition

## Project structure

All implementation files are located in the baseline/
directory.

| Directory | Description |
|---|---|
| host/bindings/ | C++ and Python integration |
| host/python_wrappers/ | PyTorch-compatible FPGA layers |
| host/wrappers/ | C++ interfaces to FPGA accelerators |
| host/runtime/ | FPGA resource management and profiling |
| models/ | Neural network architectures |
| fpga_accelerators/ | FPGA accelerator deployment files |
| tests/ | Functional tests and experimental benchmarks |
| weights/ | Model parameters |
| test_images/ | Input images |
| data/ | Evaluation datasets |
| results/ | Generated experimental results |

## Experimental environment

| Component | Version |
|---|---|
| Platform | AMD Kria KV260 |
| Operating system | Ubuntu 22.04 |
| Python | 3.10.12 |
| GCC | 11.4.0 |
| C++ standard | C++17 |
| XRT | 2.13.0 |
| PyTorch | 2.14.0+cpu |
| Torchvision | 0.29.0+cpu |
| pybind11 | 2.9.1 |
| NumPy | 2.2.6 |
| Pillow | 12.3.0 |
| psutil | 7.2.2 |

Python dependencies are recorded in baseline/requirements.txt.
Compatible platform-specific packages may be required.

## Hardware requirements

The implementation requires a compatible FPGA accelerator
design and an installed XRT environment.

The current runtime configuration loads the accelerator from:

    /lib/firmware/xilinx/fpga_accelerators/fpga_kernels.xclbin

The FPGA binary must be compatible with the target platform.

## Compilation

From the repository root:

    cd baseline
    make

To verify the Python extension:

    export PYTHONPATH=.:host:host/bindings
    python -c "import fpga_kernels"

To rebuild:

    make rebuild

## Quick execution tests

    make benchmark-lenet5-smoke
    make benchmark-mobilenetv2-smoke

## Functional and numerical validation

    make test-lenet5

    make test-mobilenetv2 IMAGE=test_images/test_1.jpeg

    export PYTHONPATH=.:host:host/bindings

    python tests/validate_mobilenetv2_baseline.py --help

## Performance evaluation

Four benchmark modes are available:

| Mode | Description |
|---|---|
| timing | End-to-end inference performance |
| monitored | Power, energy, CPU and memory monitoring |
| xrt | Detailed XRT execution profiling |
| xrt-monitored | Combined XRT profiling and resource monitoring |

Example commands:

    make benchmark-lenet5-timing BATCH_SIZE=8

    make benchmark-mobilenetv2-xrt BATCH_SIZE=8

    make benchmark-lenet5-monitored BATCH_SIZE=32

    make benchmark-mobilenetv2-xrt-monitored BATCH_SIZE=32

## Experimental configuration

| Parameter | Value |
|---|---|
| Images | 128 |
| Batch sizes | 1, 8, 32, 64 |
| Warm-up | One complete pass |
| Repetitions | 5 |
| CPU threads | 4 |
| Rest interval | 5 seconds |
| Inference precision | FP32 |

Resource monitoring requires a compatible hardware
monitoring interface.

## Model weights and datasets

The experiments require the following resources:

    weights/lenet5_reference.pth
    weights/mobilenetv2_imagenet1k_v1.pth
    data/MNIST/
    test_images/imagenet128/
    test_images/imagenet128/labels.csv

Resources not distributed with this repository must be
obtained separately.

Reproducing the original experimental results requires
the same model weights, evaluation samples and compatible
FPGA accelerator binaries.

## Experimental results

Generated results are stored in baseline/results/.

## Academic context

This implementation provides the FPGA baseline used
for the experimental evaluation of the Configurable
PyTorch–FPGA Interface.
