# CPU Reference Implementation

Experimental CPU reference implementation for the
Configurable PyTorch–FPGA Interface, developed as part
of a graduation project in Electronic Engineering at
the Instituto Tecnológico de Costa Rica (TEC), in
collaboration with ECASLab.

## Overview

This implementation provides two CPU execution approaches:

- Native PyTorch execution.
- C++ computational kernels integrated with Python
  through pybind11.

The supported neural network architectures are:

- LeNet-5
- MobileNetV2

This implementation is independent of the FPGA
implementations and does not require FPGA hardware or XRT.

## Project structure

| Directory | Description |
|---|---|
| bindings/ | C++ and Python bindings |
| kernels/ | C++ computational kernels |
| python/apps/ | Model execution applications |
| python/models/ | Neural network architectures |
| python/wrappers/ | C++ kernel wrappers |
| python/tests/ | Numerical validation and benchmarks |
| weights/ | Model parameters |
| test_images/ | Input images |
| data/ | Datasets |
| results/ | Experimental results |

## Experimental environment

| Component | Version |
|---|---|
| Platform | AMD Kria KV260 |
| Operating system | Ubuntu 22.04 |
| Python | 3.10.12 |
| GCC | 11.4.0 |
| C++ standard | C++17 |
| PyTorch | 2.14.0+cpu |
| Torchvision | 0.29.0+cpu |
| pybind11 | 2.9.1 |
| NumPy | 2.2.6 |
| Pillow | 12.3.0 |

The recorded Python dependencies are listed in
requirements.txt. Compatible packages may be required
for other platforms.

## Compilation

From the cpu_implementation directory:

    make
    make check

To clean and rebuild:

    make rebuild

## Model execution

    make run-lenet5
    make run-mobilenetv2

The required model weights and input data must be
available before execution.

## Numerical validation

    export PYTHONPATH=.:python:python/wrappers

    python python/tests/validate_cpu_numerics.py --model lenet5

    python python/tests/validate_cpu_numerics.py --model mobilenetv2

Both models can also be validated using:

    python python/tests/validate_cpu_numerics.py --model both

The validation compares the C++ implementation against
native PyTorch using FP32 inference.

The evaluated metrics include:

- Root mean square error (RMSE).
- Maximum absolute error.
- Classification prediction differences.
- Classification accuracy.

## Performance evaluation

    python python/tests/benchmark_lenet5_cpu.py --help

    python python/tests/benchmark_mobilenetv2_cpu.py --help

### Experimental configuration

| Parameter | Value |
|---|---|
| Images | 128 |
| Batch sizes | 1, 8, 32, 64 |
| Repetitions | 5 |
| CPU threads | 4 |
| Rest interval | 5 seconds |
| Inference precision | FP32 |

## Model weights and datasets

The numerical validation requires the following resources:

    weights/lenet5_reference.pth
    weights/mobilenetv2_imagenet1k_v1.pth
    data/MNIST/
    test_images/imagenet128/
    test_images/imagenet128/labels.csv

Resources not distributed with the repository must be
obtained separately.

Reproducing the original experimental results requires
the same model weights and evaluation samples.

## Experimental results

Numerical validation and performance measurements are
stored in the results/ directory.

## Academic context

This implementation was developed as an experimental
reference for the evaluation of the Configurable
PyTorch–FPGA Interface.
