# Configurable PyTorch–FPGA Interface

A configurable inference interface for integrating PyTorch neural
network models with FPGA accelerators developed using High-Level
Synthesis (HLS).

The interface connects Python and C++ through pybind11 and uses
Xilinx Runtime (XRT) to manage FPGA execution, device memory,
data transfers, and hardware resources.

## Features

- FP32 inference.
- Configurable computation graphs.
- FPGA accelerator chaining.
- Device buffer management and reuse.
- Sequential and multithreaded pipeline execution.
- Multiple in-flight batches.
- Numerical validation against PyTorch.
- Performance profiling and resource monitoring.
- Pipeline execution trace visualization.
- HLS accelerator source code.

## Architecture

```text
          PyTorch Models
                |
          Python Interface
     FpgaGraph / FpgaTensor / Wrappers
                |
          pybind11 Bindings
                |
           C++ Runtime
     DAG / Buffer Pool / Pipeline Workers
                |
                XRT
                |
          FPGA Accelerators
```

The runtime represents operation dependencies through a Directed
Acyclic Graph (DAG), manages intermediate device buffers, and
coordinates accelerator execution.

Two execution modes are supported:

- **Sequential:** operations are executed according to their
  dependencies for each batch.
- **Pipeline:** multiple batches are processed concurrently
  through dedicated kernel workers.

Intermediate results can remain in device memory, reducing
unnecessary transfers between the host and the FPGA.

### Supported Operations

| Operation | HLS Kernel |
|---|---|
| 2D convolution | `conv2d_forward` |
| Average pooling | `avg_pool2d_forward` |
| Hyperbolic tangent | `tanh_forward` |
| Linear transformation | `linear_forward` |
| Pointwise convolution | `pointwise_conv2d_forward` |
| Depthwise convolution | `depthwise_conv2d_forward` |
| Batch normalization | `batchnorm2d_forward` |
| ReLU6 activation | `relu6_forward` |
| Tensor addition | `layer_add_forward` |

### Reference Models

| Model | Dataset |
|---|---|
| LeNet-5 | MNIST |
| MobileNetV2 | ImageNet-1k |

## Repository Structure

```text
.
├── hardware/
│   └── hls/
│       ├── Conv2d/
│       ├── AvgPool2d/
│       ├── Tanh/
│       ├── Linear/
│       ├── PointwiseConv2d/
│       ├── DepthWiseConv2d/
│       ├── BatchNorm2d/
│       ├── ReLU6/
│       ├── LayerAdd/
│       ├── hw_link/
│       └── Makefile
├── src/
│   ├── cpp/
│   │   ├── bindings/
│   │   ├── runtime/
│   │   └── wrappers/
│   └── python/
│       ├── fpga_graph.py
│       └── wrappers/
├── models/
├── tests/
│   ├── unit/
│   └── integration/
├── benchmarks/
├── tools/
├── Makefile
├── requirements.txt
├── requirements-tools.txt
└── README.md
```

## 1. System Requirements

The software implementation has been validated using the
following environment:

| Component | Version |
|---|---|
| FPGA platform | AMD Kria KV260 |
| Operating system | Ubuntu 22.04.4 LTS (aarch64) |
| Python | 3.10.12 |
| GCC | 11.4.0 |
| C++ standard | C++17 |
| XRT | 2.13.479 |
| xmutil | 1.2ubuntu1 |
| PyTorch | 2.14.0+cpu |
| Torchvision | 0.29.0+cpu |
| pybind11 | 2.9.1 |
| NumPy | 2.2.6 |
| Pillow | 12.3.0 |
| psutil | 7.2.2 |

Python and XRT development headers are required, together
with `libxrt_coreutil`, `libuuid`, and pthread.

Verify the system environment:

```bash
python3 --version
g++ --version
dpkg -l | grep -E 'xrt|xmutil|python3-dev|uuid-dev'
ls /usr/include/xrt
ldconfig -p | grep -E 'xrt_coreutil|libuuid'
```

## 2. Python Environment

Create and activate a virtual environment:

```bash
python3 -m venv --system-site-packages venv
source venv/bin/activate
```

Install the Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

The requirements file records the validated experimental
environment. PyTorch and Torchvision may require
architecture-specific packages for aarch64.

Installation from a clean operating system has not yet
been independently validated.

Optional visualization dependencies:

```bash
python3 -m pip install -r requirements-tools.txt
```

## 3. Hardware Build

The hardware implementation includes the source code,
synthesis configurations, testbenches, and integration
configuration for nine HLS accelerators.

The development toolchain is AMD Vitis and Vivado 2024.2.

### 3.1. Hardware Platform

The build requires a compatible custom Kria KV260 platform:

```text
hardware/platform/
├── kv260_custom.xpfm
├── shell.json
├── pl.dtbo
└── Associated platform files
```

The exported platform must be provided separately.

### 3.2. Kernel Compilation

After configuring the Vitis development environment:

```bash
make -C hardware/hls kernels
```

### 3.3. Hardware Linking

```bash
make -C hardware/hls link
```

The hardware connectivity configuration is available at:

```text
hardware/hls/hw_link/fpga_kernels-link.cfg
```

The design specifies one compute unit per kernel and a
target frequency of 200 MHz.

### 3.4. Hardware Packaging

```bash
make -C hardware/hls build
```

Expected deployment files:

```text
hardware/hls/package.hw/
├── fpga_kernels.bit.bin
├── fpga_kernels.xclbin
├── fpga_kernels.dtbo
└── shell.json
```

The complete hardware rebuild from the reorganized sources
has not yet been validated. Exact equivalence between a
newly generated binary and the evaluated FPGA application
has not been established.

## 4. FPGA Deployment

A compatible FPGA application must be available before
executing the software interface.

The following files are required:

```text
fpga_accelerators/
├── fpga_kernels.bit.bin
├── fpga_kernels.dtbo
├── fpga_kernels.xclbin
└── shell.json
```

### 4.1. Install the FPGA Application

```bash
sudo mkdir -p /lib/firmware/xilinx/fpga_accelerators

sudo cp fpga_accelerators/fpga_kernels.bit.bin \
        fpga_accelerators/fpga_kernels.dtbo \
        fpga_accelerators/fpga_kernels.xclbin \
        fpga_accelerators/shell.json \
        /lib/firmware/xilinx/fpga_accelerators/
```

### 4.2. Load the FPGA Application

Check the available applications:

```bash
sudo xmutil listapps
```

If another application occupies the FPGA slot, unload it
before loading the required application.

**Warning:** unloading an application interrupts active
FPGA workloads.

```bash
sudo xmutil unloadapp
```

Load and verify the application:

```bash
sudo xmutil loadapp fpga_accelerators
sudo xmutil listapps
```

The runtime expects the FPGA binary at:

```text
/lib/firmware/xilinx/fpga_accelerators/fpga_kernels.xclbin
```

The application only needs to be installed once. Its active
state must be verified before subsequent executions.

## 5. Software Build

With the Python environment activated:

```bash
make
```

The build generates the `fpga_dag` Python extension,
integrating the C++ runtime, FPGA wrappers, and pybind11
bindings.

To rebuild:

```bash
make clean
make
```

The Makefile automatically configures the Python import
paths for its execution targets.

For direct script execution:

```bash
export PYTHONPATH="$PWD:$PWD/src/python${PYTHONPATH:+:$PYTHONPATH}"
```

## 6. Experimental Resources

Datasets, model weights, exported hardware platforms, and
FPGA binaries are not included in the current source tree.

The expected local resource structure is:

```text
weights/
├── lenet5_reference.pth
└── mobilenetv2_imagenet1k_v1.pth

data/
└── MNIST/

test_images/
└── imagenet128/
    ├── labels.csv
    ├── classes.json
    └── image_*.png
```

### Model Weight Verification

The following SHA-256 checksums identify the model weights
used during validation.

**LeNet-5**

```text
08a5f8c15c210df5420c0402d930f4037e94e8888b611129308e64d88fa59417
```

**MobileNetV2**

```text
bdbc66464578c49ec8cd0e7e51e28b7c8b3c2aba5a05619b88e303927c300a47
```

Verify local files:

```bash
sha256sum weights/*.pth
```

Experimental reproducibility requires equivalent model
weights, input data, hardware, and execution settings.

## 7. Tests

| Command | Description |
|---|---|
| `make test-reshape` | Symbolic tensor reshape |
| `make test-dag` | DAG execution and numerical validation |
| `make test-wrappers` | Python wrapper integration |
| `make test-chain` | Direct C++ accelerator chaining |
| `make test-pipeline` | Low-level C++ pipeline execution |
| `make test-lenet5 LIMIT=100` | LeNet-5 inference on 100 images |
| `make test-lenet5` | LeNet-5 inference on the MNIST test set |
| `make test-mobilenetv2 IMAGE=<path>` | MobileNetV2 image inference |

## 8. Performance Benchmarks

The benchmark scripts support numerical validation,
performance measurements, resource monitoring, and
execution profiling.

### Configuration Parameters

| Parameter | Default | Description |
|---|---:|---|
| `IMAGES` | 128 | Number of input images |
| `BATCH` | 1 | Batch size |
| `MODE` | sequential | Execution mode |
| `INFLIGHT` | 4 | Maximum number of in-flight batches |
| `REPEATS` | 5 | Measurement repetitions |
| `WARMUP` | 1 | Warm-up iterations |
| `REST` | 5 | Rest interval in seconds |
| `THREADS` | 4 | PyTorch CPU threads |
| `MONITOR` | 0 | Resource monitoring |
| `PROFILE_XRT` | 0 | XRT execution profiling |

Available execution modes:

- `sequential`
- `pipeline`
- `both`

### LeNet-5

```bash
make benchmark-lenet5 \
    IMAGES=128 \
    BATCH=8 \
    MODE=both \
    INFLIGHT=4 \
    REPEATS=5
```

### MobileNetV2

```bash
make benchmark-mobilenetv2 \
    IMAGES=128 \
    BATCH=1 \
    MODE=both \
    INFLIGHT=4 \
    REPEATS=5
```

### Monitoring and Profiling

```bash
make benchmark-lenet5 \
    IMAGES=128 \
    BATCH=8 \
    MODE=pipeline \
    MONITOR=1 \
    PROFILE_XRT=1
```

Monitoring and profiling may introduce additional overhead
compared with timing-only measurements.

### Performance Metrics

Depending on the selected measurement configuration,
the benchmarks collect:

- Numerical error against PyTorch.
- Classification accuracy.
- End-to-end execution time.
- Amortized inference time per image.
- Throughput.
- Host and XRT execution overhead.
- CPU utilization.
- Memory utilization.
- Power and energy consumption.
- Pipeline execution traces.

### Output Structure

```text
results/
├── lenet5/
├── mobilenetv2/
└── mobilenetv2_operation_profile/
```

Individual benchmark runs are stored in separate
subdirectories.

Generated results are excluded from version control.

## 9. Pipeline Visualization

The pipeline visualization tool generates Gantt charts
from CSV execution traces.

```bash
python tools/plot_pipeline_gantt.py --help
```

Generate a chart by providing the path to an existing
CSV execution profile:

```bash
python tools/plot_pipeline_gantt.py PROFILE.csv \
    --output pipeline_gantt.png
```

Visualize a specific time interval:

```bash
python tools/plot_pipeline_gantt.py PROFILE.csv \
    --xlim 400 450 \
    --output pipeline_gantt_zoom.png
```

Replace `PROFILE.csv` with an actual generated profile.

## 10. Reference Implementations

Independent implementations are maintained for
performance comparison.

| Branch | Description |
|---|---|
| `main` | Configurable PyTorch–FPGA Interface |
| `features/cpu-implementation` | CPU reference implementations |
| `features/fpga-baseline` | FPGA execution without graph-based chaining |
| `feature/chained-implementation` | Chained interface development |

- [CPU Reference](https://github.com/anghernandez/pytorch-fpga-configurable-interface/tree/features/cpu-implementation)
- [FPGA Baseline](https://github.com/anghernandez/pytorch-fpga-configurable-interface/tree/features/fpga-baseline)

Each reference implementation provides its own
documentation and execution environment.

## 11. Validation Status

The reorganized software implementation has been
compiled and functionally validated on AMD Kria KV260.

| Component | Status |
|---|---|
| Python extension build | Passed |
| Symbolic reshape | Passed |
| DAG execution | Passed |
| Python wrapper integration | Passed |
| LeNet-5 sequential execution | Passed |
| LeNet-5 pipeline execution | Passed |
| MobileNetV2 sequential execution | Passed |
| MobileNetV2 pipeline execution | Passed |
| XRT resource release | Passed |
| Pipeline visualization | Passed |
| Complete hardware rebuild | Pending |

Software validation corresponds to reduced functional
tests rather than a complete performance evaluation.

## 12. License

The source code license is pending definition.

External datasets, model weights, hardware platforms,
and FPGA binaries remain subject to their respective
usage and distribution conditions.

