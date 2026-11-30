# ============================================================
# Compilación de la interfaz PyTorch-FPGA
# AMD Kria KV260
# ============================================================

CXX := g++
PYTHON := python3

CXXFLAGS := -O2 -shared -std=c++17 -fPIC
PYBIND_INCLUDES := $(shell $(PYTHON) -m pybind11 --includes)


# ============================================================
# Directorios principales
# ============================================================

HOST_DIR := host
WRAPPERS_DIR := $(HOST_DIR)/wrappers
BINDINGS_DIR := $(HOST_DIR)/bindings
RUNTIME_DIR := $(HOST_DIR)/runtime


# ============================================================
# Includes
# ============================================================

INCLUDES := \
	-I/usr/include/xrt \
	-I/usr/include/xrt/deprecated \
	-I$(WRAPPERS_DIR)/Tanh \
	-I$(WRAPPERS_DIR)/Linear \
	-I$(WRAPPERS_DIR)/Conv2d \
	-I$(WRAPPERS_DIR)/AvgPool2d \
	-I$(WRAPPERS_DIR)/Depthwise \
	-I$(WRAPPERS_DIR)/Pointwise \
	-I$(WRAPPERS_DIR)/BatchNorm2d \
	-I$(WRAPPERS_DIR)/ReLU6 \
	-I$(WRAPPERS_DIR)/LayerAdd \
	-I$(RUNTIME_DIR)


# ============================================================
# Fuentes C++
# ============================================================

SOURCES := \
	$(BINDINGS_DIR)/pybind_fpga_module.cpp \
	$(WRAPPERS_DIR)/Tanh/tanh_fpga.cpp \
	$(WRAPPERS_DIR)/Linear/linear_fpga.cpp \
	$(WRAPPERS_DIR)/Conv2d/conv2d_fpga.cpp \
	$(WRAPPERS_DIR)/AvgPool2d/avgpool2d_fpga.cpp \
	$(WRAPPERS_DIR)/Depthwise/depthwise_fpga.cpp \
	$(WRAPPERS_DIR)/Pointwise/pointwise_fpga.cpp \
	$(WRAPPERS_DIR)/BatchNorm2d/batchnorm2d_fpga.cpp \
	$(WRAPPERS_DIR)/ReLU6/relu6_fpga.cpp \
	$(WRAPPERS_DIR)/LayerAdd/layeraad_fpga.cpp \
	$(RUNTIME_DIR)/fpga_runtime.cpp


# ============================================================
# Cabeceras
# ============================================================

HEADERS := \
	$(WRAPPERS_DIR)/Tanh/tanh_fpga.hpp \
	$(WRAPPERS_DIR)/Linear/linear_fpga.hpp \
	$(WRAPPERS_DIR)/Conv2d/conv2d_fpga.hpp \
	$(WRAPPERS_DIR)/AvgPool2d/avgpool2d_fpga.hpp \
	$(WRAPPERS_DIR)/Depthwise/depthwise_fpga.hpp \
	$(WRAPPERS_DIR)/Pointwise/pointwise_fpga.hpp \
	$(WRAPPERS_DIR)/BatchNorm2d/batchnorm2d_fpga.hpp \
	$(WRAPPERS_DIR)/ReLU6/relu6_fpga.hpp \
	$(WRAPPERS_DIR)/LayerAdd/layeradd_fpga.hpp \
	$(RUNTIME_DIR)/fpga_runtime.hpp \
	$(RUNTIME_DIR)/fpga_profile.hpp


# ============================================================
# Módulo Python
# ============================================================

TARGET := $(BINDINGS_DIR)/fpga_kernels$(shell python3-config --extension-suffix)

LIBS := -lxrt_coreutil -pthread -luuid


# ============================================================
# Configuración de benchmarks
# ============================================================

BENCHMARK_LENET5 := tests/benchmark_lenet5_fpga.py
BENCHMARK_MOBILENETV2 := tests/benchmark_mobilenetv2_fpga.py

IMAGES ?= 128
BATCH_SIZE ?= 1
REPEATS ?= 5
THREADS ?= 4
REST ?= 5

BENCHMARK_ARGS := \
	--images $(IMAGES) \
	--batch-size $(BATCH_SIZE) \
	--repeats $(REPEATS) \
	--threads $(THREADS) \
	--rest $(REST)


# ============================================================
# Entorno de ejecución Python
# ============================================================

RUN_PYTHON = \
	PYTHONPATH="$(CURDIR):$(CURDIR)/$(HOST_DIR):$(CURDIR)/$(BINDINGS_DIR)$${PYTHONPATH:+:$$PYTHONPATH}" \
	$(PYTHON) -u


# ============================================================
# Objetivos
# ============================================================

.PHONY: \
	all \
	clean \
	rebuild \
	test-lenet5 \
	test-mobilenetv2 \
	benchmark-lenet5-timing \
	benchmark-lenet5-monitored \
	benchmark-lenet5-xrt \
	benchmark-lenet5-xrt-monitored \
	benchmark-lenet5-smoke \
	benchmark-lenet5-monitor-smoke \
	benchmark-mobilenetv2-timing \
	benchmark-mobilenetv2-monitored \
	benchmark-mobilenetv2-xrt \
	benchmark-mobilenetv2-xrt-monitored \
	benchmark-mobilenetv2-smoke \
	benchmark-mobilenetv2-monitor-smoke

# ============================================================
# Compilación
# ============================================================

all: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS) Makefile
	$(CXX) $(CXXFLAGS) \
		$(PYBIND_INCLUDES) \
		$(INCLUDES) \
		$(SOURCES) \
		-o $(TARGET) \
		$(LIBS)


# ============================================================
# Limpieza
# ============================================================

clean:
	rm -f $(BINDINGS_DIR)/fpga_kernels*.so


# ============================================================
# Reconstrucción completa
# ============================================================

rebuild: clean all


# ============================================================
# Tests funcionales
# ============================================================

test-lenet5: $(TARGET)
	$(RUN_PYTHON) tests/test_lenet5_fpga.py


test-mobilenetv2: $(TARGET)
	@if [ -z "$(IMAGE)" ]; then \
		echo "Uso: make test-mobilenetv2 IMAGE=test_images/test_1.jpeg"; \
		exit 1; \
	fi
	$(RUN_PYTHON) tests/test_mobilenetv2_fpga.py "$(IMAGE)"


# ============================================================
# Benchmark LeNet-5: rendimiento
#
# Sin monitoreo de recursos.
# Sin perfilado XRT.
#
# Mide:
# - Tiempo total de inferencia
# - Tiempo amortizado por imagen
# - Throughput global
# - Accuracy
# - Matriz de confusión
# ============================================================

benchmark-lenet5-timing: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_LENET5) $(BENCHMARK_ARGS)


# ============================================================
# Benchmark LeNet-5: potencia y recursos
#
# Activa el monitor INA260.
#
# Mide:
# - Tiempo total de inferencia
# - Potencia media y máxima muestreada
# - Energía estimada
# - Utilización de CPU
# - Memoria RSS
# - Accuracy
# ============================================================

benchmark-lenet5-monitored: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_LENET5) \
		$(BENCHMARK_ARGS) \
		--monitor


# ============================================================
# Benchmark LeNet-5: perfilado XRT
#
# Activa las marcas temporales de los wrappers.
#
# Mide:
# - Preparación
# - Transferencias H2D
# - Lanzamiento XRT
# - Espera
# - Transferencias D2H
# - Copia de salida
# - Latencia de cada operación
# - Latencia XRT de la red
# - Throughput XRT por batch
# ============================================================

benchmark-lenet5-xrt: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_LENET5) \
		$(BENCHMARK_ARGS) \
		--profile-xrt


# ============================================================
# Benchmark LeNet-5: perfilado XRT + potencia
#
# Modalidad combinada para pruebas específicas.
# No sustituye los benchmarks independientes.
# ============================================================

benchmark-lenet5-xrt-monitored: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_LENET5) \
		$(BENCHMARK_ARGS) \
		--profile-xrt \
		--monitor


# ============================================================
# Validación rápida: perfilado XRT
#
# 1 imagen
# Batch 1
# 1 repetición
# Sin descanso
# ============================================================

benchmark-lenet5-smoke: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_LENET5) \
		--images 1 \
		--batch-size 1 \
		--repeats 1 \
		--threads 4 \
		--rest 0 \
		--profile-xrt


# ============================================================
# Validación rápida: sensor INA260
#
# 16 imágenes
# Batch 1
# 1 repetición
# Sin descanso
#
# Permite comprobar la generación de muestras
# de potencia y el cálculo de energía.
# ============================================================

benchmark-lenet5-monitor-smoke: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_LENET5) \
		--images 16 \
		--batch-size 1 \
		--repeats 1 \
		--threads 4 \
		--rest 0 \
		--monitor



# ============================================================
# Benchmark MobileNetV2: rendimiento
# ============================================================

benchmark-mobilenetv2-timing: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_MOBILENETV2) $(BENCHMARK_ARGS)


# ============================================================
# Benchmark MobileNetV2: potencia y recursos
# ============================================================

benchmark-mobilenetv2-monitored: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_MOBILENETV2) \
		$(BENCHMARK_ARGS) \
		--monitor


# ============================================================
# Benchmark MobileNetV2: perfilado XRT
# ============================================================

benchmark-mobilenetv2-xrt: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_MOBILENETV2) \
		$(BENCHMARK_ARGS) \
		--profile-xrt


# ============================================================
# Benchmark MobileNetV2: perfilado XRT + monitoreo
# ============================================================

benchmark-mobilenetv2-xrt-monitored: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_MOBILENETV2) \
		$(BENCHMARK_ARGS) \
		--profile-xrt \
		--monitor


# ============================================================
# Validación rápida: perfilado XRT
# ============================================================

benchmark-mobilenetv2-smoke: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_MOBILENETV2) \
		--images 2 \
		--batch-size 1 \
		--repeats 1 \
		--threads 4 \
		--rest 0 \
		--profile-xrt


# ============================================================
# Validación rápida: sensor INA260
# ============================================================

benchmark-mobilenetv2-monitor-smoke: $(TARGET)
	$(RUN_PYTHON) $(BENCHMARK_MOBILENETV2) \
		--images 2 \
		--batch-size 1 \
		--repeats 1 \
		--threads 4 \
		--rest 0 \
		--monitor