#include "tanh_fpga.hpp"
// Permite el runtime
#include "fpga_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <xrt/xrt/xrt_bo.h>
#include <xrt/xrt/xrt_device.h>
#include <xrt/xrt/xrt_kernel.h>

// Para medir con instrumentación
#include <chrono>
#include <iostream>
#include "fpga_profile.hpp"


void tanh_fpga_forward(
    const float* input,
    float* output,
    int size
)
{
    if (size <= 0) {
        throw std::invalid_argument(
            "size debe ser mayor que cero"
        );
    }

    if (input == nullptr) {
        throw std::invalid_argument(
            "input no puede ser nullptr"
        );
    }

    if (output == nullptr) {
        throw std::invalid_argument(
            "output no puede ser nullptr"
        );
    }

    if (size <= 0) {
        throw std::invalid_argument(
            "size debe ser mayor que cero"
        );
    }

    const std::size_t bytes =
        static_cast<std::size_t>(size)
        * sizeof(float);


    // --------------------------------------
    // 1. INICIO DE PREPARACIÓN
    // --------------------------------------

    const auto t_prepare_start =
        fpga_profile::Clock::now();

    auto& runtime = FpgaRuntime::instance();

    xrt::device& device = runtime.device();

    xrt::kernel kernel(
        device,
        runtime.uuid(),
        "tanh_forward"
    );


    // --------------------------------------
    // 2. ASIGNACIÓN DE BUFFERS XRT
    // --------------------------------------

    xrt::bo input_bo(
        device,
        bytes,
        kernel.group_id(0)
    );

    xrt::bo output_bo(
        device,
        bytes,
        kernel.group_id(1)
    );


    // --------------------------------------
    // 3. MAPEO DE BUFFERS
    // --------------------------------------

    float* input_map =
        input_bo.map<float*>();

    float* output_map =
        output_bo.map<float*>();


    // --------------------------------------
    // 4. COPIA DE ENTRADA CPU -> BUFFER XRT
    // NUEVA MEDICIÓN
    // --------------------------------------

    const auto t_copy_input_start =
        fpga_profile::Clock::now();

    std::copy_n(
        input,
        size,
        input_map
    );

    const auto t_copy_input_end =
        fpga_profile::Clock::now();

    const double copy_input_ms =
        fpga_profile::milliseconds(
            t_copy_input_start,
            t_copy_input_end
        );


    // --------------------------------------
    // 5. SINCRONIZACIÓN CPU -> FPGA (H2D)
    // --------------------------------------

    const auto t_to_device_start =
        fpga_profile::Clock::now();

    input_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    const auto t_to_device_end =
        fpga_profile::Clock::now();


    // --------------------------------------
    // 6. LANZAMIENTO DEL KERNEL
    // --------------------------------------

    auto run = kernel(
        input_bo,
        output_bo,
        size
    );

    const auto t_launch_end =
        fpga_profile::Clock::now();


    // --------------------------------------
    // 7. ESPERA DE FINALIZACIÓN
    // --------------------------------------

    run.wait();

    const auto t_wait_end =
        fpga_profile::Clock::now();


    // --------------------------------------
    // 8. SINCRONIZACIÓN FPGA -> CPU (D2H)
    // --------------------------------------

    output_bo.sync(
        XCL_BO_SYNC_BO_FROM_DEVICE
    );

    const auto t_from_device_end =
        fpga_profile::Clock::now();


    // --------------------------------------
    // 9. COPIA DE SALIDA BUFFER XRT -> CPU
    // --------------------------------------

    std::copy_n(
        output_map,
        size,
        output
    );

    const auto t_copy_end =
        fpga_profile::Clock::now();


    // --------------------------------------
    // 10. REGISTRO DE MEDICIONES
    // --------------------------------------

    fpga_profile::append(
        "Tanh",
        t_prepare_start,
        t_to_device_start,
        t_to_device_end,
        t_launch_end,
        t_wait_end,
        t_from_device_end,
        t_copy_end,
        copy_input_ms,
        0.0,    // No utiliza pesos
        0.0     // No utiliza sesgos
    );
}