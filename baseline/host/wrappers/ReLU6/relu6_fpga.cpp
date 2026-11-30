#include "relu6_fpga.hpp"
#include "fpga_runtime.hpp"
#include "fpga_profile.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <stdexcept>

#include <xrt/xrt/xrt_bo.h>
#include <xrt/xrt/xrt_device.h>
#include <xrt/xrt/xrt_kernel.h>

void relu6_fpga_forward(
    const float* input,
    float* output,
    int size
)
{
    if (input == nullptr) {
        throw std::invalid_argument("input no puede ser nullptr");
    }

    if (output == nullptr) {
        throw std::invalid_argument("output no puede ser nullptr");
    }

    if (size <= 0) {
        throw std::invalid_argument("size debe ser mayor que cero");
    }

    const std::size_t elements = static_cast<std::size_t>(size);
    const std::size_t bytes = elements * sizeof(float);

    const auto t_prepare_start = fpga_profile::Clock::now();

    auto& runtime = FpgaRuntime::instance();
    auto& device = runtime.device();
    const auto& uuid = runtime.uuid();

    {
        // 1. Creación del objeto kernel.
        xrt::kernel kernel(device, uuid, "relu6_forward");

        // 2. Consulta de grupos de memoria y reserva de buffers.
        xrt::bo input_bo(device, bytes, kernel.group_id(0));
        xrt::bo output_bo(device, bytes, kernel.group_id(1));

        // 3. Mapeo de buffers.
        float* input_map = input_bo.map<float*>();
        float* output_map = output_bo.map<float*>();


        // -------------------------------------
        // 4. COPIA DE ENTRADA CPU -> BUFFER XRT
        // NUEVA MEDICIÓN
        // -------------------------------------

        const auto t_copy_input_start =
            fpga_profile::Clock::now();

        std::copy_n(
            input,
            elements,
            input_map
        );

        const auto t_copy_input_end =
            fpga_profile::Clock::now();

        const double copy_input_ms =
            fpga_profile::milliseconds(
                t_copy_input_start,
                t_copy_input_end
            );


        // -------------------------------------
        // 5. SINCRONIZACIÓN CPU -> FPGA (H2D)
        // -------------------------------------

        const auto t_to_device_start =
            fpga_profile::Clock::now();

        input_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        const auto t_to_device_end =
            fpga_profile::Clock::now();


        // -------------------------------------
        // 6. LANZAMIENTO DEL KERNEL
        // -------------------------------------

        auto run = kernel(input_bo, output_bo, size);

        const auto t_launch_end =
            fpga_profile::Clock::now();


        // -------------------------------------
        // 7. ESPERA DE FINALIZACIÓN
        // -------------------------------------

        run.wait();

        const auto t_wait_end =
            fpga_profile::Clock::now();


        // -------------------------------------
        // 8. SINCRONIZACIÓN FPGA -> CPU (D2H)
        // -------------------------------------

        output_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

        const auto t_from_device_end =
            fpga_profile::Clock::now();


        // -------------------------------------
        // 9. COPIA DE SALIDA BUFFER XRT -> CPU
        // -------------------------------------

        std::copy_n(
            output_map,
            elements,
            output
        );

        const auto t_copy_end =
            fpga_profile::Clock::now();


        // -------------------------------------
        // 10. REGISTRO DE MEDICIONES
        // -------------------------------------

        fpga_profile::append(
            "ReLU6",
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
}