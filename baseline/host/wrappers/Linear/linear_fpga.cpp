#include "linear_fpga.hpp"
// Permite el runtime
#include "fpga_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <xrt/xrt/xrt_bo.h>
#include <xrt/xrt/xrt_device.h>
#include <xrt/xrt/xrt_kernel.h>

// Añadido por mediciones
#include <chrono>
#include <iostream>
#include "fpga_profile.hpp"

void linear_fpga_forward(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_features,
    int out_features,
    bool use_bias
)
{
    if (input == nullptr) {
        throw std::invalid_argument(
            "input no puede ser nullptr"
        );
    }

    if (weight == nullptr) {
        throw std::invalid_argument(
            "weight no puede ser nullptr"
        );
    }

    if (output == nullptr) {
        throw std::invalid_argument(
            "output no puede ser nullptr"
        );
    }

    if (use_bias && bias == nullptr) {
        throw std::invalid_argument(
            "bias no puede ser nullptr cuando use_bias es true"
        );
    }

    if (
        batch_size <= 0 ||
        in_features <= 0 ||
        out_features <= 0
    ) {
        throw std::invalid_argument(
            "Las dimensiones deben ser mayores que cero"
        );
    }

    const std::size_t input_size =
        static_cast<std::size_t>(batch_size)
        * static_cast<std::size_t>(in_features);

    const std::size_t weight_size =
        static_cast<std::size_t>(out_features)
        * static_cast<std::size_t>(in_features);

    const std::size_t bias_size =
        static_cast<std::size_t>(out_features);

    const std::size_t output_size =
        static_cast<std::size_t>(batch_size)
        * static_cast<std::size_t>(out_features);

    const std::size_t input_bytes =
        input_size * sizeof(float);

    const std::size_t weight_bytes =
        weight_size * sizeof(float);

    const std::size_t bias_bytes =
        bias_size * sizeof(float);

    const std::size_t output_bytes =
        output_size * sizeof(float);


    // ----------------------------------------
    // 1. INICIO DE PREPARACIÓN
    // ----------------------------------------

    const auto t_prepare_start =
        fpga_profile::Clock::now();

    auto& runtime = FpgaRuntime::instance();

    xrt::device& device = runtime.device();

    xrt::kernel kernel(
        device,
        runtime.uuid(),
        "linear_forward"
    );


    // ----------------------------------------
    // 2. ASIGNACIÓN DE BUFFERS XRT
    // ----------------------------------------

    xrt::bo input_bo(
        device,
        input_bytes,
        kernel.group_id(0)
    );

    xrt::bo weight_bo(
        device,
        weight_bytes,
        kernel.group_id(1)
    );

    xrt::bo bias_bo(
        device,
        bias_bytes,
        kernel.group_id(2)
    );

    xrt::bo output_bo(
        device,
        output_bytes,
        kernel.group_id(3)
    );


    // ----------------------------------------
    // 3. MAPEO DE BUFFERS
    // ----------------------------------------

    float* input_map =
        input_bo.map<float*>();

    float* weight_map =
        weight_bo.map<float*>();

    float* bias_map =
        bias_bo.map<float*>();

    float* output_map =
        output_bo.map<float*>();


    // ----------------------------------------
    // 4. COPIA DE ENTRADA CPU -> BUFFER XRT
    // NUEVA MEDICIÓN
    // ----------------------------------------

    const auto t_copy_input_start =
        fpga_profile::Clock::now();

    std::copy_n(
        input,
        input_size,
        input_map
    );

    const auto t_copy_input_end =
        fpga_profile::Clock::now();

    const double copy_input_ms =
        fpga_profile::milliseconds(
            t_copy_input_start,
            t_copy_input_end
        );


    // ----------------------------------------
    // 5. COPIA DE PESOS CPU -> BUFFER XRT
    // NUEVA MEDICIÓN
    // ----------------------------------------

    const auto t_copy_weights_start =
        fpga_profile::Clock::now();

    std::copy_n(
        weight,
        weight_size,
        weight_map
    );

    const auto t_copy_weights_end =
        fpga_profile::Clock::now();

    const double copy_weights_ms =
        fpga_profile::milliseconds(
            t_copy_weights_start,
            t_copy_weights_end
        );


    // ----------------------------------------
    // 6. COPIA DE SESGOS CPU -> BUFFER XRT
    // NUEVA MEDICIÓN
    // ----------------------------------------

    double copy_bias_ms = 0.0;

    if (use_bias) {

        const auto t_copy_bias_start =
            fpga_profile::Clock::now();

        std::copy_n(
            bias,
            bias_size,
            bias_map
        );

        const auto t_copy_bias_end =
            fpga_profile::Clock::now();

        copy_bias_ms =
            fpga_profile::milliseconds(
                t_copy_bias_start,
                t_copy_bias_end
            );

    } else {

        // Se conserva la inicialización original.
        std::fill_n(
            bias_map,
            bias_size,
            0.0f
        );
    }


    // ----------------------------------------
    // 7. SINCRONIZACIÓN CPU -> FPGA (H2D)
    // ----------------------------------------

    const auto t_to_device_start =
        fpga_profile::Clock::now();

    input_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    weight_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    bias_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    const auto t_to_device_end =
        fpga_profile::Clock::now();


    // ----------------------------------------
    // 8. LANZAMIENTO DEL KERNEL
    // ----------------------------------------

    auto run = kernel(
        input_bo,
        weight_bo,
        bias_bo,
        output_bo,
        batch_size,
        in_features,
        out_features,
        use_bias
    );

    const auto t_launch_end =
        fpga_profile::Clock::now();


    // ----------------------------------------
    // 9. ESPERA DE FINALIZACIÓN
    // ----------------------------------------

    run.wait();

    const auto t_wait_end =
        fpga_profile::Clock::now();


    // ----------------------------------------
    // 10. SINCRONIZACIÓN FPGA -> CPU (D2H)
    // ----------------------------------------

    output_bo.sync(
        XCL_BO_SYNC_BO_FROM_DEVICE
    );

    const auto t_from_device_end =
        fpga_profile::Clock::now();


    // ----------------------------------------
    // 11. COPIA DE SALIDA BUFFER XRT -> CPU
    // ----------------------------------------

    std::copy_n(
        output_map,
        output_size,
        output
    );

    const auto t_copy_end =
        fpga_profile::Clock::now();


    // ----------------------------------------
    // 12. REGISTRO DE MEDICIONES
    // ----------------------------------------

    fpga_profile::append(
        "Linear",
        t_prepare_start,
        t_to_device_start,
        t_to_device_end,
        t_launch_end,
        t_wait_end,
        t_from_device_end,
        t_copy_end,
        copy_input_ms,
        copy_weights_ms,
        copy_bias_ms
    );
}