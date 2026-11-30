/* Wrapper/Host: corre en la CPU de la Kria.
 * Actúa como puente entre PyTorch y el kernel FPGA.
 */

#include "avgpool2d_fpga.hpp"
#include "fpga_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <xrt/xrt/xrt_bo.h>
#include <xrt/xrt/xrt_device.h>
#include <xrt/xrt/xrt_kernel.h>

// Instrumentación
#include <chrono>
#include <iostream>
#include "fpga_profile.hpp"


void avgpool2d_fpga_forward(
    const float* input,
    float* output,
    int batch_size,
    int input_channels,
    int input_height,
    int input_width,
    int output_height,
    int output_width,
    int kernel_height,
    int kernel_width,
    int stride_height,
    int stride_width,
    int padding_height,
    int padding_width,
    bool count_include_pad,
    bool use_divisor_override,
    int divisor_override
)
{
    // ----------------------------------------
    // 1. VALIDACIONES
    // ----------------------------------------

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

    if (
        batch_size <= 0 ||
        input_channels <= 0 ||
        input_height <= 0 ||
        input_width <= 0
    ) {
        throw std::invalid_argument(
            "Las dimensiones de entrada deben ser mayores que cero"
        );
    }

    if (
        output_height <= 0 ||
        output_width <= 0
    ) {
        throw std::invalid_argument(
            "Las dimensiones de salida deben ser mayores que cero"
        );
    }

    if (
        kernel_height <= 0 ||
        kernel_width <= 0
    ) {
        throw std::invalid_argument(
            "El tamaño del kernel debe ser mayor que cero"
        );
    }

    if (
        stride_height <= 0 ||
        stride_width <= 0
    ) {
        throw std::invalid_argument(
            "El stride debe ser mayor que cero"
        );
    }

    if (
        padding_height < 0 ||
        padding_width < 0
    ) {
        throw std::invalid_argument(
            "El padding no puede ser negativo"
        );
    }

    if (
        use_divisor_override &&
        divisor_override <= 0
    ) {
        throw std::invalid_argument(
            "divisor_override debe ser mayor que cero"
        );
    }

    // ----------------------------------------
    // 2. VALIDACIÓN DE DIMENSIONES DE SALIDA
    // ----------------------------------------

    const int expected_output_height =
        (
            input_height
            + 2 * padding_height
            - kernel_height
        ) / stride_height
        + 1;

    const int expected_output_width =
        (
            input_width
            + 2 * padding_width
            - kernel_width
        ) / stride_width
        + 1;

    if (
        output_height != expected_output_height ||
        output_width != expected_output_width
    ) {
        throw std::invalid_argument(
            "Las dimensiones de salida no coinciden con "
            "input, kernel, stride y padding"
        );
    }

    // ----------------------------------------
    // 3. CÁLCULO DE TAMAÑOS
    // ----------------------------------------

    const std::size_t input_size =
        static_cast<std::size_t>(batch_size)
        * static_cast<std::size_t>(input_channels)
        * static_cast<std::size_t>(input_height)
        * static_cast<std::size_t>(input_width);

    const std::size_t output_size =
        static_cast<std::size_t>(batch_size)
        * static_cast<std::size_t>(input_channels)
        * static_cast<std::size_t>(output_height)
        * static_cast<std::size_t>(output_width);

    const std::size_t input_bytes =
        input_size * sizeof(float);

    const std::size_t output_bytes =
        output_size * sizeof(float);


    // ----------------------------------------
    // 4. INICIO DE PREPARACIÓN
    // ----------------------------------------

    const auto t_prepare_start =
        fpga_profile::Clock::now();

    auto& runtime = FpgaRuntime::instance();

    xrt::device& device = runtime.device();

    xrt::kernel kernel(
        device,
        runtime.uuid(),
        "avg_pool2d_forward"
    );


    // ----------------------------------------
    // 5. ASIGNACIÓN DE BUFFERS XRT
    // ----------------------------------------

    xrt::bo input_bo(
        device,
        input_bytes,
        kernel.group_id(0)
    );

    xrt::bo output_bo(
        device,
        output_bytes,
        kernel.group_id(1)
    );


    // ----------------------------------------
    // 6. MAPEO DE BUFFERS
    // ----------------------------------------

    float* input_map =
        input_bo.map<float*>();

    float* output_map =
        output_bo.map<float*>();


    // ----------------------------------------
    // 7. COPIA DE ENTRADA CPU -> BUFFER XRT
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
    // 8. SINCRONIZACIÓN CPU -> FPGA (H2D)
    // ----------------------------------------

    const auto t_to_device_start =
        fpga_profile::Clock::now();

    input_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    const auto t_to_device_end =
        fpga_profile::Clock::now();


    // ----------------------------------------
    // 9. LANZAMIENTO DEL KERNEL
    // ----------------------------------------

    auto run = kernel(
        input_bo,
        output_bo,
        batch_size,
        input_channels,
        input_height,
        input_width,
        output_height,
        output_width,
        kernel_height,
        kernel_width,
        stride_height,
        stride_width,
        padding_height,
        padding_width,
        count_include_pad,
        use_divisor_override,
        divisor_override
    );

    const auto t_launch_end =
        fpga_profile::Clock::now();


    // ----------------------------------------
    // 10. ESPERA DE FINALIZACIÓN DEL KERNEL
    // ----------------------------------------

    run.wait();

    const auto t_wait_end =
        fpga_profile::Clock::now();


    // ----------------------------------------
    // 11. SINCRONIZACIÓN FPGA -> CPU (D2H)
    // ----------------------------------------

    output_bo.sync(
        XCL_BO_SYNC_BO_FROM_DEVICE
    );

    const auto t_from_device_end =
        fpga_profile::Clock::now();


    // ----------------------------------------
    // 12. COPIA DE SALIDA BUFFER XRT -> CPU
    // ----------------------------------------

    std::copy_n(
        output_map,
        output_size,
        output
    );

    const auto t_copy_end =
        fpga_profile::Clock::now();


    // ----------------------------------------
    // 13. REGISTRO DE MEDICIONES
    // ----------------------------------------

    fpga_profile::append(
        "AvgPool2D",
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