#include "depthwise_fpga.hpp"
#include "fpga_runtime.hpp"
#include "fpga_profile.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <xrt/xrt/xrt_bo.h>
#include <xrt/xrt/xrt_device.h>
#include <xrt/xrt/xrt_kernel.h>


void depthwise_fpga_forward(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int channels,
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
            "bias no puede ser nullptr cuando use_bias=true"
        );
    }

    if (
        batch_size <= 0 ||
        channels <= 0 ||
        input_height <= 0 ||
        input_width <= 0 ||
        output_height <= 0 ||
        output_width <= 0 ||
        kernel_height <= 0 ||
        kernel_width <= 0 ||
        stride_height <= 0 ||
        stride_width <= 0
    ) {
        throw std::invalid_argument(
            "Las dimensiones deben ser mayores que cero"
        );
    }

    const std::size_t input_elements =
        static_cast<std::size_t>(batch_size)
        * channels
        * input_height
        * input_width;

    const std::size_t weight_elements =
        static_cast<std::size_t>(channels)
        * kernel_height
        * kernel_width;

    const std::size_t bias_elements =
        static_cast<std::size_t>(channels);

    const std::size_t output_elements =
        static_cast<std::size_t>(batch_size)
        * channels
        * output_height
        * output_width;

    const std::size_t input_bytes =
        input_elements * sizeof(float);

    const std::size_t weight_bytes =
        weight_elements * sizeof(float);

    const std::size_t bias_bytes =
        bias_elements * sizeof(float);

    const std::size_t output_bytes =
        output_elements * sizeof(float);


    // ---------------------------------------
    // 1. INICIO DE PREPARACIÓN
    // ---------------------------------------

    const auto t_prepare_start =
        fpga_profile::Clock::now();

    auto& runtime = FpgaRuntime::instance();

    xrt::device& device = runtime.device();
    const xrt::uuid& uuid = runtime.uuid();

    xrt::kernel kernel(
        device,
        uuid,
        "depthwise_conv2d_forward"
    );


    // ---------------------------------------
    // 2. ASIGNACIÓN DE BUFFERS XRT
    // ---------------------------------------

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


    // ---------------------------------------
    // 3. MAPEO DE BUFFERS
    // ---------------------------------------

    float* input_map =
        input_bo.map<float*>();

    float* weight_map =
        weight_bo.map<float*>();

    float* bias_map =
        bias_bo.map<float*>();

    float* output_map =
        output_bo.map<float*>();


    // ---------------------------------------
    // 4. COPIA DE ENTRADA CPU -> BUFFER XRT
    // NUEVA MEDICIÓN
    // ---------------------------------------

    const auto t_copy_input_start =
        fpga_profile::Clock::now();

    std::copy_n(
        input,
        input_elements,
        input_map
    );

    const auto t_copy_input_end =
        fpga_profile::Clock::now();

    const double copy_input_ms =
        fpga_profile::milliseconds(
            t_copy_input_start,
            t_copy_input_end
        );


    // ---------------------------------------
    // 5. COPIA DE PESOS CPU -> BUFFER XRT
    // NUEVA MEDICIÓN
    // ---------------------------------------

    const auto t_copy_weights_start =
        fpga_profile::Clock::now();

    std::copy_n(
        weight,
        weight_elements,
        weight_map
    );

    const auto t_copy_weights_end =
        fpga_profile::Clock::now();

    const double copy_weights_ms =
        fpga_profile::milliseconds(
            t_copy_weights_start,
            t_copy_weights_end
        );


    // ---------------------------------------
    // 6. COPIA DE SESGOS CPU -> BUFFER XRT
    // NUEVA MEDICIÓN
    // ---------------------------------------

    double copy_bias_ms = 0.0;

    if (use_bias) {

        const auto t_copy_bias_start =
            fpga_profile::Clock::now();

        std::copy_n(
            bias,
            bias_elements,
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
            bias_elements,
            0.0f
        );
    }


    // ---------------------------------------
    // 7. SINCRONIZACIÓN CPU -> FPGA (H2D)
    // ---------------------------------------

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


    // ---------------------------------------
    // 8. LANZAMIENTO DEL KERNEL
    // ---------------------------------------

    auto run = kernel(
        input_bo,
        weight_bo,
        bias_bo,
        output_bo,
        batch_size,
        channels,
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
        use_bias
    );

    const auto t_launch_end =
        fpga_profile::Clock::now();


    // ---------------------------------------
    // 9. ESPERA DE FINALIZACIÓN
    // ---------------------------------------

    run.wait();

    const auto t_wait_end =
        fpga_profile::Clock::now();


    // ---------------------------------------
    // 10. SINCRONIZACIÓN FPGA -> CPU (D2H)
    // ---------------------------------------

    output_bo.sync(
        XCL_BO_SYNC_BO_FROM_DEVICE
    );

    const auto t_from_device_end =
        fpga_profile::Clock::now();


    // ---------------------------------------
    // 11. COPIA DE SALIDA BUFFER XRT -> CPU
    // ---------------------------------------

    std::copy_n(
        output_map,
        output_elements,
        output
    );

    const auto t_copy_end =
        fpga_profile::Clock::now();


    // ---------------------------------------
    // 12. REGISTRO DE MEDICIONES
    // ---------------------------------------

    fpga_profile::append(
        "DepthwiseConv2D",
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