#include "batchnorm2d_fpga.hpp"
#include "fpga_runtime.hpp"
#include "fpga_profile.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <iostream>

#include <xrt/xrt/xrt_bo.h>
#include <xrt/xrt/xrt_device.h>
#include <xrt/xrt/xrt_kernel.h>


void batchnorm2d_fpga_forward(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float* output,
    int batch_size,
    int channels,
    int input_height,
    int input_width,
    float eps,
    bool affine,
    bool use_bias
)
{
    // ------------------------------------------
    // 1. VALIDACIONES
    // ------------------------------------------

    if (input == nullptr) {
        throw std::invalid_argument(
            "input no puede ser nullptr"
        );
    }

    if (running_mean == nullptr) {
        throw std::invalid_argument(
            "running_mean no puede ser nullptr"
        );
    }

    if (running_var == nullptr) {
        throw std::invalid_argument(
            "running_var no puede ser nullptr"
        );
    }

    if (output == nullptr) {
        throw std::invalid_argument(
            "output no puede ser nullptr"
        );
    }

    if (affine && weight == nullptr) {
        throw std::invalid_argument(
            "weight no puede ser nullptr cuando affine=true"
        );
    }

    if (affine && use_bias && bias == nullptr) {
        throw std::invalid_argument(
            "bias no puede ser nullptr cuando use_bias=true"
        );
    }

    if (
        batch_size <= 0 ||
        channels <= 0 ||
        input_height <= 0 ||
        input_width <= 0
    ) {
        throw std::invalid_argument(
            "Las dimensiones deben ser mayores que cero"
        );
    }


    // ------------------------------------------
    // 2. CÁLCULO DE TAMAÑOS
    // ------------------------------------------

    const std::size_t element_count =
        static_cast<std::size_t>(batch_size)
        * static_cast<std::size_t>(channels)
        * static_cast<std::size_t>(input_height)
        * static_cast<std::size_t>(input_width);

    const std::size_t input_bytes =
        element_count * sizeof(float);

    const std::size_t parameter_bytes =
        static_cast<std::size_t>(channels)
        * sizeof(float);


    // ------------------------------------------
    // 3. INICIO DE PREPARACIÓN
    // ------------------------------------------

    using Clock = fpga_profile::Clock;

    const auto t_prepare_start = Clock::now();

    auto& runtime = FpgaRuntime::instance();

    xrt::device& device = runtime.device();
    const xrt::uuid& uuid = runtime.uuid();

    xrt::kernel kernel(
        device,
        uuid,
        "batchnorm2d_forward"
    );


    // ------------------------------------------
    // 4. ASIGNACIÓN DE BUFFERS XRT
    // ------------------------------------------

    // Se conserva el manejo original de excepciones.

    auto reservar = [&](const char* nombre,
                        std::size_t bytes,
                        int argumento) -> xrt::bo
    {
        const auto grupo = kernel.group_id(argumento);

        try {
            return xrt::bo(device, bytes, grupo);
        }
        catch (const std::exception& error) {
            std::cerr << "[BN] FALLO " << nombre
                      << ": " << error.what() << std::endl;
            throw;
        }
    };

    auto input_bo =
        reservar("input", input_bytes, 0);

    auto weight_bo =
        reservar("weight", parameter_bytes, 1);

    auto bias_bo =
        reservar("bias", parameter_bytes, 2);

    auto running_mean_bo =
        reservar("running_mean", parameter_bytes, 3);

    auto running_var_bo =
        reservar("running_var", parameter_bytes, 4);

    auto output_bo =
        reservar("output", input_bytes, 5);


    // ------------------------------------------
    // 5. MAPEO DE BUFFERS
    // ------------------------------------------

    float* input_map =
        input_bo.map<float*>();

    float* weight_map =
        weight_bo.map<float*>();

    float* bias_map =
        bias_bo.map<float*>();

    float* running_mean_map =
        running_mean_bo.map<float*>();

    float* running_var_map =
        running_var_bo.map<float*>();

    float* output_map =
        output_bo.map<float*>();


    // ------------------------------------------
    // 6. COPIA DE ENTRADA CPU -> BUFFER XRT
    // NUEVA MEDICIÓN
    // ------------------------------------------

    const auto t_copy_input_start = Clock::now();

    std::copy_n(
        input,
        element_count,
        input_map
    );

    const auto t_copy_input_end = Clock::now();

    const double copy_input_ms =
        fpga_profile::milliseconds(
            t_copy_input_start,
            t_copy_input_end
        );


    // ------------------------------------------
    // 7. COPIA DE RUNNING_MEAN
    // NUEVA MEDICIÓN
    // ------------------------------------------

    const auto t_copy_running_mean_start = Clock::now();

    std::copy_n(
        running_mean,
        channels,
        running_mean_map
    );

    const auto t_copy_running_mean_end = Clock::now();

    const double copy_running_mean_ms =
        fpga_profile::milliseconds(
            t_copy_running_mean_start,
            t_copy_running_mean_end
        );


    // ------------------------------------------
    // 8. COPIA DE RUNNING_VAR
    // NUEVA MEDICIÓN
    // ------------------------------------------

    const auto t_copy_running_var_start = Clock::now();

    std::copy_n(
        running_var,
        channels,
        running_var_map
    );

    const auto t_copy_running_var_end = Clock::now();

    const double copy_running_var_ms =
        fpga_profile::milliseconds(
            t_copy_running_var_start,
            t_copy_running_var_end
        );


    // ------------------------------------------
    // 9. COPIA DE PESOS
    // NUEVA MEDICIÓN
    // ------------------------------------------

    double copy_weights_ms = 0.0;

    if (affine) {

        const auto t_copy_weights_start = Clock::now();

        std::copy_n(
            weight,
            channels,
            weight_map
        );

        const auto t_copy_weights_end = Clock::now();

        copy_weights_ms =
            fpga_profile::milliseconds(
                t_copy_weights_start,
                t_copy_weights_end
            );

    } else {

        // Se conserva la inicialización original.
        std::fill_n(
            weight_map,
            channels,
            1.0f
        );
    }


    // ------------------------------------------
    // 10. COPIA DE SESGOS
    // NUEVA MEDICIÓN
    // ------------------------------------------

    double copy_bias_ms = 0.0;

    if (affine && use_bias) {

        const auto t_copy_bias_start = Clock::now();

        std::copy_n(
            bias,
            channels,
            bias_map
        );

        const auto t_copy_bias_end = Clock::now();

        copy_bias_ms =
            fpga_profile::milliseconds(
                t_copy_bias_start,
                t_copy_bias_end
            );

    } else {

        // Se conserva la inicialización original.
        std::fill_n(
            bias_map,
            channels,
            0.0f
        );
    }


    // ------------------------------------------
    // 11. SINCRONIZACIÓN CPU -> FPGA (H2D)
    // ------------------------------------------

    const auto t_to_device_start = Clock::now();

    input_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    weight_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    bias_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    running_mean_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    running_var_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    const auto t_to_device_end = Clock::now();


    // ------------------------------------------
    // 12. LANZAMIENTO DEL KERNEL
    // ------------------------------------------

    auto run = kernel(
        input_bo,
        weight_bo,
        bias_bo,
        running_mean_bo,
        running_var_bo,
        output_bo,
        batch_size,
        channels,
        input_height,
        input_width,
        eps,
        affine,
        use_bias
    );

    const auto t_launch_end = Clock::now();


    // ------------------------------------------
    // 13. ESPERA DE FINALIZACIÓN
    // ------------------------------------------

    run.wait();

    const auto t_wait_end = Clock::now();


    // ------------------------------------------
    // 14. SINCRONIZACIÓN FPGA -> CPU (D2H)
    // ------------------------------------------

    output_bo.sync(
        XCL_BO_SYNC_BO_FROM_DEVICE
    );

    const auto t_from_device_end = Clock::now();


    // ------------------------------------------
    // 15. COPIA DE SALIDA BUFFER XRT -> CPU
    // ------------------------------------------

    std::copy_n(
        output_map,
        element_count,
        output
    );

    const auto t_copy_end = Clock::now();


    // ------------------------------------------
    // 16. REGISTRO DE MEDICIONES
    // ------------------------------------------

    fpga_profile::append(
        "BatchNorm2D",
        t_prepare_start,
        t_to_device_start,
        t_to_device_end,
        t_launch_end,
        t_wait_end,
        t_from_device_end,
        t_copy_end,
        copy_input_ms,
        copy_weights_ms,
        copy_bias_ms,
        copy_running_mean_ms,
        copy_running_var_ms
    );
}