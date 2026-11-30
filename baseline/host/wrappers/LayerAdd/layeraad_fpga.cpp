#include "layeradd_fpga.hpp"
#include "fpga_profile.hpp"
#include "fpga_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <xrt/xrt/xrt_bo.h>
#include <xrt/xrt/xrt_device.h>
#include <xrt/xrt/xrt_kernel.h>


void layeradd_fpga_forward(
    const float* input1,
    const float* input2,
    float* output,
    int size,
    float alpha
)
{
    // -------------------------------------
    // 1. VALIDACIONES
    // -------------------------------------

    if (input1 == nullptr) {
        throw std::invalid_argument(
            "input1 no puede ser nullptr"
        );
    }

    if (input2 == nullptr) {
        throw std::invalid_argument(
            "input2 no puede ser nullptr"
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


    // -------------------------------------
    // 2. CÁLCULO DE TAMAÑOS
    // -------------------------------------

    const std::size_t element_count =
        static_cast<std::size_t>(size);

    const std::size_t buffer_bytes =
        element_count * sizeof(float);


    // -------------------------------------
    // 3. INICIO DE PREPARACIÓN
    // -------------------------------------

    const auto t_prepare_start =
        fpga_profile::Clock::now();

    auto& runtime = FpgaRuntime::instance();

    xrt::device& device = runtime.device();
    const xrt::uuid& uuid = runtime.uuid();

    xrt::kernel kernel(
        device,
        uuid,
        "layer_add_forward"
    );


    // -------------------------------------
    // 4. ASIGNACIÓN DE BUFFERS XRT
    // -------------------------------------

    xrt::bo input1_bo(
        device,
        buffer_bytes,
        kernel.group_id(0)
    );

    xrt::bo input2_bo(
        device,
        buffer_bytes,
        kernel.group_id(1)
    );

    xrt::bo output_bo(
        device,
        buffer_bytes,
        kernel.group_id(2)
    );


    // -------------------------------------
    // 5. MAPEO DE BUFFERS
    // -------------------------------------

    float* input1_map =
        input1_bo.map<float*>();

    float* input2_map =
        input2_bo.map<float*>();

    float* output_map =
        output_bo.map<float*>();


    // -------------------------------------
    // 6. COPIA DE PRIMERA ENTRADA
    // NUEVA MEDICIÓN
    // -------------------------------------

    const auto t_copy_input1_start =
        fpga_profile::Clock::now();

    std::copy_n(
        input1,
        element_count,
        input1_map
    );

    const auto t_copy_input1_end =
        fpga_profile::Clock::now();

    const double copy_input_ms =
        fpga_profile::milliseconds(
            t_copy_input1_start,
            t_copy_input1_end
        );


    // -------------------------------------
    // 7. COPIA DE SEGUNDA ENTRADA
    // NUEVA MEDICIÓN
    // -------------------------------------

    const auto t_copy_input2_start =
        fpga_profile::Clock::now();

    std::copy_n(
        input2,
        element_count,
        input2_map
    );

    const auto t_copy_input2_end =
        fpga_profile::Clock::now();

    const double copy_input2_ms =
        fpga_profile::milliseconds(
            t_copy_input2_start,
            t_copy_input2_end
        );


    // -------------------------------------
    // 8. SINCRONIZACIÓN CPU -> FPGA (H2D)
    // -------------------------------------

    const auto t_to_device_start =
        fpga_profile::Clock::now();

    input1_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    input2_bo.sync(
        XCL_BO_SYNC_BO_TO_DEVICE
    );

    const auto t_to_device_end =
        fpga_profile::Clock::now();


    // -------------------------------------
    // 9. LANZAMIENTO DEL KERNEL
    // -------------------------------------

    auto run = kernel(
        input1_bo,
        input2_bo,
        output_bo,
        size,
        alpha
    );

    const auto t_launch_end =
        fpga_profile::Clock::now();


    // -------------------------------------
    // 10. ESPERA DE FINALIZACIÓN
    // -------------------------------------

    run.wait();

    const auto t_wait_end =
        fpga_profile::Clock::now();


    // -------------------------------------
    // 11. SINCRONIZACIÓN FPGA -> CPU (D2H)
    // -------------------------------------

    output_bo.sync(
        XCL_BO_SYNC_BO_FROM_DEVICE
    );

    const auto t_from_device_end =
        fpga_profile::Clock::now();


    // -------------------------------------
    // 12. COPIA DE SALIDA
    // -------------------------------------

    std::copy_n(
        output_map,
        element_count,
        output
    );

    const auto t_copy_end =
        fpga_profile::Clock::now();


    // -------------------------------------
    // 13. REGISTRO DE MEDICIONES
    // -------------------------------------

    fpga_profile::append(
        "LayerAdd",
        t_prepare_start,
        t_to_device_start,
        t_to_device_end,
        t_launch_end,
        t_wait_end,
        t_from_device_end,
        t_copy_end,
        copy_input_ms,
        0.0,              // No utiliza pesos
        0.0,              // No utiliza sesgos
        0.0,              // No utiliza running_mean
        0.0,              // No utiliza running_var
        copy_input2_ms    // Segunda entrada
    );
}