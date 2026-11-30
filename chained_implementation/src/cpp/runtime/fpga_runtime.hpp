#ifndef FPGA_RUNTIME_HPP
#define FPGA_RUNTIME_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <xrt/xrt/xrt_bo.h>
#include <xrt/xrt/xrt_device.h>
#include <xrt/xrt/xrt_uuid.h>
#include <xrt/xrt/xrt_kernel.h>

#include "fpga_kernel_profile.hpp"

class PipelineWorkerTeam;

// Descripción de una operación del grafo.
struct OperationNode {
    std::string operation;
    std::vector<std::string> inputs;
    std::vector<std::string> parameters;
    std::string output;
    std::unordered_map<std::string, int> int_args;
    std::unordered_map<std::string, float> float_args;
};

// Estado de una operación para un batch.
enum class PipelineNodeState {
    Pending,
    Queued,
    Running,
    Completed
};

struct PipelineBatchState {
    std::size_t batch_id = 0;
    std::unordered_map<std::string, std::string> tensor_buffers;
    std::vector<PipelineNodeState> node_states;
    std::size_t completed_nodes = 0;
};

// Se conserva para compatibilidad con el código existente.
struct PipelineRunningOperation {
    std::size_t batch_index;
    std::size_t node_index;
    std::string kernel_name;
    xrt::run run;
};

// ------------------------------------------------------------
// Estadísticas de gestión de buffers (BO).
// Contadores acumulados desde reset_runtime_profile().
// ------------------------------------------------------------
struct BufferProfile {
    std::size_t created = 0;
    std::size_t reused = 0;

    // Motivos excluyentes por solicitud que requiere un BO nuevo.
    std::size_t pool_empty = 0;
    std::size_t group_mismatch = 0;
    std::size_t insufficient_capacity = 0;
    std::size_t recycled = 0;

    std::uint64_t created_requested_bytes = 0;
    std::uint64_t reused_requested_bytes = 0;
    std::uint64_t recycled_capacity_bytes = 0;

    // Búsqueda, creación, reutilización y reciclaje: regiones separadas.
    double lookup_ms = 0.0;
    double creation_ms = 0.0;
    double reuse_ms = 0.0;
    double recycle_ms = 0.0;
};

// Carga de parámetros persistentes, separada de la inferencia.
struct ParameterProfile {
    std::size_t loaded = 0;
    std::uint64_t logical_bytes = 0;
    double allocation_ms = 0.0;
    double copy_ms = 0.0;
    double sync_h2d_ms = 0.0;
    double lifetime_ms = 0.0;
    // Tiempo inclusivo: no sumarlo nuevamente con sus componentes.
    double total_ms = 0.0;
};

// Inicialización única del singleton, antes de la inferencia.
struct InitializationProfile {
    double device_open_ms = 0.0;
    double xclbin_load_ms = 0.0;
};

// Perfil acumulado por fase: construcción o repetición de inferencia.
struct RuntimeProfile {
    BufferProfile buffers;
    ParameterProfile parameters;
    std::size_t graph_finalizations = 0;
    double graph_finalize_ms = 0.0;
};

// ------------------------------------------------------------
// Runtime FPGA
// ------------------------------------------------------------
class FpgaRuntime {
public:
    static FpgaRuntime& instance();

    xrt::device& device();
    const xrt::uuid& uuid() const;

    // Gestión de buffers.
    xrt::bo& create_buffer(
        const std::string& id,
        std::size_t bytes,
        int memory_group
    );

    xrt::bo& load_parameter(
        const std::string& id,
        const float* values,
        std::size_t count,
        int memory_group
    );

    xrt::bo& buffer(const std::string& id);
    bool has_buffer(const std::string& id) const;

    void configure_lifetime(
        const std::string& id,
        std::size_t consumers,
        bool persistent = false
    );

    void consume_buffer(const std::string& id);
    void release_buffer(const std::string& id);

    std::size_t buffer_count() const;
    std::size_t pooled_buffer_count() const;
    std::size_t reuse_count() const;
    void clear_pool();

    // Construcción y consulta del grafo.
    void clear_graph();
    void add_graph_input(const std::string& tensor_id);
    void add_graph_parameter(const std::string& parameter_id);
    void add_operation(const OperationNode& node);
    void set_graph_outputs(const std::vector<std::string>& tensor_ids);
    void finalize_graph();

    const std::vector<OperationNode>& graph_nodes() const;
    const std::vector<std::size_t>& graph_execution_order() const;
    std::size_t graph_consumers(const std::string& tensor_id) const;

    // Ciclo de ejecución secuencial.
    void begin_graph_execution();
    xrt::bo& create_graph_output_buffer(
        const std::string& id,
        std::size_t bytes,
        int memory_group
    );
    void complete_graph_operation(std::size_t node_index);
    void end_graph_execution();
    void execute_graph();

    // Pipeline multihilo. max_inflight=0 admite todos los batches.
    void execute_pipeline(
        std::vector<PipelineBatchState>& batches,
        std::size_t max_inflight = 0
    );

    xrt::kernel& get_kernel(const std::string& name);

    // Control del perfilado: cambiar únicamente con el runtime inactivo.
    void set_profiling_enabled(bool enabled);
    bool profiling_enabled() const;

    // Reinicia las métricas, sin eliminar BO, parámetros ni kernels.
    // Consultar y reiniciar únicamente con el runtime inactivo.
    void reset_runtime_profile();
    RuntimeProfile runtime_profile() const;
    InitializationProfile initialization_profile() const;

    // Exportaciones originales: conservar sus métricas y semántica.
    void export_sequential_profiles(const std::string& csv_path);
    void export_pipeline_profiles(const std::string& csv_path);

    void shutdown();

private:
    FpgaRuntime();
    ~FpgaRuntime();
    FpgaRuntime(const FpgaRuntime&) = delete;
    FpgaRuntime& operator=(const FpgaRuntime&) = delete;

    // Protege el acceso al mapa de kernels.
    std::mutex kernels_mutex_;

    // Conserva los trabajadores entre llamadas al pipeline.
    std::unique_ptr<PipelineWorkerTeam> pipeline_workers_;

    // Debe construirse antes de device_ para medir su inicialización.
    InitializationProfile initialization_profile_;

    // Recursos XRT.
    xrt::device device_;
    xrt::uuid uuid_;
    std::unordered_map<std::string, xrt::kernel> kernels_;

    // Buffers activos y sus registros.
    std::unordered_map<std::string, xrt::bo> buffers_;
    std::unordered_map<std::string, int> memory_groups_;
    std::unordered_map<std::string, std::size_t> remaining_consumers_;
    std::unordered_map<std::string, bool> persistent_;

    // Buffers disponibles para reutilización.
    std::vector<std::pair<int, xrt::bo>> pool_;
    std::size_t reuse_count_ = 0;
    std::size_t pipeline_execution_id_ = 0;

    // Descripción del grafo.
    std::vector<OperationNode> graph_nodes_;
    std::unordered_set<std::string> graph_inputs_;
    std::unordered_set<std::string> graph_parameters_;
    std::vector<std::string> graph_outputs_;
    std::vector<std::size_t> graph_order_;
    std::unordered_map<std::string, std::size_t> graph_consumers_;

    // Estado de ejecución.
    bool graph_finalized_ = false;
    bool graph_running_ = false;
    std::size_t graph_next_node_ = 0;

    // Perfilado experimental. Por compatibilidad comienza activo.
    bool profiling_enabled_ = true;
    RuntimeProfile runtime_profile_;

    // Perfil secuencial original.
    struct SequentialProfile {
        double validation_ms = 0.0;
        double preparation_ms = 0.0;
        double closing_ms = 0.0;
        double total_ms = 0.0;
        std::vector<double> node_times;
        std::vector<double> wrapper_times;
        std::vector<double> preparation_times;
        std::vector<double> completion_times;
        std::vector<fpga_kernel_profile::Sample> kernel_samples;
    };

    SequentialProfile sequential_profile_;
    std::vector<SequentialProfile> sequential_profiles_;

    // Perfil pipeline original.
    struct PipelineSample {
        std::size_t batch = 0;
        double queue = 0.0;
        double preparation = 0.0;
        double launch = 0.0;
        double wait = 0.0;
        double mutex = 0.0;
        double held = 0.0;
        double completion = 0.0;
        double latency = 0.0;
        double launch_at_ms = 0.0;
        double wait_begin_at_ms = 0.0;
        double wait_end_at_ms = 0.0;
    };

    std::vector<std::vector<PipelineSample>> pipeline_samples_;
    double pipeline_total_ms_ = 0.0;
};

#endif // FPGA_RUNTIME_HPP