// Runtime: administra la memoria y la ejecución del grafo en la FPGA.
// XRT (Xilinx Runtime) permite controlar la FPGA desde la CPU.
// BO (Buffer Object) es el objeto XRT que representa un buffer de datos.
#include "fpga_runtime.hpp"

#include "tanh_fpga.hpp"
#include "relu6_fpga.hpp"
#include "linear_fpga.hpp"
#include "conv2d_fpga.hpp"
#include "avgpool2d_fpga.hpp"
#include "pointwise_fpga.hpp"
#include "depthwise_fpga.hpp"
#include "batchnorm2d_fpga.hpp"
#include "layeradd_fpga.hpp"
#include "pipeline_workers.hpp"

#include <optional>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <exception>
#include <memory>

#include <algorithm>
#include <iostream>
#include <xrt/xrt/xrt_kernel.h>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <string>
#include <utility>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <initializer_list>

#include <fstream>
#include <cstdlib>

namespace {
using ProfileClock = std::chrono::steady_clock;
ProfileClock::time_point profile_time(bool enabled) {
    return enabled ? ProfileClock::now() : ProfileClock::time_point{};
}
double profile_ms(ProfileClock::time_point a, ProfileClock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
} // namespace


// ------------------------------------------------------------
// 1. Instancia compartida e inicialización
// ------------------------------------------------------------
// Singleton: devuelve la misma instancia del runtime en cada llamada.
FpgaRuntime& FpgaRuntime::instance()
{
    // Se construye en la primera llamada y se conserva para las siguientes.
    static FpgaRuntime instance;
    return instance;
}


// Abre el dispositivo 0 y carga el xclbin, el binario de los kernels FPGA.
FpgaRuntime::FpgaRuntime() : device_([this]() {
    // La estructura initialization_profile_ ya está construida.
    const auto start = ProfileClock::now();
    xrt::device device(0);
    initialization_profile_.device_open_ms = profile_ms(start, ProfileClock::now());
    return device;
}())
{
    const std::string xclbin_path =
        "/lib/firmware/xilinx/fpga_accelerators/fpga_kernels.xclbin";
        //"/lib/firmware/xilinx/fpga_accelerators_optimizado/fpga_kernels.xclbin";    
    std::cout << "[FpgaRuntime] Cargando: " << xclbin_path << std::endl;
    // Guarda el identificador del binario cargado para abrir sus kernels.
    const auto load_start = ProfileClock::now();
    uuid_ = device_.load_xclbin(xclbin_path);
    initialization_profile_.xclbin_load_ms = profile_ms(load_start, ProfileClock::now());
}


// Cierra los trabajadores antes de destruir los recursos XRT.
FpgaRuntime::~FpgaRuntime()
{
    pipeline_workers_.reset();
}


// Permiten consultar el dispositivo y el UUID (identificador del xclbin).
xrt::device& FpgaRuntime::device() { return device_; }
const xrt::uuid& FpgaRuntime::uuid() const { return uuid_; }

// ------------------------------------------------------------
// 2. Reserva, persistencia y reutilización de buffers
// ------------------------------------------------------------
// Asocia un ID a un BO reutilizable o reserva uno nuevo.
xrt::bo& FpgaRuntime::create_buffer(const std::string& id,
                                    std::size_t bytes,
                                    int memory_group)
{
    if (id.empty())
        throw std::invalid_argument("El identificador no puede estar vacío");
    if (bytes == 0)
        throw std::invalid_argument("El tamaño del buffer debe ser positivo");
    if (has_buffer(id))
        throw std::invalid_argument("Ya existe un buffer: " + id);

    // El pool guarda BO libres, este runtime reutiliza solo los del mismo
    // grupo de memoria y con capacidad suficiente para los bytes solicitados.
    const bool profile = profiling_enabled_;
    auto& stats = runtime_profile_.buffers;
    const auto lookup_start = profile_time(profile);
    bool matching_group = false;
    const bool empty = pool_.empty();
    for (auto it = pool_.begin(); it != pool_.end(); ++it) {
        if (profile && it->first == memory_group) matching_group = true;
        const bool ignore_group =
            std::getenv("FPGA_IGNORE_MEMORY_GROUP") != nullptr;

        if ((ignore_group || it->first == memory_group)
            && it->second.size() >= bytes) {

            const int actual_group = it->first;

            if (ignore_group && actual_group != memory_group) {
                std::cerr << "[CROSS_GROUP_REUSE]"
                          << " id=" << id
                          << " actual_group=" << actual_group
                          << " requested_group=" << memory_group
                          << " capacity_bytes=" << it->second.size()
                          << std::endl;
            }
            const auto reuse_start = profile_time(profile);
            if (profile) stats.lookup_ms += profile_ms(lookup_start, reuse_start);
            // Pasa el BO al registro de buffers activos sin copiar los datos del tensor.
            buffers_.emplace(id, std::move(it->second));
            pool_.erase(it);
            memory_groups_.emplace(id, actual_group);
            ++reuse_count_;
            auto& bo = buffers_.at(id);
            if (profile) {
                stats.reuse_ms += profile_ms(reuse_start, ProfileClock::now());
                ++stats.reused;
                stats.reused_requested_bytes += bytes;
            }
            return bo;
        }
    }

    // Si el pool no ofrece un BO compatible, lo construye dentro de buffers_.
    const auto creation_start = profile_time(profile);
    if (profile) stats.lookup_ms += profile_ms(lookup_start, creation_start);
    const bool memdiag = std::getenv("FPGA_MEM_DIAG") != nullptr
                         && graph_running_;

    const auto report_memory = [&](const char* event) {
        std::size_t active_bytes = 0;
        std::size_t pool_bytes = 0;
        std::size_t persistent_bytes = 0;

        for (const auto& entry : buffers_) {
            active_bytes += entry.second.size();

            const auto it = persistent_.find(entry.first);
            if (it != persistent_.end() && it->second)
                persistent_bytes += entry.second.size();
        }

        for (const auto& entry : pool_)
            pool_bytes += entry.second.size();

        constexpr double MiB = 1024.0 * 1024.0;

        std::cerr << "[MEMDIAG] " << event
                  << " id=" << id
                  << " requested_MiB=" << bytes / MiB
                  << " group=" << memory_group
                  << " active_count=" << buffers_.size()
                  << " active_MiB=" << active_bytes / MiB
                  << " persistent_MiB=" << persistent_bytes / MiB
                  << " pool_count=" << pool_.size()
                  << " pool_MiB=" << pool_bytes / MiB
                  << " total_MiB=" << (active_bytes + pool_bytes) / MiB
                  << std::endl;

        std::ifstream meminfo("/proc/meminfo");
        std::string line;

        while (std::getline(meminfo, line)) {
            if (line.find("MemAvailable:") == 0 ||
                line.find("CmaTotal:") == 0 ||
                line.find("CmaFree:") == 0)
                std::cerr << "[MEMDIAG] " << line << std::endl;
        }
    };

    auto result = [&]() {
        if (memdiag)
            report_memory("BEFORE_ALLOC");

        try {
            auto allocation =
                buffers_.try_emplace(id, device_, bytes, memory_group);

            if (memdiag)
                report_memory("ALLOC_OK");

            return allocation;
        } catch (...) {
            if (memdiag) {
                report_memory("ALLOC_FAILED");

                for (const auto& entry : pool_) {
                    std::cerr << "[MEMDIAG] POOL_BO"
                              << " group=" << entry.first
                              << " capacity_bytes=" << entry.second.size()
                              << std::endl;
                }

                for (const auto& entry : buffers_) {
                    const auto it = persistent_.find(entry.first);
                    if (it == persistent_.end() || !it->second) {
                        std::cerr << "[MEMDIAG] ACTIVE_BO"
                                  << " id=" << entry.first
                                  << " capacity_bytes=" << entry.second.size()
                                  << std::endl;
                    }
                }
            }

            throw;
        }
    }();
    memory_groups_.emplace(id, memory_group);
    if (profile) {
        stats.creation_ms += profile_ms(creation_start, ProfileClock::now());
        ++stats.created;
        stats.created_requested_bytes += bytes;
        if (empty) ++stats.pool_empty;
        else if (!matching_group) ++stats.group_mismatch;
        else ++stats.insufficient_capacity;
    }
    return result.first->second;
}

// Carga parámetros float32 y los conserva para reutilizarlos entre ejecuciones
xrt::bo& FpgaRuntime::load_parameter(const std::string& id,
                                      const float* values,
                                      std::size_t count,
                                      int memory_group)
{
    if (graph_running_)
        throw std::logic_error("No se pueden cargar parámetros durante la ejecución");
    if (values == nullptr || count == 0 ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::invalid_argument("Datos o tamaño de parámetro inválidos");
   

    const bool profile = profiling_enabled_;
    const auto total_start = profile_time(profile);
    xrt::bo& bo = create_buffer(id, count * sizeof(float), memory_group);
    const auto allocation_end = profile_time(profile);
    try {
        // map() permite escribir desde la CPU en la parte del BO accesible al host.
        const auto copy_start = profile_time(profile);
        std::copy_n(values, count, bo.map<float*>());
        const auto copy_end = profile_time(profile);

        // Sincroniza lo escrito para que la FPGA pueda leer los parámetros.
        const auto sync_start = profile_time(profile);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        const auto sync_end = profile_time(profile);
        const auto lifetime_start = profile_time(profile);
        configure_lifetime(id, 0, true);
        if (profile) {
            const auto end = ProfileClock::now();
            auto& stats = runtime_profile_.parameters;
            ++stats.loaded;
            stats.logical_bytes += count * sizeof(float);
            stats.allocation_ms += profile_ms(total_start, allocation_end);
            stats.copy_ms += profile_ms(copy_start, copy_end);
            stats.sync_h2d_ms += profile_ms(sync_start, sync_end);
            stats.lifetime_ms += profile_ms(lifetime_start, end);
            stats.total_ms += profile_ms(total_start, end);
        }
    } catch (...) {
        // Revierte la carga incompleta y vuelve a propagar el error.
        release_buffer(id);
        throw;
    }
    return bo;
}

// Devuelve el BO activo asociado al ID; falla si ese ID no existe.
xrt::bo& FpgaRuntime::buffer(const std::string& id)
{
    auto it = buffers_.find(id);
    if (it == buffers_.end())
        throw std::out_of_range("Buffer no encontrado: " + id);
    return it->second;
}

// Comprueba si el ID pertenece al registro de buffers activos.
bool FpgaRuntime::has_buffer(const std::string& id) const
{
    return buffers_.find(id) != buffers_.end();
}

// Registra los usos pendientes y la persistencia del buffer.
// Si falla el registro, revierte los cambios parciales.
void FpgaRuntime::configure_lifetime(
    const std::string& id,
    std::size_t consumers,
    bool persistent
)
{
    if (!has_buffer(id))
        throw std::out_of_range("Buffer no encontrado: " + id);

    if (!persistent && consumers == 0)
        throw std::invalid_argument(
            "Un temporal debe tener consumidores"
        );

    if (remaining_consumers_.count(id) || persistent_.count(id))
        throw std::logic_error(
            "El ciclo de vida ya fue configurado: " + id
        );

    remaining_consumers_.emplace(id, consumers);

    try {
        persistent_.emplace(id, persistent);
    } catch (...) {
        remaining_consumers_.erase(id);
        throw;
    }
}

// Descuenta un uso terminado y recicla el BO temporal cuando ya no quedan usos.
void FpgaRuntime::consume_buffer(const std::string& id)
{
    if (!has_buffer(id))
        throw std::out_of_range("Buffer no encontrado: " + id);
    auto it = remaining_consumers_.find(id);
    if (it == remaining_consumers_.end())
        throw std::logic_error("No se registraron consumidores: " + id);
    if (it->second == 0)
        throw std::logic_error("Se consumió más veces de lo registrado: " + id);

    --it->second;
    if (it->second == 0 && !persistent_.at(id))
        release_buffer(id);
}

// Retira el ID activo y guarda el BO en el pool para reutilizar su memoria.
// Debe llamarse después de que terminen los kernels que usan ese BO.
void FpgaRuntime::release_buffer(const std::string& id)
{
    auto it = buffers_.find(id);
    if (it == buffers_.end())
        throw std::out_of_range("Buffer no encontrado: " + id);

    auto pending = remaining_consumers_.find(id);
    if (pending != remaining_consumers_.end() && pending->second != 0)
        throw std::logic_error("Buffer con consumidores pendientes: " + id);

    const bool profile = profiling_enabled_;
    const auto recycle_start = profile_time(profile);
    const auto capacity = profile ? it->second.size() : 0;
    const int group = memory_groups_.at(id);
    // Conserva el BO junto con su grupo; borra únicamente su registro anterior.
    pool_.emplace_back(group, std::move(it->second));
    buffers_.erase(it);
    memory_groups_.erase(id);
    remaining_consumers_.erase(id);
    persistent_.erase(id);
    if (profile) {
        auto& stats = runtime_profile_.buffers;
        stats.recycle_ms += profile_ms(recycle_start, ProfileClock::now());
        ++stats.recycled;
        stats.recycled_capacity_bytes += capacity;
    }
}

// Consultas: cantidad de BO activos, BO libres y reutilizaciones acumuladas.
std::size_t FpgaRuntime::buffer_count() const { return buffers_.size(); }
std::size_t FpgaRuntime::pooled_buffer_count() const { return pool_.size(); }
std::size_t FpgaRuntime::reuse_count() const { return reuse_count_; }
// Descarta los BO libres conservados para reutilización.
void FpgaRuntime::clear_pool() { pool_.clear(); }

// ------------------------------------------------------------
// 3. Registro y validación del grafo
// ------------------------------------------------------------
// Borra la descripción del grafo; esta función no elimina los BO existentes.
void FpgaRuntime::clear_graph()
{
    if (graph_running_)
        throw std::logic_error("No se puede borrar un grafo en ejecución");
    graph_nodes_.clear();
    graph_inputs_.clear();
    graph_parameters_.clear();
    graph_outputs_.clear();
    graph_order_.clear();
    graph_consumers_.clear();
    graph_finalized_ = false;
}

// Declara un tensor de entrada por su ID; todavía no carga sus datos.
void FpgaRuntime::add_graph_input(const std::string& id)
{
    if (graph_finalized_)
        throw std::logic_error("El grafo ya fue finalizado");
    if (id.empty() || graph_parameters_.count(id) || !graph_inputs_.insert(id).second)
        throw std::invalid_argument("Entrada de grafo inválida o repetida: " + id);
}

// Declara el ID de un parámetro que deberá estar cargado antes de ejecutar.
void FpgaRuntime::add_graph_parameter(const std::string& id)
{
    if (graph_finalized_)
        throw std::logic_error("El grafo ya fue finalizado");
    if (id.empty() || graph_inputs_.count(id) || !graph_parameters_.insert(id).second)
        throw std::invalid_argument("Parámetro de grafo inválido o repetido: " + id);
}

// Guarda un OperationNode: operación, IDs de tensores y argumentos del kernel.
// El nodo describe el trabajo; registrarlo todavía no lo ejecuta.
void FpgaRuntime::add_operation(const OperationNode& node)
{
    if (graph_finalized_)
        throw std::logic_error("El grafo ya fue finalizado");
    if (node.operation.empty() || node.output.empty() || node.inputs.empty())
        throw std::invalid_argument("La operación necesita nombre, entradas y salida");
    graph_nodes_.push_back(node);
}

// Indica qué tensores deben conservarse como resultados finales.
void FpgaRuntime::set_graph_outputs(const std::vector<std::string>& ids)
{
    if (graph_finalized_)
        throw std::logic_error("El grafo ya fue finalizado");
    if (ids.empty())
        throw std::invalid_argument("El grafo necesita al menos una salida");
    graph_outputs_ = ids;
}

// Valida el DAG (grafo dirigido sin ciclos), ordena sus nodos y cuenta los usos
// de cada tensor. El orden respeta las dependencias entre operaciones.
void FpgaRuntime::finalize_graph()
{
    const bool profile = profiling_enabled_;
    const auto finalize_start = profile_time(profile);
    if (graph_finalized_)
        throw std::logic_error("El grafo ya fue finalizado");
    if (graph_outputs_.empty())
        throw std::logic_error("Primero configure las salidas del grafo");

    // Mapa tensor → nodo productor. Se prepara localmente para no guardar
    // un resultado parcial si alguna validación falla.

    // 7. Relaciona cada tensor con el nodo que lo produce(ejecución pipeline)
    std::unordered_map<std::string, std::size_t> producer;
    for (std::size_t i = 0; i < graph_nodes_.size(); ++i) {
        const auto& id = graph_nodes_[i].output;
        if (graph_inputs_.count(id) || graph_parameters_.count(id) ||
            !producer.emplace(id, i).second)
            throw std::invalid_argument("Tensor producido más de una vez: " + id);
    }

    // dependents[i]: nodos que necesitan la salida del nodo i.
    // indegree[i]: dependencias que faltan para poder ordenar ese nodo.
    // consumers[id]: cantidad de usos del tensor registrada en el grafo.
    std::vector<std::vector<std::size_t>> dependents(graph_nodes_.size());
    std::vector<std::size_t> indegree(graph_nodes_.size(), 0);
    std::unordered_map<std::string, std::size_t> consumers;

    for (std::size_t i = 0; i < graph_nodes_.size(); ++i) {
        const auto& node = graph_nodes_[i];
        for (const auto& input : node.inputs) {
            if (!graph_inputs_.count(input) && !producer.count(input))
                throw std::invalid_argument("Entrada sin productor: " + input);
            // Cada aparición de una entrada cuenta, aunque se repita en un mismo nodo.
            ++consumers[input];
            if (const auto it = producer.find(input); it != producer.end()) {
                dependents[it->second].push_back(i);
                ++indegree[i];
            }
        }
        for (const auto& param : node.parameters) {
            if (!graph_parameters_.count(param))
                throw std::invalid_argument("Parámetro no registrado: " + param);
        }
    }

    std::unordered_set<std::string> unique_outputs;
    for (const auto& id : graph_outputs_) {
        if (!graph_inputs_.count(id) && !producer.count(id))
            throw std::invalid_argument("Salida sin productor: " + id);
        if (!unique_outputs.insert(id).second)
            throw std::invalid_argument("Salida del grafo repetida: " + id);
        // Añade una reserva para que el resultado final sobreviva hasta su descarga.
        ++consumers[id];
    }

    // Cola de índices de nodos sin dependencias pendientes: el primero en entrar
    // es el primero en salir. size_t se utiliza aquí como tipo de índice.
    std::queue<std::size_t> ready;
    for (std::size_t i = 0; i < indegree.size(); ++i)
        if (indegree[i] == 0) ready.push(i);

    std::vector<std::size_t> order;
    // Ordenamiento topológico: añade un nodo y desbloquea sus sucesores.
    // Aquí solo se calcula el orden; todavía no se ejecutan kernels.
    while (!ready.empty()) {
        const auto i = ready.front();
        ready.pop();
        order.push_back(i);
        for (const auto successor : dependents[i])
            if (--indegree[successor] == 0) ready.push(successor);
    }
    // Si quedan nodos sin ordenar, existe una dependencia circular.
    if (order.size() != graph_nodes_.size())
        throw std::invalid_argument("El grafo contiene un ciclo");

    // Guarda el orden y los contadores solo después de validar todo el grafo.
    graph_order_ = std::move(order);
    graph_consumers_ = std::move(consumers);
    graph_finalized_ = true;
    if (profile) {
        ++runtime_profile_.graph_finalizations;
        runtime_profile_.graph_finalize_ms += profile_ms(finalize_start, ProfileClock::now());
    }
}

// Permite consultar los nodos registrados sin copiar el vector.
const std::vector<OperationNode>& FpgaRuntime::graph_nodes() const
{
    return graph_nodes_;
}

// Devuelve los índices de los nodos en el orden válido de ejecución.
const std::vector<std::size_t>& FpgaRuntime::graph_execution_order() const
{
    if (!graph_finalized_)
        throw std::logic_error("El grafo no fue finalizado");
    return graph_order_;
}

// Consulta los usos calculados al finalizar el grafo, incluida la reserva
// de una salida final; no es el contador de usos restantes durante la ejecución.
std::size_t FpgaRuntime::graph_consumers(const std::string& id) const
{
    if (!graph_finalized_)
        throw std::logic_error("El grafo no fue finalizado");
    const auto it = graph_consumers_.find(id);
    return it == graph_consumers_.end() ? 0 : it->second;
}

// ------------------------------------------------------------
// 4. Ciclo de vida de los buffers en la ejecución secuencial
// ------------------------------------------------------------
// Valida los recursos e inicia la ejecución secuencial.
// Un fallo durante la preparación conserva los BO existentes
// y revierte los contadores añadidos por esta llamada.
void FpgaRuntime::begin_graph_execution()
{
    if (!graph_finalized_ || graph_running_)
        throw std::logic_error(
            "El DAG debe estar finalizado e inactivo"
        );

    // Las entradas deben existir y no tener un ciclo de vida previo.
    for (const auto& id : graph_inputs_) {
        if (!has_buffer(id))
            throw std::logic_error(
                "Falta el buffer de entrada: " + id
            );

        if (remaining_consumers_.count(id) || persistent_.count(id))
            throw std::logic_error(
                "Entrada con ciclo de vida previo: " + id
            );
    }

    // Los parámetros deben existir y tener registros coherentes.
    for (const auto& id : graph_parameters_) {
        if (!has_buffer(id))
            throw std::logic_error(
                "Falta el buffer de parámetro: " + id
            );

        const auto lifetime = remaining_consumers_.find(id);
        const auto persistence = persistent_.find(id);

        const bool has_lifetime =
            lifetime != remaining_consumers_.end();

        const bool has_persistence =
            persistence != persistent_.end();

        if (has_lifetime != has_persistence)
            throw std::logic_error(
                "Ciclo de vida incompleto del parámetro: " + id
            );

        if (has_persistence && !persistence->second)
            throw std::logic_error(
                "Parámetro no persistente: " + id
            );
    }

    // Las salidas anteriores deben haberse descargado o liberado.
    for (const auto& node : graph_nodes_) {
        if (has_buffer(node.output))
            throw std::logic_error(
                "Salida ya asignada antes de ejecutar: " +
                node.output
            );
    }
 
    // Registra únicamente los IDs cuyo ciclo de vida se añadirá.
    std::vector<std::string> configured_ids;
    configured_ids.reserve(
        graph_parameters_.size() + graph_inputs_.size()
    );

    try {
        for (const auto& id : graph_parameters_) {
            if (!remaining_consumers_.count(id)) {
                configured_ids.push_back(id);
                configure_lifetime(id, 0, true);
            }
        }

        for (const auto& id : graph_inputs_) {
            const auto consumers = graph_consumers(id);

            configured_ids.push_back(id);
            configure_lifetime(id, consumers, consumers == 0);
        }
    } catch (...) {
        // Los BO permanecen disponibles; solo revierte la preparación.
        for (const auto& id : configured_ids) {
            remaining_consumers_.erase(id);
            persistent_.erase(id);
        }

        throw;
    }

    graph_next_node_ = 0;
    graph_running_ = true;
}

// Reserva la salida del siguiente nodo y registra cuántos usos tendrá.
xrt::bo& FpgaRuntime::create_graph_output_buffer(const std::string& id,
                                                  std::size_t bytes,
                                                  int memory_group)
{
    if (!graph_running_ || graph_next_node_ >= graph_order_.size())
        throw std::logic_error("No hay un nodo pendiente de ejecución");
    const auto& expected = graph_nodes_.at(graph_order_[graph_next_node_]);
    if (id != expected.output)
        throw std::logic_error("La salida no corresponde al siguiente nodo: " + id);

    auto& bo = create_buffer(id, bytes, memory_group);
    configure_lifetime(id, graph_consumers(id));
    return bo;
}

// Después de terminar el kernel, consume sus entradas y avanza al siguiente nodo.
void FpgaRuntime::complete_graph_operation(std::size_t node_index)
{
    if (!graph_running_ || graph_next_node_ >= graph_order_.size() ||
        graph_order_[graph_next_node_] != node_index)
        throw std::logic_error("El nodo no sigue el orden del DAG");

    const auto& node = graph_nodes_.at(node_index);
    if (!has_buffer(node.output))
        throw std::logic_error("El nodo no tiene buffer de salida: " + node.output);
    for (const auto& id : node.inputs)
        if (!has_buffer(id))
            throw std::logic_error("Falta buffer de entrada: " + id);

    // Descuenta cada argumento de entrada; una entrada repetida cuenta varias veces.
    for (const auto& id : node.inputs)
        consume_buffer(id);
    ++graph_next_node_;
}

// Cierra la ejecución si todos los nodos terminaron. Las salidas conservan
// su reserva hasta descargarlas y llamar a consume_buffer(id).
void FpgaRuntime::end_graph_execution()
{
    if (!graph_running_ || graph_next_node_ != graph_order_.size())
        throw std::logic_error("La ejecución del DAG está incompleta");
    graph_running_ = false;
    graph_next_node_ = 0;
}

// ------------------------------------------------------------
// 5. Ejecución secuencial del grafo
// ------------------------------------------------------------
// Ejecuta un nodo a la vez: cada wrapper espera a que termine su kernel.
void FpgaRuntime::execute_graph()
{
    using Clock = std::chrono::steady_clock;

    const bool profile = profiling_enabled_;

    const auto profile_now = [profile]() {
        return profile ? Clock::now() : Clock::time_point{};
    };

    const auto execution_start = profile_now();
    
    if (!graph_finalized_ || graph_running_)
        throw std::logic_error("El DAG debe estar finalizado e inactivo");

    // Comprueba las operaciones admitidas y la cantidad de entradas y parámetros.
    const auto validation_start = profile_now();
    for (const auto& node : graph_nodes_) {
        const auto& name = node.operation;
        if (name != "ReLU6" && name != "Tanh" && name != "LayerAdd" &&
            name != "Linear" && name != "Conv2D" && name != "AvgPool2D" &&
            name != "Pointwise" && name != "Depthwise" && name != "BatchNorm2D")
            throw std::invalid_argument("Operación FPGA no soportada: " + name);
        const std::size_t input_count = name == "LayerAdd" ? 2 : 1;
        const std::size_t parameter_count =
            name == "BatchNorm2D" ? 4 :
            (name == "Linear" || name == "Conv2D" ||
             name == "Pointwise" || name == "Depthwise") ? 2 : 0;
        if (node.inputs.size() != input_count ||
            node.parameters.size() != parameter_count)
            throw std::invalid_argument("Número de entradas o parámetros incorrecto: " + name);
    }
    const auto validation_end = profile_now();

    const double t_validation =
        std::chrono::duration<double, std::milli>(
            validation_end - validation_start
        ).count();

    // Solo limpia recursos cuando la preparación terminó correctamente.
    bool execution_started = false;

    const std::size_t profile_size = profile ? graph_nodes_.size() : 0;
    std::vector<double> node_times(profile_size, 0.0);
    std::vector<double> completion_times(profile_size, 0.0);
    std::vector<double> wrapper_times(profile_size, 0.0);
    std::vector<double> preparation_times(profile_size, 0.0);
    std::vector<fpga_kernel_profile::Sample> kernel_samples(profile_size);
  

    try {
        const auto preparation_start = profile_now();
        begin_graph_execution();
        execution_started = true;
        const auto preparation_end = profile_now();

        const double t_preparation =
            std::chrono::duration<double, std::milli>(
                preparation_end - preparation_start
            ).count();

        for (const auto index : graph_order_) {    
        const auto& node = graph_nodes_.at(index);
        
        const auto node_start = profile_now();
        
        const auto& name = node.operation;
        // Funciones locales para leer argumentos del nodo actual.
        // [&] permite acceder por referencia a las variables del contexto.
        const auto arg = [&](const char* key) -> int {
            const auto it = node.int_args.find(key);
            if (it == node.int_args.end())
                throw std::invalid_argument("Falta argumento " + std::string(key) + " en " + name);
            return it->second;
        };

        
        const auto farg = [&](const char* key) -> float {
            const auto it = node.float_args.find(key);
            if (it == node.float_args.end())
                throw std::invalid_argument("Falta argumento " + std::string(key) + " en " + name);
            return it->second;
        };
        // Resuelve los IDs de entradas y parámetros como referencias a sus BO.
        const auto input = [&](std::size_t i) -> xrt::bo& {
            return buffer(node.inputs.at(i));
        };
        const auto parameter = [&](std::size_t i) -> xrt::bo& {
            return buffer(node.parameters.at(i));
        };
        // Calcula los bytes de la salida float32 y reserva su BO.
        // Rechaza dimensiones no positivas y multiplicaciones que desborden size_t.
        const auto output = [&](std::initializer_list<int> dimensions,
                                const char* kernel_name,
                                int output_index) -> xrt::bo& {
            std::size_t count = 1;
            for (const int dim : dimensions) {
                if (dim <= 0 || count > std::numeric_limits<std::size_t>::max() /
                                             static_cast<std::size_t>(dim))
                    throw std::invalid_argument("Dimensión inválida en " + name);
                count *= static_cast<std::size_t>(dim);
            }
            if (count > std::numeric_limits<std::size_t>::max() / sizeof(float))
                throw std::overflow_error("Buffer demasiado grande");

            // Obtiene el objeto que representa al kernel.
            auto& kernel = get_kernel(kernel_name);
            // Obtiene el grupo de memoria conectado al argumento de salida del kernel.
            const int group = kernel.group_id(output_index);

            auto& bo = create_graph_output_buffer(
                node.output,
                count * sizeof(float),
                group
            );

            return bo;
        };

        fpga_kernel_profile::Capture capture(
            profile ? &kernel_samples[index] : nullptr
        );
        // Selecciona el wrapper de cada operación y le entrega sus BO y argumentos.
        // El último número de output() es el índice del argumento de salida del kernel.
        const auto wrapper_start = profile_now();
        const double t_node_preparation =
            std::chrono::duration<double, std::milli>(
                wrapper_start - node_start
            ).count();
        
        if (name == "ReLU6") {
          
            const int size = arg("size");
            auto& out = output({size}, "relu6_forward", 1);
            relu6_fpga_forward(input(0), out, size);
        } else if (name == "Tanh") {
            const int size = arg("size");
            auto& out = output({size}, "tanh_forward", 1);
            tanh_fpga_forward(input(0), out, size);
        } else if (name == "LayerAdd") {
            const int size = arg("size");
            const float alpha = farg("alpha");
            auto& out = output({size}, "layer_add_forward", 2);
            layeradd_fpga_forward(input(0), input(1), out, size, alpha);
        } else if (name == "Linear") {
            const int batch = arg("batch_size"), in = arg("in_features");
            const int out_features = arg("out_features");
            auto& out = output({batch, out_features}, "linear_forward", 3);
            linear_fpga_forward(input(0), parameter(0), parameter(1), out,
                                batch, in, out_features, arg("use_bias") != 0);
        } else if (name == "Conv2D") {
            const int b = arg("batch_size"), ic = arg("input_channels");
            const int ih = arg("input_height"), iw = arg("input_width");
            const int oc = arg("output_channels"), oh = arg("output_height");
            const int ow = arg("output_width");
            auto& out = output({b, oc, oh, ow}, "conv2d_forward", 3);
            conv2d_fpga_forward(input(0), parameter(0), parameter(1), out,
                b, ic, ih, iw, oc, oh, ow, arg("kernel_height"),
                arg("kernel_width"), arg("stride_height"), arg("stride_width"),
                arg("padding_height"), arg("padding_width"), arg("use_bias") != 0);
        } else if (name == "AvgPool2D") {
            const int b = arg("batch_size"), c = arg("input_channels");
            const int ih = arg("input_height"), iw = arg("input_width");
            const int oh = arg("output_height"), ow = arg("output_width");
            auto& out = output({b, c, oh, ow}, "avg_pool2d_forward", 1);
            avgpool2d_fpga_forward(input(0), out, b, c, ih, iw, oh, ow,
                arg("kernel_height"), arg("kernel_width"),
                arg("stride_height"), arg("stride_width"),
                arg("padding_height"), arg("padding_width"),
                arg("count_include_pad") != 0, arg("use_divisor_override") != 0,
                arg("divisor_override"));
        } else if (name == "Pointwise") {
            const int b = arg("batch_size"), ic = arg("input_channels");
            const int ih = arg("input_height"), iw = arg("input_width");
            const int oc = arg("output_channels");
            auto& out = output({b, oc, ih, iw}, "pointwise_conv2d_forward", 3);
            pointwise_fpga_forward(input(0), parameter(0), parameter(1), out,
                b, ic, ih, iw, oc, arg("use_bias") != 0);
        } else if (name == "Depthwise") {
            const int b = arg("batch_size"), c = arg("channels");
            const int ih = arg("input_height"), iw = arg("input_width");
            const int oh = arg("output_height"), ow = arg("output_width");
            auto& out = output({b, c, oh, ow}, "depthwise_conv2d_forward", 3);
            depthwise_fpga_forward(input(0), parameter(0), parameter(1), out,
                b, c, ih, iw, oh, ow, arg("kernel_height"), arg("kernel_width"),
                arg("stride_height"), arg("stride_width"),
                arg("padding_height"), arg("padding_width"), arg("use_bias") != 0);
        } else if (name == "BatchNorm2D") {
            const int b = arg("batch_size"), c = arg("channels");
            const int h = arg("input_height"), w = arg("input_width");
            const float eps = farg("eps");
            auto& out = output({b, c, h, w}, "batchnorm2d_forward", 5);
            batchnorm2d_fpga_forward(input(0), parameter(0), parameter(1),
                parameter(2), parameter(3), out,
                b, c, h, w, eps, arg("affine") != 0, arg("use_bias") != 0);
        }
        const auto wrapper_end = profile_now();

        const double t_wrapper =
            std::chrono::duration<double, std::milli>(
                wrapper_end - wrapper_start
            ).count();
        const auto completion_start = profile_now();
        // El wrapper ya terminó: ahora pueden descontarse los usos de sus entradas.
        complete_graph_operation(index);
        const auto completion_end = profile_now();

        const double t_completion =
            std::chrono::duration<double, std::milli>(
                completion_end - completion_start
            ).count();

        const auto node_end = profile_now();

        const double t_node =
            std::chrono::duration<double, std::milli>(
                node_end - node_start
            ).count();

        if (profile) {
            node_times[index] = t_node;
            completion_times[index] = t_completion;
            wrapper_times[index] = t_wrapper;
            preparation_times[index] = t_node_preparation;
        }

    }
    const auto closing_start = profile_now();
    end_graph_execution();

    const auto closing_end = profile_now();

    const double t_closing =
        std::chrono::duration<double, std::milli>(
            closing_end - closing_start
        ).count();


    const auto execution_end = profile_now();

    const double t_total =
        std::chrono::duration<double, std::milli>(
            execution_end - execution_start
        ).count();
    

    if (profile) {
        sequential_profile_.validation_ms = t_validation;
        sequential_profile_.preparation_ms = t_preparation;
        sequential_profile_.closing_ms = t_closing;
        sequential_profile_.total_ms = t_total;

        sequential_profile_.node_times = std::move(node_times);
        sequential_profile_.wrapper_times = std::move(wrapper_times);
        sequential_profile_.preparation_times = std::move(preparation_times);
        sequential_profile_.completion_times = std::move(completion_times);
        sequential_profile_.kernel_samples = std::move(kernel_samples);
        sequential_profiles_.push_back(sequential_profile_);
    }

    } catch (...) {
        // begin_graph_execution() ya revierte su preparación parcial.
        // Conserva los buffers anteriores si la ejecución no comenzó.
        if (!execution_started)
            throw;

        // Descarta un BO y sus registros sin incorporarlo al pool.
        const auto discard = [&](const std::string& id) {
            buffers_.erase(id);
            memory_groups_.erase(id);
            remaining_consumers_.erase(id);
            persistent_.erase(id);
        };

        // Las entradas pertenecen a la ejecución iniciada.
        for (const auto& id : graph_inputs_)
            discard(id);

        // La preparación confirmó que estos IDs estaban libres.
        // Cualquier salida presente fue creada durante esta ejecución.
        for (const auto& node : graph_nodes_)
            discard(node.output);

        graph_running_ = false;
        graph_next_node_ = 0;

        throw;
    }
}

void FpgaRuntime::set_profiling_enabled(bool enabled)
{
    if (graph_running_) {
        throw std::logic_error(
            "No se puede modificar el perfilado durante la ejecución"
        );
    }

    profiling_enabled_ = enabled;
}

bool FpgaRuntime::profiling_enabled() const
{
    return profiling_enabled_;
}



void FpgaRuntime::reset_runtime_profile()
{
    if (graph_running_) throw std::logic_error("El grafo debe estar inactivo");
    runtime_profile_ = RuntimeProfile{};
    sequential_profile_ = SequentialProfile{};
    sequential_profiles_.clear();
    pipeline_samples_.clear();
    pipeline_total_ms_ = 0.0;
}

RuntimeProfile FpgaRuntime::runtime_profile() const
{
    if (graph_running_) throw std::logic_error("El grafo debe estar inactivo");
    return runtime_profile_;
}

InitializationProfile FpgaRuntime::initialization_profile() const
{
    return initialization_profile_;
}

void FpgaRuntime::export_sequential_profiles(const std::string& csv_path)
{
    // No crear archivos si no existen perfiles pendientes.
    if (sequential_profiles_.empty())
        return;

    // Verificar si el archivo existe y contiene datos.
    std::ifstream existing(csv_path, std::ios::binary | std::ios::ate);

    const bool write_header =
        !existing || existing.tellg() == std::streampos(0);

    existing.close();

    // Abrir el archivo sin sobrescribir mediciones anteriores.
    std::ofstream csv(csv_path, std::ios::app);

    if (!csv)
        throw std::runtime_error("No se pudo abrir el CSV de perfilado");

    // Encabezado: se escribe únicamente si el archivo está vacío.
    if (write_header) {
        csv << "batch_id,node_id,operation,"
            "validation_ms,preparation_ms,closing_ms,total_ms,"
            "node_ms,wrapper_ms,node_preparation_ms,completion_ms,"
            "launch_ms,wait_ms,launch_count,wait_count\n";
    }

    // Recorrer los perfiles de las ejecuciones secuenciales.
    for (std::size_t b = 0; b < sequential_profiles_.size(); ++b) {

        const auto& profile = sequential_profiles_[b];

        // Recorrer los nodos del DAG.
        for (std::size_t i = 0; i < profile.node_times.size(); ++i) {

            csv << b << ","
                << i << ","
                << graph_nodes_.at(i).operation << ","
                << profile.validation_ms << ","
                << profile.preparation_ms << ","
                << profile.closing_ms << ","
                << profile.total_ms << ","
                << profile.node_times.at(i) << ","
                << profile.wrapper_times.at(i) << ","
                << profile.preparation_times.at(i) << ","
                << profile.completion_times.at(i) << ","
                << profile.kernel_samples.at(i).launch_ms << ","
                << profile.kernel_samples.at(i).wait_ms << ","
                << profile.kernel_samples.at(i).launch_count << ","
                << profile.kernel_samples.at(i).wait_count << "\n";
        }
    }

    // Verificar que la escritura haya terminado correctamente.
    csv.flush();

    if (!csv)
        throw std::runtime_error("Error al escribir el CSV de perfilado");

    csv.close();

    if (!csv)
        throw std::runtime_error("Error al cerrar el CSV de perfilado");

    // Vaciar únicamente después de una exportación correcta.
    sequential_profiles_.clear();
}

// ------------------------------------------------------------
// 6. Pipeline de varios batches
// ------------------------------------------------------------
// Cada batch ejecuta el mismo grafo con activaciones propias y parámetros
// compartidos, permite solapar kernels distintos, con un trabajo activo por nombre
// admite ReLU6, Tanh, Linear, Conv2D, AvgPool2D, Pointwise, Depthwise,
// BatchNorm2D y LayerAdd.
void FpgaRuntime::execute_pipeline(
    std::vector<PipelineBatchState>& batches,
    std::size_t max_inflight
)
{
    using Clock = std::chrono::steady_clock;
    const bool profile = profiling_enabled_;
    const auto profile_now = [profile]() {
        return profile ? Clock::now() : Clock::time_point{};
    };
    const auto execution_start = profile_now();

    // Validar y preparar el plan ANTES de iniciar los trabajadores.
    if (!graph_finalized_ || graph_running_) {
        throw std::logic_error("El grafo debe estar finalizado e inactivo");
    }
    if (batches.empty() || graph_nodes_.empty()) {
        throw std::invalid_argument("El pipeline necesita batches y operaciones");
    }

    struct NodePlan {
        std::string kernel_name;
        std::size_t output_bytes;
        int output_argument;
    };
    std::vector<NodePlan> plans;
    plans.reserve(graph_nodes_.size());
    std::unordered_map<std::string, std::size_t> producers;

    const auto required_int = [](const OperationNode& node, const char* key) -> int {
        const auto it = node.int_args.find(key);
        if (it == node.int_args.end())
            throw std::invalid_argument("Falta argumento " + std::string(key) + " en " + node.operation);
        return it->second;
    };
    const auto required_float = [](const OperationNode& node, const char* key) -> float {
        const auto it = node.float_args.find(key);
        if (it == node.float_args.end() || !std::isfinite(it->second))
            throw std::invalid_argument("Argumento ausente o no finito: " + std::string(key) + " en " + node.operation);
        return it->second;
    };
    const auto checked_tensor_bytes = [](std::initializer_list<int> dimensions) {
        std::size_t count = 1;
        const auto maximum = std::numeric_limits<std::size_t>::max();
        for (const int dimension : dimensions) {
            if (dimension <= 0)
                throw std::invalid_argument("Las dimensiones deben ser mayores que cero");
            const auto value = static_cast<std::size_t>(dimension);
            if (count > maximum / value)
                throw std::overflow_error("Cantidad de elementos demasiado grande");
            count *= value;
        }
        if (count > maximum / sizeof(float))
            throw std::overflow_error("Tamano de buffer demasiado grande");
        return count * sizeof(float);
    };

    for (const auto& id : graph_parameters_) {
        const auto lifetime = remaining_consumers_.find(id);
        const auto persistence = persistent_.find(id);
        if (!has_buffer(id) || lifetime == remaining_consumers_.end() ||
            persistence == persistent_.end() || !persistence->second)
            throw std::logic_error("Falta un parametro persistente: " + id);
    }

    for (std::size_t i = 0; i < graph_nodes_.size(); ++i) {
        const auto& node = graph_nodes_[i];
        const auto& name = node.operation;
        if (name != "ReLU6" && name != "Tanh" && name != "LayerAdd" &&
            name != "Linear" && name != "Conv2D" && name != "AvgPool2D" &&
            name != "Pointwise" && name != "Depthwise" && name != "BatchNorm2D")
            throw std::invalid_argument("Operacion no admitida por el pipeline: " + name);
        const std::size_t input_count = name == "LayerAdd" ? 2 : 1;
        const std::size_t parameter_count = name == "BatchNorm2D" ? 4 :
            (name == "Linear" || name == "Conv2D" || name == "Pointwise" || name == "Depthwise") ? 2 : 0;
        if (node.inputs.size() != input_count || node.parameters.size() != parameter_count)
            throw std::invalid_argument("Numero de entradas o parametros incorrecto: " + name);
        for (const auto& id : node.parameters)
            if (!graph_parameters_.count(id))
                throw std::invalid_argument("Parametro no registrado: " + id);

        const auto arg = [&](const char* key) { return required_int(node, key); };
        const auto parameter_fits = [&](std::size_t index, std::size_t bytes) {
            if (buffer(node.parameters.at(index)).size() < bytes)
                throw std::invalid_argument("Parametro insuficiente en " + name);
        };

        if (name == "ReLU6" || name == "Tanh" || name == "LayerAdd") {
            const auto bytes = checked_tensor_bytes({arg("size")});
            if (name == "LayerAdd") required_float(node, "alpha");
            plans.push_back({name == "ReLU6" ? "relu6_forward" :
                             name == "Tanh" ? "tanh_forward" : "layer_add_forward",
                             bytes, name == "LayerAdd" ? 2 : 1});
        } else if (name == "Linear") {
            const int b = arg("batch_size"), in = arg("in_features"), out = arg("out_features");
            arg("use_bias");
            checked_tensor_bytes({b, in});
            parameter_fits(0, checked_tensor_bytes({out, in}));
            parameter_fits(1, checked_tensor_bytes({out}));
            plans.push_back({"linear_forward", checked_tensor_bytes({b, out}), 3});
        } else if (name == "Pointwise") {
            const int b = arg("batch_size"), ic = arg("input_channels"), oc = arg("output_channels");
            const int h = arg("input_height"), w = arg("input_width");
            arg("use_bias");
            checked_tensor_bytes({b, ic, h, w});
            parameter_fits(0, checked_tensor_bytes({oc, ic}));
            parameter_fits(1, checked_tensor_bytes({oc}));
            plans.push_back({"pointwise_conv2d_forward", checked_tensor_bytes({b, oc, h, w}), 3});
        } else if (name == "BatchNorm2D") {
            const int b = arg("batch_size"), c = arg("channels");
            const int h = arg("input_height"), w = arg("input_width");
            const float eps = required_float(node, "eps");
            if (eps <= 0.0f) throw std::invalid_argument("eps debe ser positivo");
            arg("affine"); arg("use_bias");
            const auto bytes = checked_tensor_bytes({b, c, h, w});
            const auto param_bytes = checked_tensor_bytes({c});
            for (std::size_t p = 0; p < 4; ++p) parameter_fits(p, param_bytes);
            plans.push_back({"batchnorm2d_forward", bytes, 5});
        } else {
            // Conv2D, Depthwise y AvgPool2D comparten la geometria espacial.
            const int b = arg("batch_size");
            const int c = name == "Depthwise" ? arg("channels") : arg("input_channels");
            const int ih = arg("input_height"), iw = arg("input_width");
            const int oh = arg("output_height"), ow = arg("output_width");
            const int kh = arg("kernel_height"), kw = arg("kernel_width");
            const int sh = arg("stride_height"), sw = arg("stride_width");
            const int ph = arg("padding_height"), pw = arg("padding_width");
            checked_tensor_bytes({b, c, ih, iw});
            if (oh <= 0 || ow <= 0 || kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0)
                throw std::invalid_argument("Dimensiones o stride invalidos en " + name);
            if (ph < 0 || pw < 0)
                throw std::invalid_argument("Padding negativo en " + name);
            const std::int64_t nh = static_cast<std::int64_t>(ih) + 2LL * ph - kh;
            const std::int64_t nw = static_cast<std::int64_t>(iw) + 2LL * pw - kw;
            if (nh < 0 || nw < 0 || nh / sh + 1 != oh || nw / sw + 1 != ow)
                throw std::invalid_argument("Dimensiones de salida incorrectas en " + name);
            if (name == "AvgPool2D") {
                arg("count_include_pad");
                const bool use_override = arg("use_divisor_override") != 0;
                const int divisor = arg("divisor_override");
                if (use_override && divisor <= 0)
                    throw std::invalid_argument("divisor_override debe ser positivo");
                plans.push_back({"avg_pool2d_forward", checked_tensor_bytes({b, c, oh, ow}), 1});
            } else if (name == "Conv2D") {
                const int oc = arg("output_channels");
                arg("use_bias");
                parameter_fits(0, checked_tensor_bytes({oc, c, kh, kw}));
                parameter_fits(1, checked_tensor_bytes({oc}));
                plans.push_back({"conv2d_forward", checked_tensor_bytes({b, oc, oh, ow}), 3});
            } else {
                arg("use_bias");
                parameter_fits(0, checked_tensor_bytes({c, kh, kw}));
                parameter_fits(1, checked_tensor_bytes({c}));
                plans.push_back({"depthwise_conv2d_forward", checked_tensor_bytes({b, c, oh, ow}), 3});
            }
        }
        if (graph_consumers(node.output) == 0)
            throw std::invalid_argument("Nodo sin consumidores ni salida: " + node.output);
        producers.emplace(node.output, i);
    }

    std::unordered_set<std::string> unique_inputs;
    std::vector<std::string> input_ids;
    for (const auto& batch : batches) {
        if (batch.tensor_buffers.size() != graph_inputs_.size())
            throw std::invalid_argument("Cada batch debe contener unicamente las entradas del grafo");
        for (const auto& tensor : graph_inputs_) {
            const auto it = batch.tensor_buffers.find(tensor);
            if (it == batch.tensor_buffers.end() || !has_buffer(it->second))
                throw std::invalid_argument("Falta el buffer de entrada: " + tensor);
            const auto& id = it->second;
            if (!unique_inputs.insert(id).second)
                throw std::invalid_argument("Los batches deben usar entradas distintas: " + id);
            if (graph_parameters_.count(id) || remaining_consumers_.count(id) || persistent_.count(id))
                throw std::logic_error("Entrada ocupada o con ciclo de vida previo: " + id);
            if (graph_consumers(tensor) == 0)
                throw std::invalid_argument("Entrada sin consumidores: " + tensor);
            input_ids.push_back(id);
        }
    }

    // Sesión multihilo: admisión continua limitada, sin barreras por grupos.
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b-a).count();
    };
    const auto session_start = profile_now();
    const std::size_t capacity = max_inflight == 0
        ? batches.size() : std::min(max_inflight, batches.size());
    const std::string prefix = "__pipeline_" + std::to_string(++pipeline_execution_id_) + "_";
    std::vector<std::string> created_ids;
    for (std::size_t b = 0; b < batches.size(); ++b) {
        batches[b].batch_id = b;
        batches[b].node_states.assign(graph_nodes_.size(), PipelineNodeState::Pending);
        batches[b].completed_nodes = 0;
    }
    

    using Sample = PipelineSample;
    std::vector<std::vector<Sample>> samples(profile ? graph_nodes_.size() : 0);
    // La reserva evita asignaciones de memoria al registrar muestras bajo el mutex.
    for (auto& values : samples) values.reserve(batches.size());
    using Job = std::pair<std::size_t, std::size_t>;
    std::unordered_map<std::string, std::queue<Job>> queues;
    std::vector<int> output_groups;
    output_groups.reserve(plans.size());
    if (!pipeline_workers_) pipeline_workers_ = std::make_unique<PipelineWorkerTeam>();
    for (const auto& plan : plans) {
        queues.try_emplace(plan.kernel_name);
        output_groups.push_back(get_kernel(plan.kernel_name).group_id(plan.output_argument));
        pipeline_workers_->ensure(plan.kernel_name);
    }
    // Dependencias precalculadas. Cada finalización visita solo sus sucesores.
    std::vector<std::vector<std::size_t>> successors(graph_nodes_.size());
    std::vector<std::size_t> initial_dependencies(graph_nodes_.size(), 0);
    for (std::size_t i = 0; i < graph_nodes_.size(); ++i)
        for (const auto& input : graph_nodes_[i].inputs) {
            auto it = producers.find(input);
            if (it != producers.end()) {
                ++initial_dependencies[i];
                successors[it->second].push_back(i);
            }
        }
    std::vector<std::vector<std::size_t>> pending(batches.size(), initial_dependencies);
    std::vector<std::vector<Clock::time_point>> queued_at(
        profile ? batches.size() : 0,
        std::vector<Clock::time_point>(profile ? graph_nodes_.size() : 0));
    std::vector<Clock::time_point> admitted_at(profile ? batches.size() : 0),
        completed_at(profile ? batches.size() : 0);
    std::mutex mutex;
    std::condition_variable changed;
    bool stop = false;
    std::exception_ptr failure;
    std::size_t next_batch = 0, completed_batches = 0;
    struct Active { std::optional<xrt::run> run; bool pending = false; };
    std::vector<Active> active_runs(queues.size());
    const auto enqueue = [&](std::size_t b, std::size_t i) {
        queues.at(plans[i].kernel_name).emplace(b, i);
        batches[b].node_states[i] = PipelineNodeState::Queued;
        if (profile) queued_at[b][i] = profile_now();
    };
    const auto admit = [&] {
        const auto b = next_batch++;
        if (profile) admitted_at[b] = profile_now();
        for (const auto i : graph_order_)
            if (pending[b][i] == 0) enqueue(b, i);
    };
    graph_running_ = true;
    try {
        for (const auto& batch : batches)
            for (const auto& tensor : graph_inputs_)
                configure_lifetime(batch.tensor_buffers.at(tensor), graph_consumers(tensor));
        for (std::size_t b = 0; b < capacity; ++b) admit();
        std::size_t slot = 0;
        for (const auto& entry : queues) {
            const auto kernel_name = entry.first;
            const auto worker_slot = slot++;
            pipeline_workers_->submit(kernel_name, [&, kernel_name, worker_slot] {
                try {
                    auto& active = active_runs[worker_slot];
                    for (;;) {
                        const auto lock_begin = profile_now();
                        std::unique_lock<std::mutex> lock(mutex);
                        const auto lock_acquired = profile_now();
                        auto& queue = queues.at(kernel_name);
                        
                        changed.wait(lock, [&] { return stop || !queue.empty(); });
                        if (stop) return;

                        const auto dequeue_time = profile_now();
                        const auto hold_begin = dequeue_time;

                        const auto job = queue.front();
                        queue.pop();

                        const auto b = job.first;
                        const auto index = job.second;

                        auto& batch = batches[b];
                        const auto& node = graph_nodes_[index];
                        const auto& plan = plans[index];
                        Sample sample;
                        sample.batch = b;
                        if (profile) sample.queue = ms(queued_at[b][index], dequeue_time);
                        sample.mutex = ms(lock_begin, lock_acquired);

                        const auto preparation_begin = profile_now();
                        const std::string output_id = prefix + std::to_string(b) + "_" + std::to_string(index);

                        if (has_buffer(output_id) || unique_inputs.count(output_id) || graph_parameters_.count(output_id))
                            throw std::logic_error("ID ocupado: " + output_id);
                        created_ids.push_back(output_id);
                        // Copias de handles: conservan vivos los BO fuera del mutex.
                        xrt::bo output_bo = create_buffer(output_id, plan.output_bytes, output_groups[index]);
                        configure_lifetime(output_id, graph_consumers(node.output));
                        batch.tensor_buffers.emplace(node.output, output_id);
                        std::vector<xrt::bo> input_bos, parameter_bos;
                        for (const auto& id : node.inputs) input_bos.push_back(buffer(batch.tensor_buffers.at(id)));
                        for (const auto& id : node.parameters) parameter_bos.push_back(buffer(id));
                        auto& input_bo = input_bos.at(0);
                        batch.node_states[index] = PipelineNodeState::Running;
                        const auto prepare_locked_end = profile_now();
                        sample.held = ms(hold_begin, prepare_locked_end);
                        lock.unlock();
                        // Los wrappers no acceden a mapas de BO; get_kernel tiene su propio mutex.
                        const auto launch_start = profile_now();
                        sample.preparation = ms(preparation_begin, prepare_locked_end);
                        active.run.emplace([&]() -> xrt::run {
                            if (node.operation == "ReLU6") {
                                return relu6_fpga_forward_async(
                                    input_bo,
                                    output_bo,
                                    required_int(node, "size")
                                );
                            }
                            if (node.operation == "Tanh") {
                                return tanh_fpga_forward_async(
                                    input_bo,
                                    output_bo,
                                    required_int(node, "size")
                                );
                            }
                            if (node.operation == "Linear") {
                                return linear_fpga_forward_async(
                                    input_bo,
                                    parameter_bos.at(0),
                                    parameter_bos.at(1),
                                    output_bo,
                                    required_int(node, "batch_size"),
                                    required_int(node, "in_features"),
                                    required_int(node, "out_features"),
                                    required_int(node, "use_bias") != 0
                                );
                            }
                            if (node.operation == "Conv2D") {
                                return conv2d_fpga_forward_async(
                                    input_bo,
                                    parameter_bos.at(0),
                                    parameter_bos.at(1),
                                    output_bo,
                                    required_int(node, "batch_size"),
                                    required_int(node, "input_channels"),
                                    required_int(node, "input_height"),
                                    required_int(node, "input_width"),
                                    required_int(node, "output_channels"),
                                    required_int(node, "output_height"),
                                    required_int(node, "output_width"),
                                    required_int(node, "kernel_height"),
                                    required_int(node, "kernel_width"),
                                    required_int(node, "stride_height"),
                                    required_int(node, "stride_width"),
                                    required_int(node, "padding_height"),
                                    required_int(node, "padding_width"),
                                    required_int(node, "use_bias") != 0
                                );
                            }
                            if (node.operation == "AvgPool2D") {
                                return avgpool2d_fpga_forward_async(
                                    input_bo,
                                    output_bo,
                                    required_int(node, "batch_size"),
                                    required_int(node, "input_channels"),
                                    required_int(node, "input_height"),
                                    required_int(node, "input_width"),
                                    required_int(node, "output_height"),
                                    required_int(node, "output_width"),
                                    required_int(node, "kernel_height"),
                                    required_int(node, "kernel_width"),
                                    required_int(node, "stride_height"),
                                    required_int(node, "stride_width"),
                                    required_int(node, "padding_height"),
                                    required_int(node, "padding_width"),
                                    required_int(node, "count_include_pad") != 0,
                                    required_int(node, "use_divisor_override") != 0,
                                    required_int(node, "divisor_override")
                                );
                            }
                            if (node.operation == "Pointwise") {
                                return pointwise_fpga_forward_async(
                                    input_bo,
                                    parameter_bos.at(0),
                                    parameter_bos.at(1),
                                    output_bo,
                                    required_int(node, "batch_size"),
                                    required_int(node, "input_channels"),
                                    required_int(node, "input_height"),
                                    required_int(node, "input_width"),
                                    required_int(node, "output_channels"),
                                    required_int(node, "use_bias") != 0
                                );
                            }
                            if (node.operation == "Depthwise") {
                                return depthwise_fpga_forward_async(
                                    input_bo,
                                    parameter_bos.at(0),
                                    parameter_bos.at(1),
                                    output_bo,
                                    required_int(node, "batch_size"),
                                    required_int(node, "channels"),
                                    required_int(node, "input_height"),
                                    required_int(node, "input_width"),
                                    required_int(node, "output_height"),
                                    required_int(node, "output_width"),
                                    required_int(node, "kernel_height"),
                                    required_int(node, "kernel_width"),
                                    required_int(node, "stride_height"),
                                    required_int(node, "stride_width"),
                                    required_int(node, "padding_height"),
                                    required_int(node, "padding_width"),
                                    required_int(node, "use_bias") != 0
                                );
                            }
                            if (node.operation == "BatchNorm2D") {
                                return batchnorm2d_fpga_forward_async(
                                    input_bo,
                                    parameter_bos.at(0),
                                    parameter_bos.at(1),
                                    parameter_bos.at(2),
                                    parameter_bos.at(3),
                                    output_bo,
                                    required_int(node, "batch_size"),
                                    required_int(node, "channels"),
                                    required_int(node, "input_height"),
                                    required_int(node, "input_width"),
                                    required_float(node, "eps"),
                                    required_int(node, "affine") != 0,
                                    required_int(node, "use_bias") != 0
                                );
                            }
                            if (node.operation == "LayerAdd") {
                                return layeradd_fpga_forward_async(
                                    input_bo,
                                    input_bos.at(1),
                                    output_bo,
                                    required_int(node, "size"),
                                    required_float(node, "alpha")
                                );
                            }
                            throw std::invalid_argument("Operacion no soportada");
                        }());
                        active.pending = true;
                        const auto launch_end = profile_now();
                        const auto wait_begin = profile_now();

                        // Tiempo máximo para probar las consultas con state().
                        const auto deadline = Clock::now() + std::chrono::seconds(5);

                        auto state = active.run->state();

                        while (state < ERT_CMD_STATE_COMPLETED) {
                            if (Clock::now() >= deadline) {
                                std::cerr << "[XRT] Timeout en state(); usando wait()\n";
                                state = active.run->wait();
                                break;
                            }

                            std::this_thread::sleep_for(std::chrono::microseconds(100));
                            state = active.run->state();
                        }

                        const auto wait_end = profile_now();

                        active.pending = false;
                        active.run.reset();

                        const auto mutex_reacquire_start = profile_now();
                        lock.lock();
                        const auto mutex_reacquire_end = profile_now();

                        sample.mutex += ms(mutex_reacquire_start, mutex_reacquire_end);

                        const auto completion_begin = profile_now();                     

                        if (state != ERT_CMD_STATE_COMPLETED)
                            throw std::runtime_error("Fallo el kernel: " + kernel_name);
                        for (const auto& input : node.inputs)
                            consume_buffer(batch.tensor_buffers.at(input));
                        batch.node_states[index] = PipelineNodeState::Completed;
                        ++batch.completed_nodes;
                        if (!stop) {
                            for (const auto successor : successors[index])
                                if (--pending[b][successor] == 0) enqueue(b, successor);
                            if (batch.completed_nodes == graph_nodes_.size()) {
                                if (profile) completed_at[b] = profile_now();
                                ++completed_batches;
                                // Repone UN cupo inmediatamente, aunque otros batches sigan activos.
                                if (next_batch < batches.size()) admit();
                            }
                        }
                        sample.launch = ms(launch_start, launch_end);
                        sample.wait = ms(wait_begin, wait_end);
                        sample.latency = ms(launch_start, wait_end);
                        sample.launch_at_ms = ms(execution_start, launch_start);
                        sample.wait_begin_at_ms = ms(execution_start, wait_begin);
                        sample.wait_end_at_ms = ms(execution_start, wait_end);
                                                
                        const auto completion_end = profile_now();

                        sample.completion = ms(completion_begin, completion_end);

                        if (profile) {
                            // Registrar la muestra mientras el mutex sigue adquirido.
                            samples[index].push_back(sample);

                            // Medir hasta el instante previo a liberar el mutex.
                            const auto mutex_release = profile_now();

                            samples[index].back().held += ms(completion_begin, mutex_release);
                        }

                        lock.unlock();
                        changed.notify_all();

                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!failure) failure = std::current_exception();
                    stop = true;
                    changed.notify_all();
                }
            });
        }
        {
            std::unique_lock<std::mutex> lock(mutex);
            changed.wait(lock, [&] { return failure || completed_batches == batches.size(); });
            stop = true;
        }
        changed.notify_all();

        pipeline_workers_->wait();

        if (failure)
            std::rethrow_exception(failure);

        const auto execution_end = profile_now();

        const double t_total =
            std::chrono::duration<double, std::milli>(
                execution_end - execution_start
            ).count();
        
        if (profile) {
            pipeline_total_ms_ = t_total;
            pipeline_samples_ = std::move(samples);
        }
      
        graph_running_ = false;

    } catch (...) {
        const auto error = std::current_exception();
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        changed.notify_all();
        pipeline_workers_->wait();
        // No libera BO si no se puede confirmar el fin de una ejecución.
        for (auto& active : active_runs)
            if (active.pending && active.run) {
                const auto state = active.run->wait();
                if (state != ERT_CMD_STATE_COMPLETED)
                    throw std::runtime_error("No se pudo confirmar fin del kernel; BO conservados");
                active.pending = false;
            }
        const auto discard = [&](const std::string& id) {
            buffers_.erase(id); memory_groups_.erase(id);
            remaining_consumers_.erase(id); persistent_.erase(id);
        };
        for (const auto& id : input_ids) discard(id);
        for (const auto& id : created_ids) discard(id);
        pool_.clear();
        for (auto& batch : batches) {
            batch.tensor_buffers.clear(); batch.node_states.clear(); batch.completed_nodes = 0;
        }
        graph_running_ = false;
        std::rethrow_exception(error);
    }
}

void FpgaRuntime::export_pipeline_profiles(const std::string& csv_path)
{
    if (pipeline_samples_.empty())
        return;

    // Verificar si el archivo está vacío.
    std::ifstream existing(csv_path, std::ios::binary | std::ios::ate);

    const bool write_header =
        !existing || existing.tellg() == std::streampos(0);

    existing.close();

    // Abrir el CSV sin sobrescribir resultados anteriores.
    std::ofstream csv(csv_path, std::ios::app);

    if (!csv)
        throw std::runtime_error("No se pudo abrir el CSV del pipeline");

    if (write_header) {
        csv << "batch_id,node_id,operation,"
               "pipeline_total_ms,queue_ms,preparation_ms,"
               "launch_ms,wait_ms,mutex_acquire_ms,"     
               "mutex_held_ms,completion_ms,latency_ms,"
               "launch_at_ms,wait_begin_at_ms,wait_end_at_ms\n";
    }

    // Recorrer las operaciones del DAG.
    for (std::size_t i = 0; i < pipeline_samples_.size(); ++i) {

        // Recorrer las muestras de cada operación.
        for (const auto& sample : pipeline_samples_[i]) {

            csv << sample.batch << ","
                << i << ","
                << graph_nodes_.at(i).operation << ","
                << pipeline_total_ms_ << ","
                << sample.queue << ","
                << sample.preparation << ","
                << sample.launch << ","
                << sample.wait << ","
                << sample.mutex << ","
                << sample.held << ","
                << sample.completion << ","
                << sample.latency << ","
                << sample.launch_at_ms << ","
                << sample.wait_begin_at_ms << ","
                << sample.wait_end_at_ms << "\n";
        }
    }

    csv.flush();

    if (!csv)
        throw std::runtime_error("Error al escribir el CSV del pipeline");

    csv.close();

    if (!csv)
        throw std::runtime_error("Error al cerrar el CSV del pipeline");

    // Limpiar las muestras exportadas.
    pipeline_samples_.clear();
}

// ------------------------------------------------------------
// 7. Reutilización de kernels y cierre de recursos
// ------------------------------------------------------------
// Devuelve el kernel guardado o lo abre si es la primera solicitud de ese nombre.
xrt::kernel& FpgaRuntime::get_kernel(const std::string& name)
{
    std::lock_guard<std::mutex> lock(kernels_mutex_);

    auto result = kernels_.try_emplace(
        name,
        device_,
        uuid_,
        name
    );

    return result.first->second;
}

// Vacía los BO y kernels administrados por el runtime cuando el grafo está inactivo.
void FpgaRuntime::shutdown()
{
    if (graph_running_) {
        throw std::logic_error(
            "No se puede liberar XRT durante una ejecución"
        );
    }

    // Detiene y reúne los hilos antes de liberar buffers y kernels.
    pipeline_workers_.reset();

    std::cout << "[XRT] Liberando buffers..." << std::endl;

    buffers_.clear();
    pool_.clear();

    remaining_consumers_.clear();
    persistent_.clear();
    memory_groups_.clear();

    std::cout << "[XRT] Liberando kernels..." << std::endl;

    {
        std::lock_guard<std::mutex> lock(kernels_mutex_);
        kernels_.clear();
    }

    std::cout << "[XRT] Recursos liberados correctamente"
              << std::endl;
}