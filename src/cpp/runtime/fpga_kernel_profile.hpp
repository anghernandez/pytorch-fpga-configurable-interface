#ifndef FPGA_KERNEL_PROFILE_HPP
#define FPGA_KERNEL_PROFILE_HPP

#include <chrono>
#include <cstddef>
#include <utility>

// Perfil de las llamadas XRT observadas desde el host.
// No mide directamente los ciclos de ejecución del hardware.
namespace fpga_kernel_profile {

using Clock = std::chrono::steady_clock;

struct Sample {
    double launch_ms = 0.0;
    double wait_ms = 0.0;
    std::size_t launch_count = 0;
    std::size_t wait_count = 0;
};

// Cada hilo tiene su propio destino; no comparte contadores con otros hilos.
inline thread_local Sample* active_sample = nullptr;

class Capture {
public:
    explicit Capture(Sample* sample) noexcept
        : previous_(active_sample)
    {
        active_sample = sample;
    }

    ~Capture() noexcept { active_sample = previous_; }

    Capture(const Capture&) = delete;
    Capture& operator=(const Capture&) = delete;

private:
    Sample* previous_;
};

// La función recibida debe contener solamente la llamada kernel(...).
template <typename Submit>
auto launch(Submit&& submit)
{
    auto* const sample = active_sample;
    if (!sample)
        return std::forward<Submit>(submit)();

    const auto start = Clock::now();
    auto run = std::forward<Submit>(submit)();
    const auto end = Clock::now();
    sample->launch_ms +=
        std::chrono::duration<double, std::milli>(end - start).count();
    ++sample->launch_count;
    return run;
}

// Conserva la llamada wait() original y su resultado.
template <typename Run>
auto wait(Run& run)
{
    auto* const sample = active_sample;
    if (!sample)
        return run.wait();

    const auto start = Clock::now();
    const auto state = run.wait();
    const auto end = Clock::now();
    sample->wait_ms +=
        std::chrono::duration<double, std::milli>(end - start).count();
    ++sample->wait_count;
    return state;
}

} // namespace fpga_kernel_profile

#endif // FPGA_KERNEL_PROFILE_HPP