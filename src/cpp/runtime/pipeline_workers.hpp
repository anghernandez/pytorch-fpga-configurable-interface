#pragma once

#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

class PipelineWorkerTeam {
private:
    struct Worker {
        std::condition_variable changed;
        std::function<void()> task;
        std::thread thread;
        bool busy = false;
    };

    std::mutex mutex_;
    std::condition_variable idle_;

    std::unordered_map<
        std::string,
        std::unique_ptr<Worker>
    > workers_;

    bool stopping_ = false;
    std::exception_ptr failure_;

public:
    PipelineWorkerTeam() = default;

    PipelineWorkerTeam(const PipelineWorkerTeam&) = delete;
    PipelineWorkerTeam& operator=(const PipelineWorkerTeam&) = delete;

    ~PipelineWorkerTeam()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);

            stopping_ = true;

            for (auto& item : workers_) {
                item.second->changed.notify_all();
            }
        }

        for (auto& item : workers_) {
            if (item.second->thread.joinable()) {
                item.second->thread.join();
            }
        }
    }

    // Crea el trabajador únicamente si este kernel no tiene uno.
    void ensure(const std::string& name)
    {
        std::lock_guard<std::mutex> lock(mutex_);

        if (workers_.count(name)) {
            return;
        }

        auto item = std::make_unique<Worker>();
        auto* worker = item.get();

        workers_.emplace(name, std::move(item));

        try {
            worker->thread = std::thread([this, worker]() {
                std::unique_lock<std::mutex> lock(mutex_);

                while (true) {
                    // Al dormir, libera el mutex.
                    worker->changed.wait(lock, [&]() {
                        return stopping_ || bool(worker->task);
                    });

                    if (!worker->task && stopping_) {
                        return;
                    }

                    auto task = std::move(worker->task);

                    // La atención de la cola ocurre fuera de este mutex.
                    lock.unlock();

                    std::exception_ptr error;

                    try {
                        task();
                    } catch (...) {
                        error = std::current_exception();
                    }

                    // Retira las referencias a la sesión terminada.
                    task = nullptr;

                    lock.lock();

                    if (error && !failure_) {
                        failure_ = error;
                    }

                    worker->busy = false;
                    idle_.notify_all();
                }
            });
        } catch (...) {
            workers_.erase(name);
            throw;
        }
    }

    // Entrega al trabajador la función que atenderá su cola
    // durante una ejecución del pipeline.
    void submit(
        const std::string& name,
        std::function<void()> task
    )
    {
        std::lock_guard<std::mutex> lock(mutex_);

        auto& worker = *workers_.at(name);

        if (worker.busy || stopping_) {
            throw std::logic_error("Trabajador ocupado");
        }

        worker.task = std::move(task);
        worker.busy = true;
        worker.changed.notify_one();
    }

    // Espera que termine la sesión, conservando los hilos vivos.
    void wait()
    {
        std::unique_lock<std::mutex> lock(mutex_);

        idle_.wait(lock, [&]() {
            for (const auto& item : workers_) {
                if (item.second->busy) {
                    return false;
                }
            }

            return true;
        });

        auto error = failure_;
        failure_ = nullptr;

        if (error) {
            std::rethrow_exception(error);
        }
    }
};