#include "cuda/preemption/preemption_handler.h"
#include <utility>

#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>

// Platform-specific signal handling: POSIX uses sigaction plus a self-pipe to a
// dispatcher thread; Windows uses signal() plus a semaphore wake-up.
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <csignal>
#else
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace nova::preemption {

    static std::atomic<bool> g_shutdown_requested {false};
    static std::atomic<int> g_received_signal {0};
    static std::mutex g_signal_mutex;
    static std::chrono::steady_clock::time_point g_signal_time {};

    // Write end of the self-pipe; the handler only writes one byte.
    static std::atomic<int> g_signal_pipe_write {-1};

#if defined(_WIN32)
    // Windows wake event; SetEvent is safe in a console control handler.
    static std::atomic<HANDLE> g_wake_event {nullptr};
#endif

    struct SignalHandler::Impl {
        bool installed = false;
        ShutdownCallback callback;

        // Read end of the self-pipe (or Windows wake event) serviced by the dispatcher thread.
        int pipe_read_fd = -1;
#if defined(_WIN32)
        HANDLE wake_event = nullptr;
#endif
        std::thread dispatcher;
        std::atomic<bool> dispatcher_stop {false};
    };

    SignalHandler& SignalHandler::instance() {
        static SignalHandler handler;
        return handler;
    }

    SignalHandler::SignalHandler()
        : impl_(std::make_unique<Impl>()) {}

    // Async-signal-safe handler: publish the signal and wake the dispatcher.
    void SignalHandler::signal_handler(int signal) {
        g_shutdown_requested.store(true, std::memory_order_relaxed);
        g_received_signal.store(signal, std::memory_order_relaxed);

#if defined(_WIN32)
        // Non-blocking; flags already hold the signal, so lost wakeups are harmless.
        const HANDLE event = g_wake_event.load(std::memory_order_relaxed);
        if (event != nullptr) {
            ::SetEvent(event);
        }
#else
        const int fd = g_signal_pipe_write.load(std::memory_order_relaxed);
        if (fd >= 0) {
            const unsigned char byte = static_cast<unsigned char>(signal & 0x7f);
            // Full pipe means dispatcher is behind; flags are already set.
            (void)!::write(fd, &byte, 1);
        }
#endif
    }

    void SignalHandler::install_handlers() {
        if (impl_->installed) {
            return;
        }

#if defined(_WIN32)
        // Windows event stands in for the pipe; signal() for sigaction().
        impl_->wake_event = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (impl_->wake_event == nullptr) {
            std::cerr << "[Preemption] could not create the signal wake event; "
                         "shutdown requests will set the flag but no callback will run"
                      << std::endl;
        } else {
            g_wake_event.store(impl_->wake_event, std::memory_order_release);

            impl_->dispatcher_stop.store(false, std::memory_order_release);
            impl_->dispatcher = std::thread([this] {
                while (!impl_->dispatcher_stop.load(std::memory_order_acquire)) {
                    ::WaitForSingleObject(impl_->wake_event, 50);
                    ::ResetEvent(impl_->wake_event);

                    const int signal = g_received_signal.load(std::memory_order_relaxed);
                    ShutdownCallback callback;
                    {
                        std::lock_guard<std::mutex> lock(g_signal_mutex);
                        g_signal_time = std::chrono::steady_clock::now();
                        callback = impl_->callback;
                    }
                    if (callback) {
                        callback(signal);
                    }
                }
            });

            ::signal(SIGTERM, signal_handler);
            ::signal(SIGINT, signal_handler);
            ::signal(SIGBREAK, signal_handler);
        }

        impl_->installed = true;
    }

    void SignalHandler::uninstall_handlers() {
        if (!impl_->installed) {
            return;
        }

        ::signal(SIGTERM, SIG_DFL);
        ::signal(SIGINT, SIG_DFL);
        ::signal(SIGBREAK, SIG_DFL);

        const HANDLE event = g_wake_event.exchange(nullptr, std::memory_order_acq_rel);
        if (event != nullptr) {
            ::SetEvent(event);  // release the dispatcher from its wait
        }
        impl_->dispatcher_stop.store(true, std::memory_order_release);
        if (impl_->dispatcher.joinable()) {
            impl_->dispatcher.join();
        }
        if (impl_->wake_event != nullptr) {
            ::CloseHandle(impl_->wake_event);
            impl_->wake_event = nullptr;
        }

        impl_->installed = false;
    }
#else
        // Dispatcher reads the self-pipe and runs the callback outside signal context.
        int fds[2] = {-1, -1};
        if (::pipe(fds) != 0) {
            std::cerr << "[Preemption] could not create the signal self-pipe; "
                         "shutdown requests will set the flag but no callback will run"
                      << std::endl;
        } else {
            // Non-blocking write end so a full pipe never stalls a signal handler.
            ::fcntl(fds[1], F_SETFL, ::fcntl(fds[1], F_GETFL, 0) | O_NONBLOCK);
            ::fcntl(fds[0], F_SETFL, ::fcntl(fds[0], F_GETFL, 0) | O_NONBLOCK);
            impl_->pipe_read_fd = fds[0];
            g_signal_pipe_write.store(fds[1], std::memory_order_release);

            // Reset on every install so a re-install wakes the dispatcher.
            impl_->dispatcher_stop.store(false, std::memory_order_release);
            impl_->dispatcher = std::thread([this] {
                unsigned char byte = 0;
                while (!impl_->dispatcher_stop.load(std::memory_order_acquire)) {
                    const ssize_t got = ::read(impl_->pipe_read_fd, &byte, 1);
                    if (got == 1) {
                        const int signal = static_cast<int>(byte);
                        ShutdownCallback callback;
                        {
                            std::lock_guard<std::mutex> lock(g_signal_mutex);
                            g_signal_time = std::chrono::steady_clock::now();
                            callback = impl_->callback;
                        }
                        if (callback) {
                            callback(signal);
                        }
                    } else if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    } else if (got == 0) {
                        break;  // write end closed
                    }
                }
            });
        }

        struct sigaction sa {};
        sa.sa_handler = signal_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;

        sigaction(SIGTERM, &sa, nullptr);
        sigaction(SIGUSR1, &sa, nullptr);

        impl_->installed = true;
    }

    void SignalHandler::uninstall_handlers() {
        if (!impl_->installed) {
            return;
        }

        struct sigaction sa {};
        sa.sa_handler = SIG_DFL;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;

        sigaction(SIGTERM, &sa, nullptr);
        sigaction(SIGUSR1, &sa, nullptr);

        // Close write end after handlers are gone so the dispatcher read returns 0.
        const int write_fd = g_signal_pipe_write.exchange(-1, std::memory_order_acq_rel);
        if (write_fd >= 0) {
            ::close(write_fd);
        }
        impl_->dispatcher_stop.store(true, std::memory_order_release);
        if (impl_->dispatcher.joinable()) {
            impl_->dispatcher.join();
        }
        if (impl_->pipe_read_fd >= 0) {
            ::close(impl_->pipe_read_fd);
            impl_->pipe_read_fd = -1;
        }

        impl_->installed = false;
    }
#endif  // _WIN32

    bool SignalHandler::is_shutdown_requested() const {
        std::lock_guard<std::mutex> lock(g_signal_mutex);
        return g_shutdown_requested.load(std::memory_order_relaxed);
    }

    int SignalHandler::received_signal() const {
        std::lock_guard<std::mutex> lock(g_signal_mutex);
        return g_received_signal.load(std::memory_order_relaxed);
    }

    void SignalHandler::set_shutdown_callback(ShutdownCallback callback) {
        std::lock_guard<std::mutex> lock(g_signal_mutex);
        impl_->callback = std::move(callback);
    }

    SignalHandler::HandlerState SignalHandler::get_state() const {
        std::lock_guard<std::mutex> lock(g_signal_mutex);
        HandlerState state;
        state.handler_installed = impl_->installed;
        state.shutdown_requested = g_shutdown_requested.load(std::memory_order_relaxed);
        state.received_signal_number = g_received_signal.load(std::memory_order_relaxed);
        state.signal_received_at = g_signal_time;
        return state;
    }

    struct ShutdownCoordinator::Impl {
        ShutdownConfig config;
        std::atomic<ShutdownPhase> phase {ShutdownPhase::Idle};
        // Atomic so status pollers racing a reset round do not data-race.
        std::atomic<std::chrono::steady_clock::time_point> shutdown_start {};
        std::atomic<int64_t> timeout_remaining {30};
        std::atomic<bool> shutdown_in_progress {false};
        std::atomic<bool> shutdown_complete {false};

        ShutdownStageCallback stage_callback;
        ShutdownCoordinator::CheckpointCallback checkpoint_callback;
        std::mutex callback_mutex;

        std::condition_variable shutdown_cv;
        std::mutex shutdown_mutex;
        mutable std::mutex lifecycle_mutex;

        /// Worker for begin -> checkpoint -> finalize; joined before destruction.
        std::thread shutdown_thread;

        ~Impl() {
            if (shutdown_thread.joinable()) {
                shutdown_thread.join();
            }
        }
    };

    ShutdownCoordinator& ShutdownCoordinator::instance() {
        static ShutdownCoordinator coordinator;
        return coordinator;
    }

    ShutdownCoordinator::ShutdownCoordinator()
        : impl_(std::make_unique<Impl>()) {}

    void ShutdownCoordinator::initialize(const ShutdownConfig& config) {
        std::lock_guard<std::mutex> lock(impl_->lifecycle_mutex);
        impl_->config = config;
        impl_->timeout_remaining.store(config.shutdown_timeout.count());
    }

    void ShutdownCoordinator::shutdown() {
        std::lock_guard<std::mutex> lock(impl_->lifecycle_mutex);
        // Refuse to reset state while a shutdown round is still in progress.
        if (impl_->shutdown_in_progress.load() && !impl_->shutdown_complete.load()) {
            return;
        }
        // Drop caller callbacks so they cannot outlive captured state.
        {
            std::lock_guard callback_lock(impl_->callback_mutex);
            impl_->checkpoint_callback = nullptr;
            impl_->stage_callback = nullptr;
        }
        impl_->phase.store(ShutdownPhase::Idle);
        impl_->shutdown_in_progress.store(false);
        impl_->shutdown_complete.store(false);
    }

    void ShutdownCoordinator::request_shutdown(int signal) {
        std::lock_guard<std::mutex> lock(impl_->lifecycle_mutex);
        if (impl_->shutdown_in_progress.load()) {
            return;
        }

        // Publish deadline state before in_progress so readers see initialized fields.
        impl_->shutdown_start.store(std::chrono::steady_clock::now());
        impl_->timeout_remaining.store(impl_->config.shutdown_timeout.count());
        impl_->shutdown_in_progress.store(true);

        // Join prior worker before replacing; overwriting a joinable thread terminates.
        if (impl_->shutdown_thread.joinable()) {
            impl_->shutdown_thread.join();
        }
        impl_->shutdown_thread = std::thread([this, signal]() {
            begin_graceful_shutdown();
            checkpoint_coordinated();
            finalize_shutdown();
        });
    }

    void ShutdownCoordinator::begin_graceful_shutdown() {
        impl_->phase.store(ShutdownPhase::Signaling);

        // Copy callback under callback_mutex and invoke outside it.
        ShutdownStageCallback stage_cb;
        {
            std::lock_guard lock(impl_->callback_mutex);
            stage_cb = impl_->stage_callback;
        }
        if (stage_cb) {
            stage_cb(ShutdownPhase::Signaling);
        }

        std::cout << "[Preemption] Beginning graceful shutdown" << std::endl;
    }

    bool ShutdownCoordinator::checkpoint_coordinated() {
        impl_->phase.store(ShutdownPhase::Checkpointing);

        // Copy callback under callback_mutex and invoke outside it.
        ShutdownStageCallback stage_cb;
        {
            std::lock_guard lock(impl_->callback_mutex);
            stage_cb = impl_->stage_callback;
        }
        if (stage_cb) {
            stage_cb(ShutdownPhase::Checkpointing);
        }

        if (!impl_->config.checkpoint_on_shutdown) {
            return true;  // checkpointing not requested — nothing to do
        }

        CheckpointCallback cb;
        {
            std::lock_guard lock(impl_->callback_mutex);
            cb = impl_->checkpoint_callback;
        }

        if (!cb) {
            // Report the misconfiguration rather than pretending to save.
            std::cerr << "[Preemption] checkpoint_on_shutdown is enabled but no "
                         "checkpoint callback is registered — nothing was saved\n";
            return false;
        }

        const bool saved = cb();
        if (!saved) {
            std::cerr << "[Preemption] Checkpoint during shutdown FAILED\n";
        }
        return saved;
    }

    void ShutdownCoordinator::set_checkpoint_callback(CheckpointCallback callback) {
        std::lock_guard lock(impl_->callback_mutex);
        impl_->checkpoint_callback = std::move(callback);
    }

    void ShutdownCoordinator::finalize_shutdown() {
        impl_->phase.store(ShutdownPhase::Finalizing);

        // Copy callback under callback_mutex and invoke outside it.
        ShutdownStageCallback stage_cb;
        {
            std::lock_guard lock(impl_->callback_mutex);
            stage_cb = impl_->stage_callback;
        }
        if (stage_cb) {
            stage_cb(ShutdownPhase::Finalizing);
        }

        std::cout << "[Preemption] Finalizing shutdown" << std::endl;

        impl_->phase.store(ShutdownPhase::Complete);
        impl_->shutdown_complete.store(true);

        impl_->shutdown_cv.notify_all();
    }

    ShutdownPhase ShutdownCoordinator::get_phase() const {
        return impl_->phase.load();
    }

    bool ShutdownCoordinator::is_shutdown_in_progress() const {
        return impl_->shutdown_in_progress.load();
    }

    bool ShutdownCoordinator::is_shutdown_complete() const {
        return impl_->shutdown_complete.load();
    }

    void ShutdownCoordinator::set_stage_callback(ShutdownStageCallback callback) {
        std::lock_guard lock(impl_->callback_mutex);
        impl_->stage_callback = std::move(callback);
    }

    std::chrono::milliseconds ShutdownCoordinator::get_elapsed_time() const {
        if (!impl_->shutdown_in_progress.load()) {
            return std::chrono::milliseconds {0};
        }
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - impl_->shutdown_start.load());
    }

    std::chrono::seconds ShutdownCoordinator::get_remaining_timeout() const {
        // Compute remaining budget from the active deadline, clamped at zero.
        if (!impl_->shutdown_in_progress.load()) {
            std::lock_guard<std::mutex> lock(impl_->lifecycle_mutex);
            return std::chrono::seconds(impl_->config.shutdown_timeout.count());
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - impl_->shutdown_start.load());
        const int64_t remaining = impl_->timeout_remaining.load() - elapsed.count();
        return std::chrono::seconds(remaining > 0 ? remaining : 0);
    }

    bool ShutdownCoordinator::extend_timeout(std::chrono::seconds additional_time) {
        // Apply only positive extensions; false means the budget was unchanged.
        if (additional_time.count() <= 0) {
            return false;
        }
        impl_->timeout_remaining.store(impl_->timeout_remaining.load() + additional_time.count());
        return true;
    }

    struct ResumeValidator::Impl {
        std::string checkpoint_dir;
    };

    ResumeValidator& ResumeValidator::instance() {
        static ResumeValidator validator;
        return validator;
    }

    ResumeValidator::ResumeValidator()
        : impl_(std::make_unique<Impl>()) {}

    ResumeValidator::ValidationResult ResumeValidator::validate_checkpoint(const std::string& checkpoint_path) {
        ValidationResult result;  // every field defaulted; checkpoint_step stays -1 until parsed

        std::ifstream manifest_file(checkpoint_path + "/manifest.txt");
        if (!manifest_file) {
            result.error_message = "Checkpoint manifest not found";
            return result;
        }

        std::string line;
        int step = 0;

        // Manifest: version, step, timestamp, tensor counts.
        std::getline(manifest_file, line);  // version
        if (!std::getline(manifest_file, line)) {
            result.error_message = "Checkpoint manifest has no step line (expected version, then step)";
            return result;
        }

        // strtol with explicit bounds avoids exceptions; trailing spaces tolerated.
        const char* begin = line.c_str();
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(begin, &end, 10);
        const bool no_digits = (end == begin);
        const bool out_of_range = (errno == ERANGE) || parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max();
        const bool trailing_garbage = (end != nullptr) && (*end != '\0' && !std::isspace(static_cast<unsigned char>(*end)));
        if (no_digits || out_of_range || trailing_garbage) {
            result.error_message = "Checkpoint manifest step line is not a valid step number: '" + line + "'";
            return result;
        }
        step = static_cast<int>(parsed);

        // Negative step means a corrupted manifest.
        if (step < 0) {
            result.error_message = "Checkpoint manifest records a negative step: " + std::to_string(step);
            return result;
        }

        manifest_file.close();

        std::ifstream model_file(checkpoint_path + "/model.bin", std::ios::binary | std::ios::ate);
        std::ifstream optimizer_file(checkpoint_path + "/optimizer.bin", std::ios::binary | std::ios::ate);

        // Zero-length file counts as absent (truncated or failed write).
        result.has_model_state = model_file.good() && model_file.tellg() > 0;
        result.has_optimizer_state = optimizer_file.good() && optimizer_file.tellg() > 0;
        result.has_rng_state = false;
        result.checkpoint_step = step;

        if (!result.has_model_state) {
            result.error_message = model_file.good() ? "Checkpoint model.bin is empty" : "Checkpoint model state not found";
        } else if (!result.has_optimizer_state) {
            result.error_message = optimizer_file.good() ? "Checkpoint optimizer.bin is empty" : "Checkpoint optimizer state not found";
        }
        result.is_valid = result.has_model_state && result.has_optimizer_state;

        return result;
    }

    bool ResumeValidator::recover_state(const std::string& checkpoint_path) {
        auto result = validate_checkpoint(checkpoint_path);
        return result.is_valid;
    }

    ResumeValidator::RecoveryResult ResumeValidator::attempt_recovery(const std::string& checkpoint_path) {
        RecoveryResult result;
        result.success = false;

        auto validation = validate_checkpoint(checkpoint_path);

        if (!validation.is_valid) {
            result.error_message = validation.error_message;
            return result;
        }

        result.recovered_step = validation.checkpoint_step;
        result.success = true;

        return result;
    }

    std::string ResumeValidator::get_latest_checkpoint_path() const {
        return impl_->checkpoint_dir;
    }

    void ResumeValidator::set_checkpoint_dir(const std::string& dir) {
        impl_->checkpoint_dir = dir;
    }

    struct PreemptionManager::Impl {
        SignalHandler* signal_handler = nullptr;
        ShutdownCoordinator* shutdown_coordinator = nullptr;
        ResumeValidator* resume_validator = nullptr;

        ShutdownConfig config;
        PreemptionCallback preemption_callback;
        CheckpointCallback checkpoint_callback;
        mutable std::mutex callback_mutex;
        std::atomic<bool> initialized {false};

        std::thread shutdown_waiter;
    };

    PreemptionManager& PreemptionManager::instance() {
        static PreemptionManager manager;
        return manager;
    }

    PreemptionManager::PreemptionManager()
        : impl_(std::make_unique<Impl>()) {}

    void PreemptionManager::initialize(const ShutdownConfig& config) {
        impl_->config = config;
        impl_->signal_handler = &SignalHandler::instance();
        impl_->shutdown_coordinator = &ShutdownCoordinator::instance();
        impl_->resume_validator = &ResumeValidator::instance();

        impl_->shutdown_coordinator->initialize(config);

        // Forward a callback registered before initialize(); coordinator owns the shared slot.
        CheckpointCallback initial_checkpoint_callback;
        {
            std::lock_guard lock(impl_->callback_mutex);
            initial_checkpoint_callback = impl_->checkpoint_callback;
        }
        if (initial_checkpoint_callback) {
            impl_->shutdown_coordinator->set_checkpoint_callback(std::move(initial_checkpoint_callback));
        }

        impl_->signal_handler->set_shutdown_callback([this](int signal) { this->on_preemption_signal(signal); });

        impl_->signal_handler->install_handlers();
        impl_->initialized.store(true);
    }

    void PreemptionManager::shutdown() {
        if (!impl_->initialized.load()) {
            return;
        }

        impl_->signal_handler->uninstall_handlers();
        impl_->shutdown_coordinator->shutdown();
        impl_->signal_handler->set_shutdown_callback(nullptr);
        {
            std::lock_guard lock(impl_->callback_mutex);
            impl_->preemption_callback = nullptr;
            impl_->checkpoint_callback = nullptr;
        }
        impl_->initialized.store(false);
    }

    void PreemptionManager::on_preemption_signal(int signal) {
        std::cout << "[Preemption] Received signal " << signal << std::endl;

        PreemptionCallback callback;
        {
            std::lock_guard lock(impl_->callback_mutex);
            callback = impl_->preemption_callback;
        }
        if (callback) {
            callback(signal);
        }

        impl_->shutdown_coordinator->request_shutdown(signal);
    }

    bool PreemptionManager::is_shutdown_requested() const {
        return impl_->signal_handler->is_shutdown_requested();
    }

    void PreemptionManager::wait_for_shutdown() {
        while (!impl_->shutdown_coordinator->is_shutdown_complete()) {
            if (impl_->shutdown_coordinator->get_phase() == ShutdownPhase::Idle && impl_->signal_handler->is_shutdown_requested()) {
                impl_->shutdown_coordinator->request_shutdown(impl_->signal_handler->received_signal());
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    bool PreemptionManager::request_timeout_extension(std::chrono::seconds additional_time) {
        return impl_->shutdown_coordinator->extend_timeout(additional_time);
    }

    void PreemptionManager::set_preemption_callback(PreemptionCallback callback) {
        std::lock_guard lock(impl_->callback_mutex);
        impl_->preemption_callback = std::move(callback);
    }

    void PreemptionManager::set_checkpoint_callback(CheckpointCallback callback) {
        CheckpointCallback forwarded;
        {
            std::lock_guard lock(impl_->callback_mutex);
            impl_->checkpoint_callback = std::move(callback);
            forwarded = impl_->checkpoint_callback;
        }
        // Forward by value; forwarding nullptr reports the misconfiguration.
        if (impl_->shutdown_coordinator) {
            impl_->shutdown_coordinator->set_checkpoint_callback(std::move(forwarded));
        }
    }

    PreemptionManager::Status PreemptionManager::get_status() const {
        Status status;

        // Handle uninitialized state without dereferencing null members.
        if (!impl_->initialized.load()) {
            status.preemption_handlers_installed = false;
            status.shutdown_in_progress = false;
            status.shutdown_complete = false;
            status.received_signal = 0;
            status.shutdown_elapsed = std::chrono::milliseconds {0};
            status.remaining_timeout = impl_->config.shutdown_timeout;
            return status;
        }

        auto handler_state = impl_->signal_handler->get_state();

        status.preemption_handlers_installed = handler_state.handler_installed;
        status.shutdown_in_progress = impl_->shutdown_coordinator->is_shutdown_in_progress();
        status.shutdown_complete = impl_->shutdown_coordinator->is_shutdown_complete();
        status.received_signal = handler_state.received_signal_number;
        status.shutdown_elapsed = impl_->shutdown_coordinator->get_elapsed_time();
        status.remaining_timeout = impl_->shutdown_coordinator->get_remaining_timeout();

        return status;
    }

}  // namespace nova::preemption
