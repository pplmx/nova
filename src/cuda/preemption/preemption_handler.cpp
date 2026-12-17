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

// Signal handling is the one part of this file that is genuinely platform
// specific.
//
// POSIX gets the implementation the header documents: sigaction() installs the
// handler and a self-pipe carries one byte out of signal context to a
// dispatcher thread. Windows has no sigaction, no pipe() and no SIGUSR1: it
// has signal() and SIGTERM/SIGINT/SIGBREAK only, and no async-signal-safety
// contract, so there is nothing to move out of the handler. The Windows branch
// therefore installs a plain signal() handler that publishes the two atomics
// and wakes the dispatcher through a semaphore; every operation the dispatcher
// performs is identical on both platforms.
//
// SIGUSR1 does not exist on Windows. The nearest equivalents are SIGBREAK
// (CTRL_BREAK_EVENT) and SIGINT (CTRL_C_EVENT); both are installed so that
// kSignalUserDefined-style "user asked us to stop" arrives the same way.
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

    // Write end of the self-pipe. The handler's ONLY job is write(2) of one byte; everything
    // else happens on a thread reading the other end.
    static std::atomic<int> g_signal_pipe_write {-1};

#if defined(_WIN32)
    // Windows equivalent of the pipe's write end: the handler sets this and
    // returns, the dispatcher waits on it. SetEvent is on Microsoft's list of
    // functions safe to call from a console control handler.
    static std::atomic<HANDLE> g_wake_event {nullptr};
#endif

    struct SignalHandler::Impl {
        bool installed = false;
        ShutdownCallback callback;

        // Reader half of the self-pipe and the thread that services it. On
        // Windows there is no pipe; the dispatcher waits on a manual-reset event
        // that the handler sets, which serves the same purpose: the signal
        // handler does one non-blocking operation and returns.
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

    // Runs in signal context. POSIX permits only a short list of functions here, and write(2)
    // is on it. The previous implementation took a std::mutex twice, called
    // SignalHandler::instance() (function-local static initialisation), read a steady_clock and
    // invoked a std::function - none of which are async-signal-safe, and the mutex could
    // deadlock the process permanently if the signal interrupted a thread already holding it.
    // Now the handler publishes the signal number through the pipe and returns.
    //
    // The atomics below are also stored here rather than by the dispatcher thread: they are
    // lock-free on every supported target, and storing them keeps is_shutdown_requested()
    // correct for a caller that polls immediately after raise().
    void SignalHandler::signal_handler(int signal) {
        g_shutdown_requested.store(true, std::memory_order_relaxed);
        g_received_signal.store(signal, std::memory_order_relaxed);

#if defined(_WIN32)
        // SetEvent is the Windows stand-in for write(2) here: non-blocking, and
        // the flags above already hold the signal number, so a lost wakeup costs
        // nothing.
        const HANDLE event = g_wake_event.load(std::memory_order_relaxed);
        if (event != nullptr) {
            ::SetEvent(event);
        }
#else
        const int fd = g_signal_pipe_write.load(std::memory_order_relaxed);
        if (fd >= 0) {
            const unsigned char byte = static_cast<unsigned char>(signal & 0x7f);
            // A full pipe means the dispatcher is behind; the flags above are already set, so
            // dropping the byte loses no information. Ignore EAGAIN and EINTR deliberately.
            (void)!::write(fd, &byte, 1);
        }
#endif
    }

    void SignalHandler::install_handlers() {
        if (impl_->installed) {
            return;
        }

#if defined(_WIN32)
        // Windows: a manual-reset event stands in for the pipe, and signal()
        // stands in for sigaction(). The dispatcher below is shared.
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
        // Self-pipe: the handler writes one byte, this thread reads it and does the real work
        // outside signal context.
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

            // Reset on every install: uninstall_handlers leaves this true, so a re-install
            // without clearing it produced a dispatcher that exited on its first iteration and
            // silently never ran the callback again. Caught by installing twice in a row.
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

        // Tear down the self-pipe after the handlers are gone: no new byte can arrive, so
        // closing the write end lets the dispatcher's pending read return 0 and its loop end.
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
        // Atomic so a status poller racing a REUSE round (reset via shutdown() then
        // a new request_shutdown) never formally data-races on a plain time_point —
        // the reader may pair with the previous round's store, but that is a benign
        // one-poll-stale value, not UB (review MEDIUM).
        std::atomic<std::chrono::steady_clock::time_point> shutdown_start {};
        std::atomic<int64_t> timeout_remaining {30};
        std::atomic<bool> shutdown_in_progress {false};
        std::atomic<bool> shutdown_complete {false};

        ShutdownStageCallback stage_callback;
        ShutdownCoordinator::CheckpointCallback checkpoint_callback;
        std::mutex callback_mutex;

        std::condition_variable shutdown_cv;
        std::mutex shutdown_mutex;

        /// The begin -> checkpoint -> finalize worker started by request_shutdown().
        ///
        /// This used to be a detached thread, so nothing ever waited for it. That made
        /// ~Impl() destroy shutdown_cv while the worker could still be inside
        /// finalize_shutdown() calling notify_all() on it -- ThreadSanitizer reports exactly that
        /// pair:
        ///
        ///   Write  pthread_cond_destroy   ~Impl()
        ///   Prior  pthread_cond_broadcast finalize_shutdown()
        ///
        /// Holding the thread here means the destructor can wait for it. request_shutdown()
        /// joins a previous round before starting another, because assigning over a joinable
        /// std::thread calls std::terminate.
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
        impl_->config = config;
        impl_->timeout_remaining.store(config.shutdown_timeout.count());
    }

    void ShutdownCoordinator::shutdown() {
        // Guard: the old reset ran unconditionally while a detached shutdown
        // thread (begin → checkpoint → finalize) was still touching
        // phase/shutdown_complete — a data race, and PreemptionManager::
        // shutdown() could reset state under the thread that "Completes" it. Refuse
        // the reset while a shutdown is MID-FLIGHT (in progress, not yet complete);
        // a completed shutdown still resets so the singleton is reusable.
        if (impl_->shutdown_in_progress.load() && !impl_->shutdown_complete.load()) {
            return;
        }
        // Drop the callbacks with the rest of the state. They are supplied by the caller and
        // usually capture something that stops existing when the caller's scope ends, so keeping
        // them across a shutdown leaves the next round invoking a dangling std::function. ASan
        // reports the consequence as stack-use-after-return: a test that registers a callback
        // capturing a local, shuts down, and returns, while the next case's shutdown still calls
        // it.
        {
            std::lock_guard lock(impl_->callback_mutex);
            impl_->checkpoint_callback = nullptr;
            impl_->stage_callback = nullptr;
        }
        impl_->phase.store(ShutdownPhase::Idle);
        impl_->shutdown_in_progress.store(false);
        impl_->shutdown_complete.store(false);
    }

    void ShutdownCoordinator::request_shutdown(int signal) {
        if (impl_->shutdown_in_progress.load()) {
            return;
        }

        // Publish the deadline state BEFORE in_progress, so any reader that sees
        // in_progress == true also sees a fully initialized start time / timeout.
        impl_->shutdown_start.store(std::chrono::steady_clock::now());
        impl_->timeout_remaining.store(impl_->config.shutdown_timeout.count());
        impl_->shutdown_in_progress.store(true);

        // Wait for a previous round to finish before replacing the handle. The guard above
        // returns while a shutdown is in progress, and shutdown() only resets a completed one,
        // so the previous worker has normally already finished and this join returns at once;
        // it is here because overwriting a joinable std::thread would terminate the process.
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

        // Copied under callback_mutex and invoked outside it. The setter takes that mutex to assign
        // this std::function, and the read here took nothing: assigning a std::function while another
        // thread reads it tears the internal pointers. Measured under TSan, driving the phases while
        // another thread re-registered the callback: SEGV writing through a null pointer inside the
        // std::function, not merely a reported race. checkpoint_callback, a few lines below, already
        // took its copy this way.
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

        // Copied under callback_mutex and invoked outside it. The setter takes that mutex to assign
        // this std::function, and the read here took nothing: assigning a std::function while another
        // thread reads it tears the internal pointers. Measured under TSan, driving the phases while
        // another thread re-registered the callback: SEGV writing through a null pointer inside the
        // std::function, not merely a reported race. checkpoint_callback, a few lines below, already
        // took its copy this way.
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
            // The old code printed "Saving checkpoint before shutdown" and saved
            // nothing. Never pretend — report the misconfiguration so an operator
            // wires PreemptionManager::set_checkpoint_callback (or disables
            // checkpoint_on_shutdown).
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

        // Copied under callback_mutex and invoked outside it. The setter takes that mutex to assign
        // this std::function, and the read here took nothing: assigning a std::function while another
        // thread reads it tears the internal pointers. Measured under TSan, driving the phases while
        // another thread re-registered the callback: SEGV writing through a null pointer inside the
        // std::function, not merely a reported race. checkpoint_callback, a few lines below, already
        // took its copy this way.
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
        // Previously returned the static stored value and never counted down — a
        // "timeout" that never elapsed. Compute from the
        // deadline (start + configured budget, extended by extend_timeout) against
        // the real clock, clamped at zero. Idle reports the full configured budget.
        if (!impl_->shutdown_in_progress.load()) {
            return std::chrono::seconds(impl_->config.shutdown_timeout.count());
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - impl_->shutdown_start.load());
        const int64_t remaining = impl_->timeout_remaining.load() - elapsed.count();
        return std::chrono::seconds(remaining > 0 ? remaining : 0);
    }

    bool ShutdownCoordinator::extend_timeout(std::chrono::seconds additional_time) {
        // Only a positive extension is applied, and the return value says which happened.
        //
        // This used to add whatever it was given and return true unconditionally, which made
        // the bool carry no information and let a negative argument SHRINK the budget. That is
        // the wrong way round for the call this exists to serve: a stage that wants "make sure
        // there is at least N seconds left" naturally writes
        //
        //     coordinator.extend_timeout(needed - coordinator.get_remaining_timeout());
        //
        // and that expression goes negative whenever there is already more than `needed`. The
        // old code then cut the shutdown budget by that amount, so a caller trying to guarantee
        // time could shorten it and get the process killed mid-checkpoint. Refusing instead of
        // applying leaves the budget alone, and returning false tells the caller nothing changed
        // -- the same "never a silent lie" rule checkpoint_coordinated() states below its own
        // return type.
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

        // Manifest layout, as CheckpointManager::save() writes it: line 1 is the format
        // version, line 2 is the training step, then timestamp and tensor counts. Remaining
        // fields are informational and are not part of validation.
        //
        // Parsing is total: every malformed manifest produces a result with is_valid == false
        // and a message, never an exception. This used to call std::stoi on line 2 without
        // checking that the line EXISTS, so a truncated or empty manifest reached stoi with an
        // empty string and threw std::invalid_argument out of a function whose return type is
        // ValidationResult, and a step too large for an int threw std::out_of_range:
        //
        //     empty manifest   -> std::invalid_argument: stoi
        //     one line only    -> std::invalid_argument: stoi
        //     non-numeric step -> std::invalid_argument: stoi
        //     huge step        -> std::out_of_range: stoi
        //
        // recover_state() and attempt_recovery() both call this, so all three public entry
        // points of the validator threw on a corrupt checkpoint instead of reporting one.
        std::getline(manifest_file, line);  // version
        if (!std::getline(manifest_file, line)) {
            result.error_message = "Checkpoint manifest has no step line (expected version, then step)";
            return result;
        }

        // strtol with explicit bounds rather than stoi: no exception to catch, and an
        // out-of-range value is reported as the malformed manifest it is. Trailing spaces are
        // tolerated; trailing garbage is not.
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

        // A negative step is not a position in training. It cannot come from
        // CheckpointManager, which writes its own step, so it means the frame or the file was
        // corrupted -- report it rather than handing a negative resume point to a caller.
        if (step < 0) {
            result.error_message = "Checkpoint manifest records a negative step: " + std::to_string(step);
            return result;
        }

        manifest_file.close();

        std::ifstream model_file(checkpoint_path + "/model.bin", std::ios::binary | std::ios::ate);
        std::ifstream optimizer_file(checkpoint_path + "/optimizer.bin", std::ios::binary | std::ios::ate);

        // Presence is not enough: a zero-length file is what a truncated or failed write
        // leaves behind, and `good()` is true for it. Measured before this check -- two
        // 0-byte state files were reported as a valid checkpoint with both flags set, which
        // is precisely the case a resume path must refuse.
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

        // Re-forward any checkpoint callback registered before initialize() so the
        // coordinator's checkpoint_on_shutdown path sees it. Forwarded BY VALUE: the
        // coordinator's callback_mutex-protected slot is then the single shared
        // state, and the detached shutdown worker never reads manager state
        // unsynchronized (review MEDIUM).
        if (impl_->checkpoint_callback) {
            impl_->shutdown_coordinator->set_checkpoint_callback(impl_->checkpoint_callback);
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
        impl_->initialized.store(false);
    }

    void PreemptionManager::on_preemption_signal(int signal) {
        std::cout << "[Preemption] Received signal " << signal << std::endl;

        if (impl_->preemption_callback) {
            impl_->preemption_callback(signal);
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
        impl_->preemption_callback = std::move(callback);
    }

    void PreemptionManager::set_checkpoint_callback(CheckpointCallback callback) {
        impl_->checkpoint_callback = std::move(callback);
        // Forward by value (see initialize): the coordinator's mutex-protected slot
        // becomes the single shared state, so a re-registration mid-shutdown can't
        // race the detached worker's read (review MEDIUM). Forwarding nullptr lets
        // checkpoint_coordinated() report the misconfiguration instead of
        // pretending to save.
        if (impl_->shutdown_coordinator) {
            impl_->shutdown_coordinator->set_checkpoint_callback(impl_->checkpoint_callback);
        }
    }

    PreemptionManager::Status PreemptionManager::get_status() const {
        Status status;

        // Every member below is only assigned by initialize(); before it, the three pointers
        // are null and this dereferenced signal_handler immediately. Measured: calling
        // get_status() on a freshly constructed manager (the ordinary "what is my state?"
        // probe, which is exactly when a caller has not initialized anything) crashed with
        // SIGSEGV. Reporting the uninitialized state is the useful answer.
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
