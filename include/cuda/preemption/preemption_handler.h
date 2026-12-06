#pragma once

#include <csignal>
#include <functional>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace nova::preemption {

    enum class ShutdownPhase { Idle, Signaling, Checkpointing, Finalizing, Complete };

    struct ShutdownConfig {
        std::chrono::seconds shutdown_timeout {30};
        bool checkpoint_on_shutdown {true};
        bool validate_checkpoint_before_save {true};
        int max_checkpoint_retries {3};
        bool coordinated_checkpoint {true};
    };

    /**
     * Installs handlers for SIGTERM and SIGUSR1.
     *
     * The handler itself is async-signal-safe: it stores two lock-free atomics and writes one
     * byte to a self-pipe. Everything else — taking a lock, reading the clock, invoking the
     * registered callback — runs on a dispatcher thread that reads the other end of the pipe.
     *
     * This replaced an implementation that did all of that work inside signal context, which
     * POSIX does not permit: it took a std::mutex twice, called a function-local-static
     * accessor, read a steady_clock and invoked a std::function. The mutex was the worst of
     * those, because a signal arriving while the same thread held it deadlocked the process
     * permanently.
     *
     * The callback therefore runs on the dispatcher thread, not on the thread the signal
     * interrupted. Code that the callback touches must be safe to call from that thread, and
     * the callback should not assume the interrupted thread's state.
     */
    class SignalHandler {
    public:
        static SignalHandler& instance();

        void install_handlers();
        void uninstall_handlers();

        bool is_shutdown_requested() const;
        int received_signal() const;

        using ShutdownCallback = std::function<void(int signal)>;
        void set_shutdown_callback(ShutdownCallback callback);

        struct HandlerState {
            bool handler_installed;
            bool shutdown_requested;
            int received_signal_number;
            std::chrono::steady_clock::time_point signal_received_at;
        };

        HandlerState get_state() const;

    private:
        SignalHandler();
        ~SignalHandler() = default;

        static void signal_handler(int signal);

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class ShutdownCoordinator {
    public:
        static ShutdownCoordinator& instance();

        void initialize(const ShutdownConfig& config);
        void shutdown();

        void request_shutdown(int signal);

        ShutdownPhase get_phase() const;
        bool is_shutdown_in_progress() const;
        bool is_shutdown_complete() const;

        void begin_graceful_shutdown();
        // Runs the user-registered checkpoint callback when checkpoint_on_shutdown
        // is set. Returns true only when the callback ran and reported success;
        // false when checkpointing was requested but no callback is registered or
        // the callback itself failed (never a silent "saving…" lie).
        bool checkpoint_coordinated();
        void finalize_shutdown();

        using ShutdownStageCallback = std::function<void(ShutdownPhase)>;
        void set_stage_callback(ShutdownStageCallback callback);

        // The user-supplied durable save invoked by checkpoint_coordinated().
        // Registered via PreemptionManager::set_checkpoint_callback.
        using CheckpointCallback = std::function<bool()>;
        void set_checkpoint_callback(CheckpointCallback callback);

        std::chrono::milliseconds get_elapsed_time() const;
        std::chrono::seconds get_remaining_timeout() const;

        // Give the shutdown budget more time. Returns true when the budget grew, false when
        // additional_time was zero or negative and nothing changed.
        //
        // A non-positive argument is refused rather than applied, because subtracting from a
        // shutdown budget is never what a caller means: extend_timeout(needed - remaining)
        // goes negative exactly when there is already enough time, and folding that into the
        // budget shortened it. Use get_remaining_timeout() to observe the budget, which counts
        // down from it as the shutdown proceeds.
        bool extend_timeout(std::chrono::seconds additional_time);

    private:
        ShutdownCoordinator();

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class ResumeValidator {
    public:
        static ResumeValidator& instance();

        /**
         * @brief Result of validating a checkpoint directory
         *
         * Every field is initialised, so a result read on a failure path is a defined value
         * rather than whatever was on the stack. checkpoint_step is -1 when the manifest
         * could not be parsed: a caller must not resume from a step this struct could not
         * establish.
         */
        struct ValidationResult {
            bool is_valid = false;
            bool has_model_state = false;
            bool has_optimizer_state = false;
            bool has_rng_state = false;
            int checkpoint_step = -1;
            std::string error_message;
            std::vector<std::string> warnings;
        };

        /**
         * @brief Check that a checkpoint directory holds resumable state
         *
         * Never throws on a malformed checkpoint: a missing manifest, a truncated manifest, a
         * non-numeric or out-of-range step, a negative step, and an empty model/optimizer file
         * each produce is_valid == false with a message saying which. Values that cannot be
         * parsed do not surface as std::stoi's exceptions.
         *
         * A zero-length model.bin or optimizer.bin counts as absent: presence alone cannot
         * distinguish a written file from one a failed or truncated write left behind.
         */
        ValidationResult validate_checkpoint(const std::string& checkpoint_path);

        bool recover_state(const std::string& checkpoint_path);

        struct RecoveryResult {
            bool success;
            int recovered_step;
            std::string error_message;
        };

        RecoveryResult attempt_recovery(const std::string& checkpoint_path);

        std::string get_latest_checkpoint_path() const;

        void set_checkpoint_dir(const std::string& dir);

    private:
        ResumeValidator();

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class PreemptionManager {
    public:
        static PreemptionManager& instance();

        void initialize(const ShutdownConfig& config);
        void shutdown();

        void on_preemption_signal(int signal);

        bool is_shutdown_requested() const;
        void wait_for_shutdown();

        bool request_timeout_extension(std::chrono::seconds additional_time);

        using PreemptionCallback = std::function<void(int signal)>;
        void set_preemption_callback(PreemptionCallback callback);

        // The durable save to run when ShutdownConfig::checkpoint_on_shutdown is
        // set. Without one, checkpoint_coordinated() reports the misconfiguration
        // instead of pretending to save. Return true only if the state was durably
        // persisted.
        using CheckpointCallback = ShutdownCoordinator::CheckpointCallback;
        void set_checkpoint_callback(CheckpointCallback callback);

        struct Status {
            bool preemption_handlers_installed;
            bool shutdown_in_progress;
            bool shutdown_complete;
            int received_signal;
            std::chrono::milliseconds shutdown_elapsed;
            std::chrono::seconds remaining_timeout;
        };

        Status get_status() const;

    private:
        PreemptionManager();

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace nova::preemption
