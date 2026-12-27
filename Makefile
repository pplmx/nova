.PHONY: help init build build-ninja configure configure-ninja clean clean-build clean-ninja \
	run run-ninja test test-ninja test-one test-patterns benchmark image \
	lint fmt fmt-check sanitize tsan prek

DEFAULT_GOAL := help
APP_NAME := nova
NINJA_BUILD := build-ninja

# Feature defaults match CMakeLists.txt; override on the make command line, e.g.
# make configure-ninja NOVA_ENABLE_NCCL=OFF.
NOVA_ENABLE_NCCL ?= ON
NOVA_ENABLE_MPI ?= OFF

# Source directories covered by clang-format and clang-tidy, shared by fmt and
# fmt-check. data/ is omitted because it holds test-pattern support headers verbatim.
SOURCE_DIRS := src include tests benchmark examples
SOURCE_GLOBS := -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name '*.cu' -o -name '*.cuh'

# init
init:
	@prek install --hook-type commit-msg --hook-type pre-commit --hook-type pre-push

# configure (Make generator)
configure:
	@cmake -S . -B build \
		-DNOVA_ENABLE_NCCL=$(NOVA_ENABLE_NCCL) \
		-DNOVA_ENABLE_MPI=$(NOVA_ENABLE_MPI)

# configure (Ninja generator - faster)
configure-ninja:
	@cmake -G Ninja -S . -B $(NINJA_BUILD) \
		-DNOVA_ENABLE_NCCL=$(NOVA_ENABLE_NCCL) \
		-DNOVA_ENABLE_MPI=$(NOVA_ENABLE_MPI)

# build (Make generator - uses all CPU cores)
build: configure
	@cmake --build build --parallel

# build (Ninja generator - recommended for speed)
build-ninja: configure-ninja
	@cmake --build $(NINJA_BUILD) --parallel

# clean all builds
clean:
	@rm -rf build $(NINJA_BUILD)

# clean specific build
clean-build:
	@rm -rf build

clean-ninja:
	@rm -rf $(NINJA_BUILD)

# run demo
run: build
	@./build/bin/$(APP_NAME)

# run demo (Ninja build)
run-ninja: build-ninja
	@./$(NINJA_BUILD)/bin/$(APP_NAME)

# run all tests (parallel - uses NCPU cores, capped at 16 for GPU memory)
test: build
	@cd build && ctest -j16 --output-on-failure

# run all tests (Ninja build)
test-ninja: build-ninja
	@cd $(NINJA_BUILD) && ctest -j16 --output-on-failure

# run single test
test-one: build
	@./build/bin/nova-tests --gtest_filter="$(filter)"
	@echo "Usage: make test-one filter='TestSuite.TestName'"

# run pattern tests only
test-patterns: build
	@./build/bin/test_patterns-tests

# run benchmark binary
benchmark: build
	@./build/bin/nova_benchmarks

# build docker image
image:
	@docker image build -t $(APP_NAME) .

# Show help
help:
	@echo ""
	@echo "Nova CUDA Library - Build System"
	@echo ""
	@echo "Usage:"
	@echo "    make [target]"
	@echo ""
	@echo "Build Targets:"
	@echo "    make build              Build with Make (all CPU cores)"
	@echo "    make build-ninja        Build with Ninja (fastest, recommended)"
	@echo "    make configure          Configure for Make"
	@echo "    make configure-ninja    Configure for Ninja"
	@echo "    make clean              Clean all builds"
	@echo "    make clean-ninja        Clean Ninja build only"
	@echo ""
	@echo "Run Targets:"
	@echo "    make run                Run demo (Make build)"
	@echo "    make run-ninja          Run demo (Ninja build)"
	@echo "    make test               Run tests (16 parallel)"
	@echo "    make test-ninja         Run tests (Ninja build)"
	@echo "    make benchmark          Build, then run nova_benchmarks"
	@echo ""
	@echo "Quality Targets:"
	@echo "    make init               Install the prek git hooks"
	@echo "    make prek               Run all prek hooks over the whole tree"
	@echo "    make lint               Run clang-tidy static analysis"
	@echo "    make fmt                Apply clang-format in place"
	@echo "    make fmt-check          Check formatting with clang-format"
	@echo "    make sanitize           Build & test with ASan+UBSan"
	@echo "    make tsan               Build & test with ThreadSanitizer"
	@echo ""
	@echo "Options (forwarded by configure/configure-ninja):"
	@echo "    NOVA_ENABLE_NCCL=ON|OFF  Enable NCCL (default: ON)"
	@echo "    NOVA_ENABLE_MPI=ON|OFF   Enable MPI (default: OFF)"
	@echo ""
	@echo "Example (fastest build):"
	@echo "    make configure-ninja NOVA_ENABLE_NCCL=OFF"
	@echo "    make build-ninja"
	@echo "    make test-ninja"
	@echo ""

# Run clang-tidy static analysis.
#
# The config path is absolute because clang-tidy resolves --config-file relative
# to the compiler working directory, which for a Ninja build is the build dir.
lint:
	@cmake -G Ninja -B build-tidy \
		-DCMAKE_CXX_CLANG_TIDY="clang-tidy;--config-file=$(CURDIR)/.clang-tidy" \
		-DNOVA_ENABLE_NCCL=OFF -DNOVA_ENABLE_MPI=OFF
	@cmake --build build-tidy --parallel

# Check code formatting
fmt-check:
	@find $(SOURCE_DIRS) \( $(SOURCE_GLOBS) \) -type f -print0 \
		| xargs -0 clang-format --dry-run --Werror --style=file && echo "Format: OK"

# Apply clang-format in place.
fmt:
	@find $(SOURCE_DIRS) \( $(SOURCE_GLOBS) \) -type f -print0 \
		| xargs -0 clang-format -i --style=file && echo "Format: applied"

# Run every pre-commit hook over the whole tree, without needing a commit.
prek:
	@prek run --all-files

# Build and test with AddressSanitizer + UndefinedBehaviorSanitizer.
#
# protect_shadow_gap=0 is required on CUDA hosts: ASan's default shadow reservation
# leaves no room for the driver context (cudaGetDeviceCount returns
# cudaErrorMemoryAllocation). Overridable for hosts that do not need it.
NOVA_SANITIZE_ASAN_OPTIONS ?= protect_shadow_gap=0:detect_leaks=1:detect_stack_use_after_return=1

# Suppress leaks from third-party allocations this project cannot free (libnccl.so
# keeps per-communicator bookkeeping until process exit).
NOVA_SANITIZE_LSAN_OPTIONS ?= suppressions=$(CURDIR)/scripts/sanitize/lsan.supp

# nvcc forwards host compiler options through -Xcompiler; device kernels cannot
# be instrumented by host sanitizers.
sanitize:
	@cmake -G Ninja -B build-san \
		-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
		-DCMAKE_CUDA_FLAGS="-Xcompiler=-fsanitize=address -Xcompiler=-fsanitize=undefined -Xcompiler=-fno-omit-frame-pointer" \
		-DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" \
		-DNOVA_ENABLE_NCCL=OFF -DNOVA_ENABLE_MPI=OFF
	@cmake --build build-san --parallel
	@ASAN_OPTIONS=$(NOVA_SANITIZE_ASAN_OPTIONS) \
		LSAN_OPTIONS=$(NOVA_SANITIZE_LSAN_OPTIONS) \
		UBSAN_OPTIONS=print_stacktrace=1 \
		ctest --test-dir build-san --output-on-failure -j8

# ThreadSanitizer. Separate from `sanitize` because TSan cannot be combined with
# ASan. Host code in C++ and CUDA translation units is instrumented; device
# kernels are not.
tsan:
	@cmake -G Ninja -B build-tsan \
		-DCMAKE_BUILD_TYPE=Debug \
		-DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer -g" \
		-DCMAKE_CUDA_FLAGS="-Xcompiler=-fsanitize=thread -Xcompiler=-fno-omit-frame-pointer -Xcompiler=-g" \
		-DCMAKE_EXE_LINKER_FLAGS="-fsanitize=thread" \
		-DNOVA_ENABLE_NCCL=OFF -DNOVA_ENABLE_MPI=OFF
	@cmake --build build-tsan --parallel
# -j2 rather than -j8: ResetLikeExecuteIsolated calls cudaDeviceReset() on purpose,
# and running it beside other cases lets the reset land on their device.
	@TSAN_OPTIONS="halt_on_error=0 second_deadlock_stack=1" \
		ctest --test-dir build-tsan --output-on-failure -j2
