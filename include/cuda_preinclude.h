#pragma once

/**
 * @file cuda_preinclude.h
 * @brief Pulls in the CUDA runtime ahead of any extern "C" context
 *
 * Nothing includes this header. It was added alongside a fix for 127 compilation
 * errors about extern "C" and templates (bfa743f), and the instruction here used to
 * say it "MUST be force-included at the start of every compilation unit using tests" --
 * but no CMakeLists ever force-included it, and the tree builds and its 2689 tests pass
 * without it.
 *
 * Kept as a one-line convenience for a translation unit that wants the runtime and
 * cuBLAS declarations together. If a future build does need the runtime first, wire it
 * up with target_compile_options(... -include ...) and say so here; until then, do not
 * read the sentence above as a requirement the build is failing to meet.
 */

#include <cuda_runtime.h>
#include <cublas_v2.h>
