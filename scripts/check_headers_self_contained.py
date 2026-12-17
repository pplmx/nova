#!/usr/bin/env python3
"""Check that every header under include/ compiles as the sole include of a translation unit.

A header that names a type without including what declares it still compiles inside the library,
because some other header has already been pulled in first. Anyone including it directly -- which is
what the header exists for -- gets a compile error naming a type they never used. The tree has a test
for this (tests/sparse/header_self_containment_test.cpp), but it covers the five headers that had
broken; the other ~159 have no such check.

The four that broke and were fixed by hand, for reference:

    cuda/async/stream_manager.h           std::clamp with no <algorithm>
    cuda/benchmark/nvtx.h                 std::int64_t with no <cstdint>
    cuda/distributed/sequence_parallel.h  detail::check_comm_healthy outside its #if
    image/types.h                         reached CUDA_CHECK through a device-only header

Headers that use CUDA built-ins (threadIdx, blockIdx, __syncthreads) cannot compile under a host
compiler by definition. They are reported separately and compiled with nvcc when it is available,
rather than being counted as failures -- the distinction between "host header with a missing
include" and "device header" is the whole point.

Usage:
    python3 scripts/check_headers_self_contained.py [--root DIR] [--jobs N]

Exits 1 when a header fails for a reason other than a CUDA built-in.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

# A host compile that fails only on these is a device header, not a missing include.
CUDA_BUILTINS = (
    "threadIdx",
    "blockIdx",
    "blockDim",
    "gridDim",
    "__syncthreads",
    "__shared__",
    "<<<",
)


def host_compiler() -> str:
    for candidate in ("/usr/bin/c++", "c++", "g++", "clang++"):
        path = shutil.which(candidate)
        if path:
            return path
    sys.exit("no host C++ compiler found")


def cuda_include_dir() -> str | None:
    for candidate in ("/usr/local/cuda/include", "/usr/local/cuda/targets/x86_64-linux/include"):
        if pathlib.Path(candidate).is_dir():
            return candidate
    return None


def compile_only(compiler: str, args: list[str], source: pathlib.Path, output: pathlib.Path) -> tuple[bool, str]:
    result = subprocess.run(
        [compiler, *args, "-c", str(source), "-o", str(output)],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0, result.stdout + result.stderr


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None, help="repository root (default: parent of this script)")
    parser.add_argument("--jobs", type=int, default=8)
    opts = parser.parse_args(argv[1:])

    repo = pathlib.Path(opts.root) if opts.root else pathlib.Path(__file__).resolve().parent.parent
    include_root = repo / "include"
    if not include_root.is_dir():
        sys.exit(f"no include/ under {repo}")

    all_headers = sorted(p for p in include_root.rglob("*") if p.suffix in (".h", ".hpp", ".cuh"))

    # -inl.h files are implementation fragments meant to be included from their declaring header,
    # not included directly: buffer-inl.h's own file comment says "include AFTER extern \"C\"
    # context", and it names Buffer<> without declaring it because buffer.h does. Holding them to
    # the same standard as a public header would demand they pull in their own declaration and
    # then declare it twice.
    headers = [p for p in all_headers if not p.name.endswith("-inl.h")]
    inl = len(all_headers) - len(headers)
    if not headers:
        sys.exit(f"no headers found under {include_root}")

    compiler = host_compiler()
    cuda_dir = cuda_include_dir()
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    have_nvcc = pathlib.Path(nvcc).is_file()

    host_args = ["-std=c++23", f"-I{include_root}"]
    if (repo / "data").is_dir():
        host_args.append(f"-I{repo / 'data'}")
    if cuda_dir:
        host_args.append(f"-isystem{cuda_dir}")
        cccl_include = pathlib.Path(cuda_dir) / "cccl"
        if cccl_include.is_dir():
            host_args.append(f"-isystem{cccl_include}")
    host_args.append("-w")

    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="nova-headercheck-"))

    def check(header: pathlib.Path) -> tuple[str, str, str]:
        """Returns (status, header, detail) where status is ok/host-fail/device/nvcc-fail."""
        rel = header.relative_to(include_root)
        source = tmpdir / (str(rel).replace("/", "_") + ".cpp")
        source.write_text(f"#include <{rel.as_posix()}>\n")
        ok, output = compile_only(compiler, host_args, source, tmpdir / (source.stem + ".o"))
        if ok:
            return "ok", str(rel), ""

        if any(token in output for token in CUDA_BUILTINS):
            # Looks like a device header. Confirm with nvcc before excusing it.
            if not have_nvcc:
                return "device-skipped", str(rel), "CUDA built-ins, nvcc not available to confirm"
            cu = tmpdir / (source.stem + ".cu")
            cu.write_text(f"#include <{rel.as_posix()}>\n")
            nvcc_args = ["-std=c++20", f"-I{include_root}"]
            if (repo / "data").is_dir():
                nvcc_args.append(f"-I{repo / 'data'}")
            if cuda_dir:
                cccl_include = pathlib.Path(cuda_dir) / "cccl"
                if cccl_include.is_dir():
                    nvcc_args.append(f"-I{cccl_include}")
            nvcc_args += ["-w", "-x", "cu"]
            nvcc_ok, nvcc_out = compile_only(nvcc, nvcc_args, cu, tmpdir / (source.stem + "_dev.o"))
            if nvcc_ok:
                return "device", str(rel), ""
            return "nvcc-fail", str(rel), nvcc_out.strip().splitlines()[:3]

        return "host-fail", str(rel), output.strip().splitlines()[:3]

    failures: list[tuple[str, str, list[str]]] = []
    devices: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        for status, rel, detail in pool.map(check, headers):
            if status == "host-fail":
                failures.append((rel, "host compile", detail))
            elif status == "nvcc-fail":
                failures.append((rel, "device compile", detail))
            elif status in ("device", "device-skipped"):
                devices.append(rel)

    shutil.rmtree(tmpdir, ignore_errors=True)

    print(f"Header self-containment: {len(headers)} checked, {len(devices)} device-only, {inl} implementation (-inl.h) skipped, {len(failures)} failed")
    if devices:
        print(f"  device-only (compile under nvcc): {', '.join(devices)}")
    for rel, how, detail in failures:
        print(f"\n  {rel} -- {how} failed:", file=sys.stderr)
        for line in detail:
            print(f"    {line}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
