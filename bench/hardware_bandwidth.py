#!/usr/bin/env python3
"""Empirical memory/storage transfer-path bandwidth benchmark.

Measures, in GB/s (10^9 bytes/s, decimal):
  1. VRAM read        -- pure on-GPU device-memory read bandwidth
  2. DRAM  -> VRAM     -- H2D over PCIe, ordinary pinned host memory
  3. CXL   -> VRAM     -- H2D over PCIe, host memory physically bound to the
                          CXL-attached NUMA node via mbind(2), then pinned
                          for DMA via cudaHostRegister (same mechanism as 2,
                          differing only in the source memory's NUMA
                          placement, so the two are a controlled comparison)
  4. NVMe read         -- O_DIRECT, bypasses the page cache
  5. NVMe write        -- O_DIRECT, bypasses the page cache

Design notes:
  - Test 1 is timed with CUDA events (device-side, excludes host dispatch
    overhead) via repeated `.sum()` reductions -- a reduction reads the full
    N-byte tensor once and writes O(1) bytes back, isolating read bandwidth
    from the read+write bandwidth a copy/elementwise-write kernel would mix
    in.
  - Tests 2 and 3 are timed with wall-clock time bracketed by
    torch.cuda.synchronize(), since host-side copy dispatch is a real,
    unavoidable part of an H2D transfer's cost, not overhead to exclude.
    Both use the identical `dst.copy_(src, non_blocking=True)` code path;
    only how `src`'s memory was allocated differs, so any gap between (2)
    and (3) is attributable to the DRAM-vs-CXL physical placement, not to a
    different transfer mechanism.
  - Test 3's placement is verified twice: mbind(2) sets the physical NUMA
    policy, and move_pages(2) after fault-in confirms the pages actually
    landed on the target node (mbind can silently fail to relocate
    already-resident pages in some kernel paths; this is what actually
    happened, empirically, once during development -- the check catches it
    rather than silently reporting a wrong node's bandwidth).
  - Tests 4 and 5 mirror the exact O_DIRECT open/write/read pattern already
    validated in this project's LMCache disk-tier work (chunked, block-
    aligned I/O; no page-cache warm-up possible or needed, since O_DIRECT
    bypasses the cache on every call regardless of prior cache state).
  - Every test does untimed warmup iterations first (JIT/kernel-launch
    overhead, first-touch page faults, filesystem metadata caching), then
    times only the steady-state iterations.
"""
import argparse
import ctypes
import ctypes.util
import mmap
import os
import re
import shutil
import subprocess
import sys
import time

GIB = 1024 ** 3
GB = 1_000_000_000  # decimal GB/s, matching common hardware-spec convention


# ─────────────────────────── CXL NUMA node discovery ────────────────────────

def find_cxl_numa_node() -> int | None:
    """A CPU-less, memory-bearing NUMA node is this machine class's CXL
    signature (confirmed earlier against `numactl -H`: node 2 has no CPUs
    and a much higher inter-node distance than the two ordinary DRAM
    nodes). Returns None if no such node exists (or numactl is absent) so
    the caller can skip test 3 gracefully rather than mis-measure it."""
    try:
        out = subprocess.run(
            ["numactl", "-H"], capture_output=True, text=True, check=True
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None

    cpu_nodes: set[int] = set()
    mem_nodes: set[int] = set()
    for line in out.splitlines():
        m = re.match(r"node (\d+) cpus:\s*(.*)", line)
        if m and m.group(2).strip():
            cpu_nodes.add(int(m.group(1)))
        m = re.match(r"node (\d+) size:\s*(\d+)\s*MB", line)
        if m and int(m.group(2)) > 0:
            mem_nodes.add(int(m.group(1)))

    candidates = sorted(mem_nodes - cpu_nodes)
    return candidates[0] if candidates else None


def mbind_to_node(addr: int, nbytes: int, node: int) -> None:
    """Binds [addr, addr+nbytes) to a single NUMA node via a raw mbind(2)
    syscall (Python's mmap module has no NUMA-policy support). Ported
    directly from this project's cxl_core.py, including the deliberately
    generous maxnode -- binding to the CXL node specifically fails EINVAL
    at the tight minimal maxnode on this machine, for reasons not fully
    root-caused, even though the tight value works for ordinary DRAM
    nodes."""
    MPOL_BIND = 2
    SYS_MBIND = 237
    MBIND_MAXNODE = 64

    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    libc.syscall.restype = ctypes.c_long

    words = (MBIND_MAXNODE + 63) // 64
    mask = (ctypes.c_ulong * words)()
    mask[node // 64] = 1 << (node % 64)

    ret = libc.syscall(
        ctypes.c_long(SYS_MBIND),
        ctypes.c_void_p(addr),
        ctypes.c_ulong(nbytes),
        ctypes.c_int(MPOL_BIND),
        ctypes.cast(mask, ctypes.c_void_p),
        ctypes.c_ulong(MBIND_MAXNODE),
        ctypes.c_uint(0),
    )
    if ret != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, f"mbind(node={node}) failed: {os.strerror(errno)}")


def verify_page_node(addr: int) -> int:
    """move_pages(2) with an empty move-list still reports the *current*
    node of the queried page -- used here read-only, as a check that mbind
    actually placed the page where requested, not to move anything."""
    SYS_MOVE_PAGES = 279
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    libc.syscall.restype = ctypes.c_long

    pages = (ctypes.c_void_p * 1)(addr)
    status = (ctypes.c_int * 1)(0)
    ret = libc.syscall(
        ctypes.c_long(SYS_MOVE_PAGES),
        ctypes.c_int(0),  # pid 0 == self
        ctypes.c_ulong(1),
        ctypes.cast(pages, ctypes.c_void_p),
        ctypes.c_void_p(0),  # nodes=NULL -> query-only mode
        ctypes.cast(status, ctypes.c_void_p),
        ctypes.c_int(0),
    )
    if ret != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, f"move_pages query failed: {os.strerror(errno)}")
    return status[0]


# ─────────────────────────────────  GPU tests  ───────────────────────────────

def bench_vram_read(size_bytes: int, n_iters: int, warmup: int = 5) -> float:
    import torch

    n = size_bytes // 4
    a = torch.empty(n, dtype=torch.float32, device="cuda")
    a.fill_(1.0)

    for _ in range(warmup):
        _ = a.sum()
    torch.cuda.synchronize()

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n_iters):
        _ = a.sum()
    end.record()
    torch.cuda.synchronize()

    elapsed_s = start.elapsed_time(end) / 1000.0
    del a
    torch.cuda.empty_cache()
    return (size_bytes * n_iters) / elapsed_s / GB


def bench_h2d_pinned(size_bytes: int, n_iters: int, warmup: int = 5) -> float:
    import torch

    host = torch.empty(size_bytes, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(size_bytes, dtype=torch.uint8, device="cuda")

    for _ in range(warmup):
        dev.copy_(host, non_blocking=True)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        dev.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    del host, dev
    torch.cuda.empty_cache()
    return (size_bytes * n_iters) / (t1 - t0) / GB


def bench_cxl_to_vram(size_bytes: int, n_iters: int, node: int, warmup: int = 5) -> tuple[float, int]:
    """Returns (bandwidth_GBps, verified_node) so the caller can report the
    actual placement the measurement reflects, not just the requested one."""
    import torch

    buf = mmap.mmap(
        -1, size_bytes,
        flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))

    mbind_to_node(addr, size_bytes, node)
    ctypes.memset(addr, 0, size_bytes)  # fault every page in under the policy
    verified_node = verify_page_node(addr)
    if verified_node != node:
        buf.close()
        raise RuntimeError(
            f"mbind requested node {node} but move_pages reports pages actually "
            f"landed on node {verified_node} -- refusing to report a mislabeled result"
        )

    cudart = torch.cuda.cudart()
    err = cudart.cudaHostRegister(addr, size_bytes, 0)
    if int(err) != 0:
        buf.close()
        raise RuntimeError(f"cudaHostRegister failed: {err}")

    try:
        host = torch.frombuffer(buf, dtype=torch.uint8)
        if not host.is_pinned():
            raise RuntimeError("cudaHostRegister succeeded but tensor not reported pinned")
        dev = torch.empty(size_bytes, dtype=torch.uint8, device="cuda")

        for _ in range(warmup):
            dev.copy_(host, non_blocking=True)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_iters):
            dev.copy_(host, non_blocking=True)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        del dev
        torch.cuda.empty_cache()
        return (size_bytes * n_iters) / (t1 - t0) / GB, verified_node
    finally:
        cudart.cudaHostUnregister(addr)
        buf.close()


# ─────────────────────────────────  NVMe tests  ──────────────────────────────

def _fs_block_size(path: str) -> int:
    return os.statvfs(path).f_bsize


def bench_nvme_write(size_bytes: int, n_iters: int, path: str, block: int = 16 * 1024 * 1024) -> float:
    fs_bs = _fs_block_size(os.path.dirname(path) or ".")
    assert block % fs_bs == 0 and size_bytes % block == 0, "sizes must be block-aligned for O_DIRECT"

    buf = mmap.mmap(-1, block)  # anonymous mmap is page-aligned, safe for O_DIRECT
    buf.write(os.urandom(block))

    per_iter_gbps = []
    for _ in range(n_iters):
        if os.path.exists(path):
            os.remove(path)
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_DIRECT, 0o644)
        try:
            written = 0
            t0 = time.perf_counter()
            while written < size_bytes:
                buf.seek(0)
                n = os.write(fd, buf)
                written += n
            os.fsync(fd)
            t1 = time.perf_counter()
        finally:
            os.close(fd)
        per_iter_gbps.append(written / (t1 - t0) / GB)

    buf.close()
    return sum(per_iter_gbps) / len(per_iter_gbps)


def bench_nvme_read(size_bytes: int, n_iters: int, path: str, block: int = 16 * 1024 * 1024) -> float:
    fs_bs = _fs_block_size(os.path.dirname(path) or ".")
    assert block % fs_bs == 0 and size_bytes % block == 0, "sizes must be block-aligned for O_DIRECT"
    assert os.path.getsize(path) >= size_bytes, "read test file smaller than requested size"

    buf = mmap.mmap(-1, block)

    per_iter_gbps = []
    for _ in range(n_iters):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            read_total = 0
            t0 = time.perf_counter()
            while read_total < size_bytes:
                buf.seek(0)
                n = os.readv(fd, [buf])
                if n == 0:
                    break
                read_total += n
            t1 = time.perf_counter()
        finally:
            os.close(fd)
        per_iter_gbps.append(read_total / (t1 - t0) / GB)

    buf.close()
    return sum(per_iter_gbps) / len(per_iter_gbps)


# ─────────────────────────────────  reporting  ───────────────────────────────

ROW_ORDER = [
    ("vram_read", "VRAM read (GPU-local)"),
    ("h2d_dram", "DRAM → VRAM (H2D, pinned)"),
    ("cxl_to_vram", "CXL → VRAM (H2D, pinned)"),
    ("nvme_read", "NVMe read (O_DIRECT)"),
    ("nvme_write", "NVMe write (O_DIRECT)"),
]


def render_markdown(results: dict, meta: dict) -> str:
    lines = [
        f"### Measured transfer-path bandwidth ({meta['gpu_name']}, {meta['size_gib']:.1f} GiB, "
        f"{meta['n_iters']} iters, mean of steady-state runs)",
        "",
        "| Path | Bandwidth (GB/s) | Notes |",
        "|---|---|---|",
    ]
    for key, label in ROW_ORDER:
        val, note = results.get(key, (None, "not measured"))
        val_s = f"{val:.2f}" if val is not None else "n/a"
        lines.append(f"| {label} | {val_s} | {note} |")
    return "\n".join(lines)


def render_latex(results: dict, meta: dict) -> str:
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\begin{tabular}{lrl}",
        r"\toprule",
        r"Path & Bandwidth (GB/s) & Notes \\",
        r"\midrule",
    ]
    for key, label in ROW_ORDER:
        val, note = results.get(key, (None, "not measured"))
        val_s = f"{val:.2f}" if val is not None else "n/a"
        label_e = label.replace("→", "$\\rightarrow$")
        note_e = note.replace("_", r"\_")
        lines.append(f"{label_e} & {val_s} & {note_e} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Measured transfer-path bandwidth on {meta['gpu_name']} "
        rf"({meta['size_gib']:.1f}~GiB transfers, mean of {meta['n_iters']} steady-state iterations).}}",
        r"\label{tab:hw-bandwidth}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size-gib", type=float, default=2.0)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--cxl-node", type=int, default=None, help="override auto-detected CXL NUMA node")
    ap.add_argument(
        "--nvme-dir", default=os.path.expanduser("~/bench_nvme_scratch"),
        help="directory for the NVMe O_DIRECT test file (created if missing)",
    )
    args = ap.parse_args()

    size_bytes = int(args.size_gib * GIB)
    size_bytes -= size_bytes % (16 * 1024 * 1024)  # round down to the I/O block size
    n_iters = args.iters

    import torch
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA device"
    meta = {"gpu_name": gpu_name, "size_gib": size_bytes / GIB, "n_iters": n_iters}

    results: dict[str, tuple[float | None, str]] = {}

    print(f"[1/5] VRAM read ({meta['size_gib']:.2f} GiB x {n_iters})...", file=sys.stderr)
    try:
        bw = bench_vram_read(size_bytes, n_iters)
        results["vram_read"] = (bw, "pure device-side reduction, CUDA-event timed")
    except Exception as e:
        results["vram_read"] = (None, f"failed: {e}")

    print(f"[2/5] DRAM -> VRAM ({meta['size_gib']:.2f} GiB x {n_iters})...", file=sys.stderr)
    try:
        bw = bench_h2d_pinned(size_bytes, n_iters)
        results["h2d_dram"] = (bw, "torch pin_memory(), ordinary DRAM placement")
    except Exception as e:
        results["h2d_dram"] = (None, f"failed: {e}")

    node = args.cxl_node if args.cxl_node is not None else find_cxl_numa_node()
    print(f"[3/5] CXL -> VRAM (node={node}, {meta['size_gib']:.2f} GiB x {n_iters})...", file=sys.stderr)
    if node is None:
        results["cxl_to_vram"] = (None, "no CPU-less memory-only NUMA node found (no CXL device?)")
    else:
        try:
            bw, verified_node = bench_cxl_to_vram(size_bytes, n_iters, node)
            results["cxl_to_vram"] = (bw, f"mbind+cudaHostRegister, NUMA node {verified_node} (verified via move_pages)")
        except Exception as e:
            results["cxl_to_vram"] = (None, f"failed: {e}")

    os.makedirs(args.nvme_dir, exist_ok=True)
    test_path = os.path.join(args.nvme_dir, "bandwidth_test.bin")
    free_bytes = shutil.disk_usage(args.nvme_dir).free
    print(f"[4/5] NVMe write ({meta['size_gib']:.2f} GiB x {n_iters}) at {args.nvme_dir}...", file=sys.stderr)
    if free_bytes < size_bytes * 2:
        msg = f"insufficient free space at {args.nvme_dir} ({free_bytes / GIB:.1f} GiB free)"
        results["nvme_write"] = (None, msg)
        results["nvme_read"] = (None, msg)
    else:
        try:
            bw = bench_nvme_write(size_bytes, n_iters, test_path)
            results["nvme_write"] = (bw, f"O_DIRECT, {test_path}")
        except Exception as e:
            results["nvme_write"] = (None, f"failed: {e}")

        print(f"[5/5] NVMe read ({meta['size_gib']:.2f} GiB x {n_iters})...", file=sys.stderr)
        try:
            bw = bench_nvme_read(size_bytes, n_iters, test_path)
            results["nvme_read"] = (bw, f"O_DIRECT, {test_path}")
        except Exception as e:
            results["nvme_read"] = (None, f"failed: {e}")
        finally:
            if os.path.exists(test_path):
                os.remove(test_path)

    print("", file=sys.stderr)
    print(render_markdown(results, meta))
    print()
    print(render_latex(results, meta))


if __name__ == "__main__":
    main()
