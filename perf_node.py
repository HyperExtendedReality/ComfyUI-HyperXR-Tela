"""Capture and display the latest [tela:perf] telemetry from Mie-Tela runs."""

from pathlib import Path
import re
from threading import Lock
import time

from comfy_api.latest import io

_LOCK = Lock()
_LAST_REPORT: dict | None = None
_TOKEN_RE = re.compile(r"([a-zA-Z0-9_]+)=([^\s]+)")


def parse_perf_log(log_path: Path) -> dict:
    """Parse the latest [tela:perf] summary, warnings, and attention line from a Tela log."""
    perf_lines: list[str] = []
    warnings: list[str] = []
    attention_line = ""
    dit_load_line = ""
    try:
        with log_path.open(encoding="utf-8", errors="replace") as log:
            for raw_line in log:
                line = raw_line.strip()
                if line.startswith("[tela:perf]"):
                    perf_lines.append(line)
                elif line.startswith(("[tela:perf:warn]", "tela: warning:", "tela: context windowing enabled")):
                    if line not in warnings:
                        warnings.append(line)
                elif "[tela:perf:strict]" in line and line not in warnings:
                    warnings.append(line)
                elif line.startswith("dit_load "):
                    dit_load_line = line
                elif re.match(r"^[ .:+=#-]*attention\s+\S", line):
                    attention_line = line[line.index("attention"):]
    except OSError as error:
        warnings.append(f"Could not read log {log_path}: {error}")

    last_perf = perf_lines[-1] if perf_lines else ""
    fields = dict(_TOKEN_RE.findall(last_perf))
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "log_path": str(log_path),
        "has_perf": bool(perf_lines),
        "perf_lines": perf_lines,
        "fields": fields,
        "attention": attention_line,
        "dit_load": dit_load_line,
        "warnings": warnings,
    }


def record_perf_log(log_path: Path) -> None:
    """Store the parsed [tela:perf] report for the most recent Tela run."""
    report = parse_perf_log(log_path)
    with _LOCK:
        global _LAST_REPORT
        _LAST_REPORT = report


def get_last_perf_report() -> dict | None:
    with _LOCK:
        return dict(_LAST_REPORT) if _LAST_REPORT is not None else None


def format_perf_report(report: dict | None) -> tuple[str, str, str, bool]:
    if not report:
        return (
            "No Mie-Tela run recorded yet in this ComfyUI session. Run a Tela render first, then re-run this node.",
            "",
            "",
            True,
        )

    lines = [f"time={report['timestamp']} log={report['log_path']}"]
    if report.get("attention"):
        lines.append(report["attention"])
    if report.get("dit_load"):
        lines.append(report["dit_load"])

    fields = report.get("fields") or {}
    if fields:
        stage_keys = ("load", "enc", "dit", "vae", "total", "peak_vram", "vram_plan", "streamed_blocks")
        stage_parts = [f"{k}={fields[k]}" for k in stage_keys if k in fields]
        if stage_parts:
            lines.append("timings/vram: " + " ".join(stage_parts))

        fast_keys = ("cuda_graph", "pdl", "qkv_chunk", "quant_norm", "attn_gate", "swiglu_quant", "mlp_gate")
        fast_parts = [f"{k}={fields[k]}" for k in fast_keys if k in fields]
        if fast_parts:
            lines.append("fastpath: " + " ".join(fast_parts))

        extra_keys = ("text_evictions", "heap_parks", "gpu_limit", "ref_cache", "overlap_encode")
        extra_parts = [f"{k}={fields[k]}" for k in extra_keys if k in fields]
        if extra_parts:
            lines.append("memory/cache: " + " ".join(extra_parts))
    elif not report.get("has_perf"):
        lines.append("perf: no [tela:perf] line found in log")

    warnings = list(report.get("warnings") or [])
    if warnings:
        lines.append("warnings:")
        lines.extend(f"  - {w}" for w in warnings)

    raw_perf = "\n".join(report.get("perf_lines") or [])
    return "\n".join(lines), "\n".join(warnings), raw_perf, len(warnings) == 0


class TelaPerfReport(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaPerfReport",
            display_name="Tela Perf Report 🐑",
            category="Mie/Tela",
            description="Show [tela:perf] timings, VRAM, CUDA Graph/PDL/fusion flags, and warnings from the latest Mie-Tela run.",
            is_output_node=True,
            inputs=[
                io.Boolean.Input("fail_on_warning", default=False, optional=True),
            ],
            outputs=[
                io.String.Output("summary"),
                io.String.Output("warnings"),
                io.String.Output("raw_perf"),
                io.Boolean.Output("ok"),
                io.String.Output("log_path"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, fail_on_warning=False):
        return float("nan")

    @classmethod
    def execute(cls, fail_on_warning=False):
        report = get_last_perf_report()
        summary, warnings, raw_perf, ok = format_perf_report(report)
        log_path = report["log_path"] if report else ""
        if fail_on_warning and warnings:
            raise RuntimeError("Mie-Tela perf warnings:\n" + warnings)
        return io.NodeOutput(
            summary,
            warnings,
            raw_perf,
            ok,
            log_path,
            ui={"text": (summary,)},
        )


def measure_gpu_tflops(size: int = 4096, iters: int = 20, warmup: int = 5) -> dict:
    """Measure achieved GEMM TFLOPS (FP16/BF16/TF32/FP32) and copy bandwidth (GB/s) on CUDA."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in PyTorch.")

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    flops = 2.0 * (size ** 3)

    def _bench_gemm(dtype, allow_tf32: bool) -> float:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        try:
            a = torch.randn((size, size), device=device, dtype=dtype)
            b = torch.randn((size, size), device=device, dtype=dtype)
            for _ in range(warmup):
                torch.matmul(a, b)
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                torch.matmul(a, b)
            end.record()
            torch.cuda.synchronize(device)
            ms = start.elapsed_time(end) / iters
            return (flops / (ms * 1e-3)) / 1e12 if ms > 0 else 0.0
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.cuda.empty_cache()

    fp16 = _bench_gemm(torch.float16, False)
    bf16 = _bench_gemm(torch.bfloat16, False)
    tf32 = _bench_gemm(torch.float32, True)
    fp32 = _bench_gemm(torch.float32, False)

    # Measure memory copy bandwidth using ~128 MiB fp32 tensors (read + write = 2 * bytes).
    elems = 32 * 1024 * 1024
    src = torch.empty(elems, device=device, dtype=torch.float32)
    dst = torch.empty_like(src)
    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        dst.copy_(src)
    end.record()
    torch.cuda.synchronize(device)
    copy_ms = start.elapsed_time(end) / iters
    bytes_moved = 2.0 * src.numel() * src.element_size()
    mem_gbps = (bytes_moved / (copy_ms * 1e-3)) / 1e9 if copy_ms > 0 else 0.0
    del src, dst
    torch.cuda.empty_cache()

    return {
        "gpu": props.name,
        "cc": f"sm_{props.major}{props.minor}",
        "vram_gib": props.total_memory / (1024 ** 3),
        "size": size,
        "iters": iters,
        "fp16_tflops": fp16,
        "bf16_tflops": bf16,
        "tf32_tflops": tf32,
        "fp32_tflops": fp32,
        "mem_gbps": mem_gbps,
    }


def format_tflops_report(stats: dict) -> str:
    return "\n".join(
        [
            f"gpu={stats['gpu']} ({stats['cc']}, {stats['vram_gib']:.1f} GiB) matmul={stats['size']}^3 iters={stats['iters']}",
            f"FP16 Tensor Core : {stats['fp16_tflops']:.2f} TFLOPS",
            f"BF16 Tensor Core : {stats['bf16_tflops']:.2f} TFLOPS",
            f"TF32 Tensor Core : {stats['tf32_tflops']:.2f} TFLOPS",
            f"FP32 CUDA Core   : {stats['fp32_tflops']:.2f} TFLOPS",
            f"HBM Copy BW      : {stats['mem_gbps']:.1f} GB/s",
        ]
    )


class TelaTflopsChecker(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaTflopsChecker",
            display_name="Tela TFLOPS Check 🐑",
            category="Mie/Tela",
            description="Measure achieved FP16/BF16/TF32/FP32 GEMM TFLOPS and HBM copy bandwidth (GB/s) on the active CUDA GPU.",
            is_output_node=True,
            inputs=[
                io.Int.Input("matrix_size", default=4096, min=1024, max=8192, step=512),
                io.Int.Input("iterations", default=20, min=5, max=200, step=5),
            ],
            outputs=[
                io.String.Output("summary"),
                io.Float.Output("fp16_tflops"),
                io.Float.Output("bf16_tflops"),
                io.Float.Output("fp32_tflops"),
                io.Float.Output("mem_gbps"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, matrix_size=4096, iterations=20):
        return float("nan")

    @classmethod
    def execute(cls, matrix_size=4096, iterations=20):
        stats = measure_gpu_tflops(size=int(matrix_size), iters=int(iterations))
        summary = format_tflops_report(stats)
        return io.NodeOutput(
            summary,
            stats["fp16_tflops"],
            stats["bf16_tflops"],
            stats["fp32_tflops"],
            stats["mem_gbps"],
            ui={"text": (summary,)},
        )
