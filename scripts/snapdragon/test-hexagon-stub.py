#!/usr/bin/env python3
"""Host-side test wrapper for the stubbed ggml-hexagon backend (GGML_HEXAGON_STUB=ON).

Because the stubbed NPU returns dummy/zeroed data, numerical accuracy checks in
test-llama-archs and test-backend-ops are not meaningful. Instead, this script
validates host-side invariants:
  - support:  test-backend-ops support exits 0 with no wire/stub errors
  - sweep:    arch (v73..v85), constrained HW (NHVX/VTCM), mdev/multi-device,
              and feature toggle sweeps run without crashes or wire errors
  - archs:    all architectures in test-llama-archs run without crashes/wire
              errors, and flagship architectures have 0 rejected ops
  - fusion:     OPFUSION=1 reduces serialized n-ops and emits expected fused ops
  - ops-fusion: test-backend-ops fusion cases run cleanly and fire all fusion ops
  - lowering:   OPLOWER=1 lowers F32 roots and saves memory
  - cache:      repeated graph executions hit the host graph cache
"""

import argparse
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("test-hexagon-stub")

FATAL_PATTERNS = [
    re.compile(r"ggml-hex: stub opbatch #\d+:"),
    re.compile(r"dsp-rsp (?!OK\b)"),
    re.compile(r"GGML_ASSERT|GGML_ABORT"),
    re.compile(r"AddressSanitizer|UndefinedBehaviorSanitizer|LeakSanitizer"),
]

RE_SUPPORTS_YES = re.compile(r"supports-op .*\|yes\s*$", re.MULTILINE)
RE_SUPPORTS_NO  = re.compile(r"supports-op .*\|no\s*$", re.MULTILINE)
RE_EXECUTE_OP   = re.compile(r"execute-op ([^|\s]+)\|")
RE_OPQUEUE_PUSH = re.compile(r"opqueue-push batch #\d+ : .*?n-ops (\d+)")
RE_LOWER        = re.compile(r"lower oplower=(\d+) roots=(\d+)/(\d+) mm_out=(\d+) saved=(\d+)B")
RE_GRAPH_COMP   = re.compile(r"graph-compute n_nodes (\d+)")
RE_PROFILE_OP   = re.compile(r"profile-op .*usec (\d+) cycles (\d+) start (\d+)")

ZERO_REJECT_ARCHS = [
    "afmoe", "arcee", "arctic", "baichuan", "bailingmoe", "bailingmoe2",
    "bailingmoe3", "beam", "bienenelfe1", "bitnet", "bloom", "chatglm",
    "clover_moe", "codeshell", "cogvlm", "cohere2", "cohere2moe",
    "cohere_asr_v2", "command-r", "dbrx", "deci", "deepseek", "deepseek32",
    "domynedge", "dots1", "dots3note", "dream", "ergo", "ernie4_5",
    "ernie4_5-moe", "exaone", "exaone-moe", "exaone4", "falcon", "falcon-h1",
    "flint", "gemma", "gemma2", "gemma3", "gemma4", "glm-dsa", "glm4",
    "glm4moe", "glm5-next", "gpt-oss", "gpt2", "gptneox", "granite",
    "granite_swa", "granitehybrid", "granitemoe", "grok", "grovemoe",
    "hrm_text", "hunyuan-dense", "hunyuan-moe", "hunyuan_vl", "hy_v3",
    "hy_v4", "hy_v4_flash", "internlm2", "jais", "jais2", "jamba",
    "k2-horizon", "kimi-linear", "laguna", "lfm2", "lfm2moe", "lfm3",
    "limite", "llada", "llada-moe", "llama", "llama4", "maincoder",
    "maion-coder", "mamba", "mamba2", "maple", "mellum", "mimo2", "minicpm",
    "minicpm3", "minicpm5_moe", "minimax-01", "minimax-m2", "mistral-large4",
    "mistral3", "mistral4", "moshi", "mpt", "muse-glimmer", "muse-spark",
    "nanbeige", "nemotron", "nemotron_h", "nemotron_h_moe", "olmo", "olmo2",
    "olmoe", "openelm", "orion", "paddleocr", "pangu-embedded", "phi2",
    "phi3", "phimoe", "plamo", "plamo2", "plamo3", "pockettts", "qwen",
    "qwen2", "qwen2moe", "qwen2vl", "qwen3", "qwen35", "qwen35moe",
    "qwen3moe", "qwen3next", "qwen3tts", "qwen3vl", "qwen3vlmoe", "refact",
    "ricursive", "rnd1", "seed_oss", "sensenova_u1", "smallthinker",
    "smollm3", "spark2_5", "stablelm", "starcoder", "starcoder2", "step35",
    "t5", "talkie", "xing4_0", "xverse",
]


def find_bin_dir(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            return p
        raise SystemExit(f"error: --bin-dir does not exist: {p}")

    for candidate in ["build-hex-stub/bin", "build/bin"]:
        p = Path(candidate)
        if (p / "test-backend-ops").exists():
            return p

    raise SystemExit("error: could not locate bin dir; pass --bin-dir <path>")


def run_cmd(
    cmd: List[str],
    env_overrides: Optional[Dict[str, str]] = None,
    timeout: int = 180,
) -> Tuple[int, str]:
    env = os.environ.copy()
    # clear inherited GGML_HEXAGON_* so each test case runs with a clean config
    for k in list(env.keys()):
        if k.startswith("GGML_HEXAGON_"):
            del env[k]
    if env_overrides:
        env.update(env_overrides)

    proc = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout


def check_fatal_output(output: str) -> List[str]:
    hits = []
    for line in output.splitlines():
        for pat in FATAL_PATTERNS:
            if pat.search(line):
                hits.append(line.strip())
                break
    return hits


def check_no_crash(rc: int, output: str, allow_rc1: bool = False) -> Optional[str]:
    if rc < 0:
        return f"terminated by signal {-rc}"
    if allow_rc1:
        if rc not in (0, 1):
            return f"unexpected exit code {rc}"
    elif rc != 0:
        return f"exit code {rc}"

    fatals = check_fatal_output(output)
    if fatals:
        return f"fatal log lines ({len(fatals)}): {fatals[0]}"
    return None


def suite_support(bin_dir: Path, verbose: bool) -> Tuple[bool, str]:
    cmd = [str(bin_dir / "test-backend-ops"), "support", "-b", "HTP0"]
    rc, out = run_cmd(cmd)
    err = check_no_crash(rc, out, allow_rc1=False)
    if err:
        return False, f"{err}\n{out[-2000:]}"

    n_sup = len(re.findall(r":\s*(?:\x1b\[[0-9;]*m)?SUPPORTED", out))
    n_unsup = len(re.findall(r":\s*(?:\x1b\[[0-9;]*m)?NOT SUPPORTED", out))
    if n_sup == 0:
        return False, "0 supported ops reported"

    if verbose:
        logger.info(out)
    return True, f"{n_sup} supported, {n_unsup} not supported"


def suite_sweep(bin_dir: Path, verbose: bool) -> Tuple[bool, str]:
    ops_bin = str(bin_dir / "test-backend-ops")
    arch_bin = str(bin_dir / "test-llama-archs")

    cases = [
        ("arch-v73", [ops_bin, "support", "-b", "HTP0"], {"GGML_HEXAGON_ARCH": "v73"}, False, ["Hexagon Arch version v73", "hvx 4"]),
        ("arch-v75", [ops_bin, "support", "-b", "HTP0"], {"GGML_HEXAGON_ARCH": "v75"}, False, ["Hexagon Arch version v75", "hvx 6"]),
        ("arch-v79", [ops_bin, "support", "-b", "HTP0"], {"GGML_HEXAGON_ARCH": "v79"}, False, ["Hexagon Arch version v79", "hvx 8"]),
        ("arch-v81", [ops_bin, "support", "-b", "HTP0"], {"GGML_HEXAGON_ARCH": "v81"}, False, ["Hexagon Arch version v81", "DMA64 enabled"]),
        ("arch-v85", [ops_bin, "support", "-b", "HTP0"], {"GGML_HEXAGON_ARCH": "v85"}, False, ["Hexagon Arch version v85", "DMA64 enabled"]),
        ("tight-hw", [arch_bin, "-b", "HTP0", "-a", "^llama$", "-v", "5"], {"GGML_HEXAGON_NHVX": "2", "GGML_HEXAGON_VTCM_SIZE": "3M"}, True, ["hvx 2, hmx 1, vtcm 3 MB"]),
        ("multi-dev", [ops_bin, "support", "-b", "HTP1"], {"GGML_HEXAGON_DEVICES": "HTP0,HTP1"}, False, ["ndev 2", "HTP1"]),
        ("mdev-group", [arch_bin, "-b", "HTP0", "-a", "^llama$"], {"GGML_HEXAGON_DEVICES": "HTP0[0-1]"}, True, ["mdev peers: HTP1:0"]),
        ("no-fusion", [arch_bin, "-b", "HTP0", "-a", "^llama$"], {"GGML_HEXAGON_OPFUSION": "0"}, True, []),
        ("no-lower", [arch_bin, "-b", "HTP0", "-a", "^llama$"], {"GGML_HEXAGON_OPLOWER": "0"}, True, []),
        ("no-repack", [arch_bin, "-b", "HTP0", "-a", "^llama$"], {"GGML_HEXAGON_RT_REPACK": "0"}, True, []),
        ("profile-1", [arch_bin, "-b", "HTP0", "-a", "^llama$", "-v", "5"], {"GGML_HEXAGON_PROFILE": "1"}, True, ["Profiling mode 1"]),
    ]

    for name, cmd, env_ov, allow_rc1, expect_strs in cases:
        rc, out = run_cmd(cmd, env_overrides=env_ov)
        err = check_no_crash(rc, out, allow_rc1=allow_rc1)
        if err:
            return False, f"case '{name}' failed: {err}\n{out[-2000:]}"

        for s in expect_strs:
            if s not in out:
                return False, f"case '{name}' missing expected output '{s}'\n{out[-2000:]}"

        if name == "profile-1":
            for m in RE_PROFILE_OP.finditer(out):
                if m.group(1) != "0" or m.group(2) != "0" or m.group(3) != "0":
                    return False, f"case 'profile-1' saw non-zero profile counters: {m.group(0)}"

        if verbose:
            logger.info(f"  sweep/{name}: ok")

    return True, f"{len(cases)}/{len(cases)} configs passed"


def suite_archs(bin_dir: Path, arch_filter: Optional[str], verbose: bool) -> Tuple[bool, str]:
    arch_bin = str(bin_dir / "test-llama-archs")

    # 1. Run all (or filtered) architectures for crash / wire-format validation
    cmd = [arch_bin, "-b", "HTP0"]
    if arch_filter:
        cmd += ["-a", arch_filter]
    rc, out = run_cmd(cmd, timeout=300)
    err = check_no_crash(rc, out, allow_rc1=True)
    if err:
        return False, f"all-archs run failed: {err}\n{out[-2000:]}"

    m_sum = re.search(r"Summary:\s+(\d+)\s+test\(s\)\s+executed", out)
    if not m_sum or int(m_sum.group(1)) == 0:
        return False, f"no architecture tests executed\n{out[-1000:]}"
    n_executed = int(m_sum.group(1))

    # 2. Verify zero rejected ops across all covered architectures in one pass
    archs_to_check = [a for a in ZERO_REJECT_ARCHS if not arch_filter or re.search(arch_filter, a)]
    if not archs_to_check:
        return True, f"{n_executed} arch configs ran cleanly"

    arch_regex = "^(" + "|".join(re.escape(a) for a in archs_to_check) + ")$"
    rc, out = run_cmd(
        [arch_bin, "-b", "HTP0", "-a", arch_regex, "-v", "5"],
        env_overrides={"GGML_HEXAGON_VERBOSE": "1"},
        timeout=300,
    )
    err = check_no_crash(rc, out, allow_rc1=True)
    if err:
        return False, f"0-reject arch pass failed: {err}\n{out[-2000:]}"

    n_yes = len(RE_SUPPORTS_YES.findall(out))
    n_no = len(RE_SUPPORTS_NO.findall(out))
    if n_yes == 0:
        return False, "0-reject arch pass had 0 supported ops"
    if n_no > 0:
        bad = [line.strip() for line in out.splitlines() if RE_SUPPORTS_NO.search(line)][:5]
        return False, f"{n_no} rejected ops across {len(archs_to_check)} 0-reject archs (expected 0): {bad}"

    if verbose:
        logger.info(f"  0-reject archs ({len(archs_to_check)}): {n_yes} supported, 0 rejected")

    return True, f"{n_executed} arch configs ran cleanly; {len(archs_to_check)} covered archs: {n_yes} supported, 0 rejected"


def suite_fusion(bin_dir: Path, verbose: bool) -> Tuple[bool, str]:
    arch_bin = str(bin_dir / "test-llama-archs")
    cmd = [arch_bin, "-b", "HTP0", "-a", "^llama$", "-v", "5"]

    rc1, out_on = run_cmd(cmd, env_overrides={"GGML_HEXAGON_VERBOSE": "1", "GGML_HEXAGON_OPFUSION": "1"})
    err = check_no_crash(rc1, out_on, allow_rc1=True)
    if err:
        return False, f"OPFUSION=1 failed: {err}"

    rc0, out_off = run_cmd(cmd, env_overrides={"GGML_HEXAGON_VERBOSE": "1", "GGML_HEXAGON_OPFUSION": "0"})
    err = check_no_crash(rc0, out_off, allow_rc1=True)
    if err:
        return False, f"OPFUSION=0 failed: {err}"

    ops_on = sum(int(x) for x in RE_OPQUEUE_PUSH.findall(out_on))
    ops_off = sum(int(x) for x in RE_OPQUEUE_PUSH.findall(out_off))
    if ops_on == 0 or ops_off == 0:
        return False, f"missing opqueue-push stats (on={ops_on}, off={ops_off})"
    if ops_on >= ops_off:
        return False, f"OPFUSION=1 did not reduce serialized ops (on={ops_on} >= off={ops_off})"

    exec_ops = set(RE_EXECUTE_OP.findall(out_on))
    expected_fused = ["RMS_NORM+MUL", "MUL_MAT+ADD", "MUL_MAT_ID_NX"]
    missing = [op for op in expected_fused if op not in exec_ops]
    if missing:
        return False, f"expected fused ops missing with OPFUSION=1: {missing}"

    if verbose:
        logger.info(f"  fusion: ops {ops_off} -> {ops_on}, fused={expected_fused}")
    return True, f"serialized ops {ops_off} -> {ops_on} (-{ops_off - ops_on}), fused ops present"


def suite_ops_fusion(bin_dir: Path, verbose: bool) -> Tuple[bool, str]:
    ops_bin = str(bin_dir / "test-backend-ops")
    op_filter = "RMS_NORM_MUL|NORM_MUL_ADD|ADD_RMS_NORM|MUL_MAT_ADD|MUL_MAT_ID_FUSION|UNARY_SCALE|ADD_UNARY_MUL|FUSION"
    cmd = [ops_bin, "test", "-b", "HTP0", "-o", op_filter]

    rc, out = run_cmd(cmd, env_overrides={"GGML_HEXAGON_VERBOSE": "1"}, timeout=300)
    err = check_no_crash(rc, out, allow_rc1=True)
    if err:
        return False, f"test-backend-ops fusion run failed: {err}\n{out[-2000:]}"

    exec_ops = RE_EXECUTE_OP.findall(out)
    exec_set = set(exec_ops)
    expected_fused = [
        "RMS_NORM+MUL",
        "RMS_NORM+MUL+ADD",
        "MUL_MAT+ADD",
        "MUL_MAT_NX",
        "MUL_MAT_NX_SWIGLU",
        "MUL_MAT_NX_GEGLU",
        "MUL_MAT_ID_NX",
        "ADD_NX",
        "SSM_CONV+CONCAT+SILU",
        "GATED_DELTA_NET+CPY",
        "SCALE+TANH+SCALE",
    ]
    missing = [op for op in expected_fused if op not in exec_set]
    if missing:
        return False, f"expected fused ops missing in test-backend-ops: {missing}"

    if verbose:
        logger.info(f"  ops-fusion: {len(exec_ops)} executed ops, {len(exec_set)} unique opcodes")
    return True, f"{len(exec_ops)} ops executed, all {len(expected_fused)} fusion patterns fired"


def suite_lowering(bin_dir: Path, verbose: bool) -> Tuple[bool, str]:
    arch_bin = str(bin_dir / "test-llama-archs")
    cmd = [arch_bin, "-b", "HTP0", "-a", "^llama$", "-v", "5"]

    rc, out = run_cmd(cmd, env_overrides={"GGML_HEXAGON_VERBOSE": "1", "GGML_HEXAGON_OPLOWER": "1"})
    err = check_no_crash(rc, out, allow_rc1=True)
    if err:
        return False, f"OPLOWER=1 failed: {err}"

    matches = RE_LOWER.findall(out)
    if not matches:
        return False, "no lower oplower=... log lines found"

    total_roots = sum(int(m[1]) for m in matches)
    total_saved = sum(int(m[4]) for m in matches)
    if total_roots == 0 or total_saved == 0:
        return False, f"F16 lowering had no effect (roots={total_roots}, saved={total_saved}B)"

    if verbose:
        logger.info(f"  lowering: {len(matches)} graphs, {total_roots} roots, {total_saved}B saved")
    return True, f"{len(matches)} graphs lowered, {total_roots} roots, {total_saved // 1024} KiB saved"


def suite_cache(bin_dir: Path, verbose: bool) -> Tuple[bool, str]:
    arch_bin = str(bin_dir / "test-llama-archs")
    cmd = [arch_bin, "-b", "HTP0", "-a", "^llama$", "-v", "5"]

    rc, out = run_cmd(cmd, env_overrides={"GGML_HEXAGON_VERBOSE": "1"})
    err = check_no_crash(rc, out, allow_rc1=True)
    if err:
        return False, f"cache check failed: {err}"

    n_computes = len(RE_GRAPH_COMP.findall(out))
    n_lowers = len(RE_LOWER.findall(out))
    cache_hits = n_computes - n_lowers
    if n_computes == 0 or cache_hits <= 0:
        return False, f"no graph cache hits observed (computes={n_computes}, misses={n_lowers})"

    if verbose:
        logger.info(f"  cache: {cache_hits}/{n_computes} graph cache hits")
    return True, f"{cache_hits}/{n_computes} graph cache hits"


def suite_mmap_fail(bin_dir: Path, verbose: bool) -> Tuple[bool, str]:
    # v73 has no DMA64, so every buffer goes to the capped 32-bit window.
    # The cap fits the model weights but not the compute buffers, so the mapping fails inside graph-compute.
    arch_bin = str(bin_dir / "test-llama-archs")
    cmd = [arch_bin, "-b", "HTP0", "-a", "^llama$"]
    env = {"GGML_HEXAGON_ARCH": "v73", "GGML_HEXAGON_STUB_MAX_PINNED": str(12 * 1024 * 1024)}

    rc, out = run_cmd(cmd, env_overrides=env)
    if rc < 0:
        return False, f"terminated by signal {-rc} on a buffer mapping failure\n{out[-2000:]}"
    if "graph-compute failed" not in out:
        return False, f"no mapping failure in graph-compute (rc {rc})\n{out[-2000:]}"

    fatals = check_fatal_output(out)
    if fatals:
        return False, f"fatal log lines ({len(fatals)}): {fatals[0]}"

    if verbose:
        logger.info(out)
    return True, f"mapping failure returned an error (rc {rc})"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="Run host-side stub tests for ggml-hexagon.")
    parser.add_argument("--bin-dir", help="Directory containing built test binaries")
    parser.add_argument(
        "--suite",
        choices=["all", "support", "sweep", "archs", "fusion", "ops-fusion", "lowering", "cache", "mmap-fail"],
        default="all",
        help="Test suite to run (default: all)",
    )
    parser.add_argument("--arch-filter", help="Optional regex filter for the archs suite")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    args = parser.parse_args()

    bin_dir = find_bin_dir(args.bin_dir)
    suites = [
        ("support", lambda: suite_support(bin_dir, args.verbose)),
        ("sweep", lambda: suite_sweep(bin_dir, args.verbose)),
        ("archs", lambda: suite_archs(bin_dir, args.arch_filter, args.verbose)),
        ("fusion", lambda: suite_fusion(bin_dir, args.verbose)),
        ("ops-fusion", lambda: suite_ops_fusion(bin_dir, args.verbose)),
        ("lowering", lambda: suite_lowering(bin_dir, args.verbose)),
        ("cache", lambda: suite_cache(bin_dir, args.verbose)),
        ("mmap-fail", lambda: suite_mmap_fail(bin_dir, args.verbose)),
    ]

    if args.suite != "all":
        suites = [(name, fn) for name, fn in suites if name == args.suite]

    failed = 0
    t_start = time.monotonic()
    for name, fn in suites:
        t0 = time.monotonic()
        ok, detail = fn()
        dt = time.monotonic() - t0
        status = "PASS" if ok else "FAIL"
        logger.info(f"[{status}] {name:<10s} ({dt:5.1f}s) {detail}")
        if not ok:
            failed += 1

    total_dt = time.monotonic() - t_start
    logger.info(f"\nCompleted {len(suites)} suite(s) in {total_dt:.1f}s: {len(suites) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
