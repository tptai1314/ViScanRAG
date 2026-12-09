"""One-command staged runner for ViScanRAG Package B (v2.0-Compact) on a 12GB VRAM laptop.

Package B profile (~6-8h total runtime on RTX 12GB, fully resumable via per-image/query caches):
  - Scale: 300 images / 150 QA per domain (4 domains = 1,200 imgs, 600 QA; Dev 30% / Test 70%)
           + optional real-world MC-OCR 2021 (~100 imgs)
  - 12GB VRAM safe defaults:
      * P2b Qwen2.5-VL OCR: batched (4), max_side=768, max_new_tokens=384, SDPA, auto VRAM cleanup
      * P3 ColQwen2.5-v0.2: batch_size=1 (both main & FP16 quantization audit)
      * Open VLM Generator: 4 core branches (p1, p2b, p3, p4_adaptive), max_output_tokens=64
      * Gemini Cross-Family Judge: 5 concurrent workers
  - Multi-seed efficiency:
      * Primary seed (42): full P1, P2a, P2b, P3, B0, P4 Fusion, Open QA + Gemini Judge
      * Extra seeds (102, 202): fast P1 + P3 + P4 for mean +/- std degradation error bars

Usage (run all, or split across evenings with --stage):
    python scripts/run_package_b_12gb.py --stage data
    python scripts/run_package_b_12gb.py --stage smoke
    python scripts/run_package_b_12gb.py --stage retrieval
    python scripts/run_package_b_12gb.py --stage extra-seeds
    python scripts/run_package_b_12gb.py --stage fusion
    python scripts/run_package_b_12gb.py --stage qa
    python scripts/run_package_b_12gb.py --stage judge
    python scripts/run_package_b_12gb.py --stage analysis
    python scripts/run_package_b_12gb.py --stage all
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CFG = "configs/experiment.yaml"


def _load_dotenv(env_path: Path) -> None:
    """Populate os.environ from .env (without overwriting existing env vars)."""
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def _wait_for_pid(pid: int) -> None:
    """Block efficiently until an existing PID terminates (Windows-native)."""
    print(f"[WAIT] Waiting for existing process PID {pid} to finish before continuing...", flush=True)
    if os.name == "nt":
        import ctypes

        SYNCHRONIZE = 0x00100000
        INFINITE = 0xFFFFFFFF
        handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if handle:
            try:
                ctypes.windll.kernel32.WaitForSingleObject(handle, INFINITE)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
            print(f"[WAIT] PID {pid} has finished.", flush=True)
            return
    # Fallback poll if PID already exited or non-Windows
    while True:
        try:
            os.kill(pid, 0)
        except OSError:
            break
        time.sleep(15)
    print(f"[WAIT] PID {pid} has finished.", flush=True)


def _is_retrieval_complete() -> bool:
    required = [
        ROOT / "artifacts_cache" / "rankings_p1_severe.jsonl",
        ROOT / "artifacts_cache" / "rankings_p2_severe.jsonl",
        ROOT / "artifacts_cache" / "rankings_p2b_severe.jsonl",
        ROOT / "artifacts_cache" / "rankings_p3_severe.jsonl",
        ROOT / "results" / "ablation_bm25_diacritics_p1.csv",
        ROOT / "results" / "ablation_bm25_diacritics_p2b.csv",
    ]
    return all(p.exists() and p.stat().st_size > 0 for p in required)


def run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    printable = " ".join(cmd)
    print(f"\n>>> {printable}")
    if dry_run:
        return
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    dt = time.perf_counter() - t0
    print(f"[OK] Finished in {dt / 60.0:.2f} min")


def stage_data(dry_run: bool) -> None:
    run_cmd([PY, "-m", "src.data.download_external", "--datasets", "vidore_infovqa"], dry_run)
    run_cmd([PY, "-m", "src.data.build_public_benchmark", "--config", CFG], dry_run)
    run_cmd([PY, "-m", "src.data.degrade", "--config", CFG], dry_run)


def stage_smoke(dry_run: bool) -> None:
    """20-image real GPU smoke test (~5 min) to verify 12GB VRAM headroom & measure speed."""
    run_cmd([PY, "-m", "tests.test_end_to_end_mock"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p1_paddleocr", "--config", CFG, "--levels", "clean", "--limit", "20", "--use-gpu", "--ocr-only"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p1_paddleocr", "--config", CFG, "--levels", "clean", "--limit", "20", "--device", "cuda"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p2_docling", "--config", CFG, "--levels", "clean", "--limit", "20", "--device", "cuda"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p2b_vlm_ocr", "--config", CFG, "--levels", "clean", "--limit", "20", "--device", "cuda"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p3_colqwen2", "--config", CFG, "--levels", "clean", "--limit", "20", "--batch-size", "1"], dry_run)


def stage_retrieval(dry_run: bool, skip_quant_audit: bool = False) -> None:
    """Full primary-seed retrieval (clean/mild/severe) across P1, P2a, P2b, P3 + BM25/NoDiacritics."""
    # Split P1 into GPU OCR process (Paddle cu129) then GPU BGE-M3 process (PyTorch cu128)
    # to avoid Windows CUDA DLL conflicts while getting full GPU acceleration for both.
    run_cmd([PY, "-m", "src.pipelines.p1_paddleocr", "--config", CFG, "--levels", "clean", "mild", "severe", "--use-gpu", "--ocr-only"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p1_paddleocr", "--config", CFG, "--levels", "clean", "mild", "severe", "--device", "cuda", "--batch-size", "16"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p2_docling", "--config", CFG, "--levels", "clean", "mild", "severe", "--device", "cuda", "--batch-size", "16"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p2b_vlm_ocr", "--config", CFG, "--levels", "clean", "mild", "severe", "--device", "cuda", "--batch-size", "16"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p3_colqwen2", "--config", CFG, "--levels", "clean", "mild", "severe", "--batch-size", "1", "--query-batch-size", "8"], dry_run)
    if not skip_quant_audit:
        run_cmd([PY, "-m", "src.pipelines.p3_colqwen2", "--config", CFG, "--quant-audit-n", "100"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.b0_bm25_and_ablations", "--config", CFG, "--source", "p1", "--device", "cuda"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.b0_bm25_and_ablations", "--config", CFG, "--source", "p2b", "--device", "cuda"], dry_run)


def stage_extra_seeds(dry_run: bool) -> None:
    """Run extra degradation seeds (102, 202) on fast P1 + P3 branches for mean +/- std reporting."""
    extra_lvls = ["mild_s102", "severe_s102", "mild_s202", "severe_s202"]
    run_cmd([PY, "-m", "src.pipelines.p1_paddleocr", "--config", CFG, "--levels", *extra_lvls, "--use-gpu", "--ocr-only"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p1_paddleocr", "--config", CFG, "--levels", *extra_lvls, "--device", "cuda", "--batch-size", "16"], dry_run)
    run_cmd([PY, "-m", "src.pipelines.p3_colqwen2", "--config", CFG, "--levels", *extra_lvls, "--batch-size", "1", "--query-batch-size", "8"], dry_run)


def stage_fusion(dry_run: bool) -> None:
    """Leak-free Dev (30%) -> Test (70%) Fusion Suite (fusing strong P2b + P3)."""
    run_cmd([PY, "-m", "src.pipelines.p4_hybrid_rrf", "--config", CFG, "--ocr-branch", "p2b", "--levels", "clean", "mild", "severe"], dry_run)


def stage_qa(dry_run: bool) -> None:
    """Open-source Qwen2.5-VL-3B Generator on 5 core branches (native + severe image-context check)."""
    run_cmd(
        [
            PY, "-m", "src.generation.open_vlm_generator",
            "--config", CFG,
            "--pipelines", "p1", "p2b", "p3", "combsum_zscore", "p4_adaptive",
            "--levels", "clean", "mild", "severe",
            "--context-mode", "native",
        ],
        dry_run,
    )
    # Image-context ablation on severe level only (isolates retrieval quality vs. OCR error propagation)
    run_cmd(
        [
            PY, "-m", "src.generation.open_vlm_generator",
            "--config", CFG,
            "--pipelines", "p1", "p2b", "p3", "combsum_zscore", "p4_adaptive",
            "--levels", "severe",
            "--context-mode", "image",
        ],
        dry_run,
    )


def stage_judge(
    dry_run: bool,
    workers: int = 5,
    languages: list[str] | None = None,
    rpm: float | None = None,
) -> None:
    """Cross-family LLM-as-a-Judge (Gemini grading Qwen2.5-VL outputs concurrently)."""
    if not dry_run and not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Set it before running --stage judge "
            "(PowerShell: $env:GEMINI_API_KEY='your_key' | Bash: export GEMINI_API_KEY='your_key')."
        )
    cmd = [
        PY, "-m", "src.generation.gemini_generator",
        "--config", CFG,
        "--judge-open-outputs",
        "--workers", str(workers),
    ]
    if languages:
        cmd.extend(["--languages", *languages])
    if rpm:
        cmd.extend(["--rpm", str(rpm)])
    run_cmd(cmd, dry_run)


def stage_analysis(dry_run: bool) -> None:
    """Statistical tests (Holm-Bonferroni, 95% CI, interaction), 300 DPI figures & LaTeX tables."""
    run_cmd([PY, "-m", "src.eval.analyze_results", "--config", CFG, "--levels", "clean", "mild", "severe", "--split", "test"], dry_run)
    run_cmd([PY, "-m", "src.eval.plot_paper_figures", "--results-dir", "results", "--out-dir", "results/figures"], dry_run)
    run_cmd([PY, "-m", "src.eval.plot_architecture_and_cases", "--config", CFG], dry_run)
    run_cmd([PY, "-m", "src.eval.export_latex_tables", "--results-dir", "results", "--out-dir", "paper/tables"], dry_run)


def main() -> None:
    _load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="ViScanRAG Package B (12GB VRAM) Staged Runner")
    parser.add_argument(
        "--stage",
        choices=["data", "smoke", "retrieval", "extra-seeds", "fusion", "qa", "judge", "analysis", "full", "all"],
        required=True,
    )
    parser.add_argument("--workers", type=int, default=5, help="Concurrent workers for Gemini Judge.")
    parser.add_argument("--judge-languages", nargs="+", default=None, help="Optional language filter for --stage judge (e.g. vi).")
    parser.add_argument("--judge-rpm", type=float, default=None, help="Optional RPM cap for --stage judge (e.g. 14 for Free Tier).")
    parser.add_argument("--skip-quant-audit", action="store_true", help="Skip FP16 vs 4-bit audit in retrieval stage.")
    parser.add_argument("--wait-pid", type=int, default=None, help="Optional PID to wait for before starting.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    if args.wait_pid and not args.dry_run:
        _wait_for_pid(args.wait_pid)

    t_all = time.perf_counter()
    if args.stage == "data":
        stage_data(args.dry_run)
    elif args.stage == "smoke":
        stage_smoke(args.dry_run)
    elif args.stage == "retrieval":
        stage_retrieval(args.dry_run, skip_quant_audit=args.skip_quant_audit)
    elif args.stage == "extra-seeds":
        stage_extra_seeds(args.dry_run)
    elif args.stage == "fusion":
        stage_fusion(args.dry_run)
    elif args.stage == "qa":
        stage_qa(args.dry_run)
    elif args.stage == "judge":
        stage_judge(args.dry_run, workers=args.workers, languages=args.judge_languages, rpm=args.judge_rpm)
    elif args.stage == "analysis":
        stage_analysis(args.dry_run)
    elif args.stage == "full":
        if args.wait_pid and _is_retrieval_complete() and not args.dry_run:
            print("[SKIP] Retrieval stage already completed by waited PID; proceeding to extra-seeds.", flush=True)
        else:
            stage_retrieval(args.dry_run, skip_quant_audit=args.skip_quant_audit)
        stage_extra_seeds(args.dry_run)
        stage_fusion(args.dry_run)
        stage_qa(args.dry_run)
        if os.environ.get("GEMINI_API_KEY") or args.dry_run:
            stage_judge(args.dry_run, workers=args.workers)
        else:
            print("[SKIP] GEMINI_API_KEY not set; skipping --stage judge (run it later when ready).")
        stage_analysis(args.dry_run)
    elif args.stage == "all":
        stage_data(args.dry_run)
        stage_smoke(args.dry_run)
        stage_retrieval(args.dry_run, skip_quant_audit=args.skip_quant_audit)
        stage_extra_seeds(args.dry_run)
        stage_fusion(args.dry_run)
        stage_qa(args.dry_run)
        if os.environ.get("GEMINI_API_KEY") or args.dry_run:
            stage_judge(args.dry_run, workers=args.workers)
        else:
            print("[SKIP] GEMINI_API_KEY not set; skipping --stage judge (run it later when ready).")
        stage_analysis(args.dry_run)

    print(f"\n[ALL DONE] Stage '{args.stage}' completed in {(time.perf_counter() - t_all) / 60.0:.2f} min.")


if __name__ == "__main__":
    main()
