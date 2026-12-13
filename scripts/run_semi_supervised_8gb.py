"""One-command runner for Semi-Supervised QLoRA ColQwen2.5 on 8 GB VRAM (RTX 4060 Laptop).

Stages:
  1. `unlabeled`: Stream unlabeled Vietnamese visual-text images D_U + Mild/Severe views
  2. `teacher`:   Offline frozen Teacher clean embeddings + confidence-filtered pseudo-queries
  3. `smoke`:     5-step 8 GB VRAM smoke test verifying peak VRAM < 7 GB
  4. `ablation`:  Train journal ablation suite (sup_only, cons_only, pseudo_only, full)
  5. `eval`:      Evaluate trained adapters on held-out ViScanRAG Test split

Usage:
    python scripts/run_semi_supervised_8gb.py --stage unlabeled --max-images 1000
    python scripts/run_semi_supervised_8gb.py --stage teacher --max-images 1000
    python scripts/run_semi_supervised_8gb.py --stage smoke
    python scripts/run_semi_supervised_8gb.py --stage ablation --unlabeled-size 1000 --epochs 2
    python scripts/run_semi_supervised_8gb.py --stage eval
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CFG = "configs/experiment.yaml"


def run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    if dry_run:
        return
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"[OK] Finished in {(time.perf_counter() - t0) / 60.0:.2f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="8 GB VRAM Semi-Supervised QLoRA Runner (Branch: extend)")
    parser.add_argument("--stage", choices=["unlabeled", "teacher", "smoke", "ablation", "eval"], required=True)
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--unlabeled-size", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--sources", nargs="+", default=["viinfographic_train"])
    parser.add_argument("--modes", nargs="+", default=["sup_only", "cons_only", "pseudo_only", "full"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.stage == "unlabeled":
        run_cmd(
            [
                PY, "-m", "src.semi_supervised.build_unlabeled_pool",
                "--config", CFG,
                "--sources", *args.sources,
                "--max-images", str(args.max_images),
            ],
            args.dry_run,
        )
    elif args.stage == "teacher":
        run_cmd(
            [
                PY, "-m", "src.semi_supervised.extract_teacher_and_pseudo",
                "--config", CFG,
                "--max-images", str(args.max_images),
                "--max-side", "512",
            ],
            args.dry_run,
        )
    elif args.stage == "smoke":
        run_cmd([PY, "-m", "tests.test_semi_supervised_losses"], args.dry_run)
        run_cmd(
            [
                PY, "-m", "src.semi_supervised.train_qlora_colqwen",
                "--config", CFG,
                "--mode", "full",
                "--unlabeled-size", str(min(64, args.unlabeled_size)),
                "--epochs", "1",
                "--grad-accum", "4",
                "--max-steps", "5",
                "--run-name", "smoke_vram_check",
            ],
            args.dry_run,
        )
    elif args.stage == "ablation":
        for mode in args.modes:
            u_sz = 0 if mode == "sup_only" else args.unlabeled_size
            run_name = f"colqwen25_{mode}_u{u_sz}_s42"
            run_cmd(
                [
                    PY, "-m", "src.semi_supervised.train_qlora_colqwen",
                    "--config", CFG,
                    "--mode", mode,
                    "--unlabeled-size", str(u_sz),
                    "--epochs", str(args.epochs),
                    "--grad-accum", "8",
                    "--max-side", "512",
                    "--run-name", run_name,
                ],
                args.dry_run,
            )
    elif args.stage == "eval":
        for mode in args.modes:
            u_sz = 0 if mode == "sup_only" else args.unlabeled_size
            run_name = f"colqwen25_{mode}_u{u_sz}_s42"
            adapter_dir = f"artifacts_cache/semi_sup/checkpoints/{run_name}"
            run_cmd(
                [
                    PY, "-m", "src.semi_supervised.eval_adapted_colqwen",
                    "--config", CFG,
                    "--adapter", adapter_dir,
                    "--tag", f"p3_{mode}_u{u_sz}",
                    "--overwrite",
                ],
                args.dry_run,
            )


if __name__ == "__main__":
    main()
