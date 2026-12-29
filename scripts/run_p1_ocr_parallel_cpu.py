"""Multi-process CPU runner for P1 PaddleOCR (low-priority, capped threads per worker).

Writes exact cache files under `artifacts_cache/ocr_p1/{level}/{image_id}.json` so
`python -m src.pipelines.p1_paddleocr` immediately reuses all cached transcripts and
runs BGE-M3 retrieval in ~30 seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _worker_shard(args_tuple: tuple[int, list[dict[str, Any]], str, str, str]) -> tuple[int, int]:
    import gc
    shard_id, rows, pages_dir_str, cache_dir_str, level = args_tuple
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    try:
        import psutil
        psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass

    from src.pipelines.common import resolve_image_path
    from src.pipelines.p1_paddleocr import PaddleOCRWrapper

    pages_dir = Path(pages_dir_str)
    level_cache = Path(cache_dir_str) / "ocr_p1" / level
    level_cache.mkdir(parents=True, exist_ok=True)

    engines: dict[str, PaddleOCRWrapper] = {}
    done = 0
    for row in rows:
        iid = row["image_id"]
        cache_file = level_cache / f"{iid}.json"
        if cache_file.exists():
            done += 1
            continue
        lang = "en" if str(row.get("language", "vi")).lower() == "en" else "vi"
        if lang not in engines:
            engines[lang] = PaddleOCRWrapper(lang=lang, use_gpu=False)
        img_path = resolve_image_path(row, pages_dir, level)
        t0 = time.perf_counter()
        try:
            text = engines[lang].read_image(img_path)
        except Exception as exc:
            print(f"[W{shard_id}] WARN failed on {iid}: {exc}", flush=True)
            text = ""
        elapsed = time.perf_counter() - t0
        tmp = level_cache / f"{iid}.json.tmp.{shard_id}"
        tmp.write_text(
            json.dumps(
                {
                    "image_id": iid,
                    "level": level,
                    "language": lang,
                    "text": text,
                    "elapsed_sec": round(elapsed, 4),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, cache_file)
        done += 1
        if done % 20 == 0:
            gc.collect()
        if done % 25 == 0:
            print(f"[P1-{level} W{shard_id}] {done}/{len(rows)} ({elapsed:.1f}s/img)", flush=True)
    return shard_id, done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--levels", nargs="+", default=["clean", "mild", "severe"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    from src.pipelines.common import load_config, load_corpus

    cfg = load_config(args.config)
    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    pages_dir = str(Path(cfg["paths"]["pages_dir"]))
    cache_dir = str(Path(cfg["paths"]["cache_dir"]))

    for level in args.levels:
        level_cache = Path(cache_dir) / "ocr_p1" / level
        level_cache.mkdir(parents=True, exist_ok=True)
        pending = [r for r in corpus_rows if not (level_cache / f"{r['image_id']}.json").exists()]
        if not pending:
            print(f"[P1-{level}] All {len(corpus_rows)} images already cached!", flush=True)
            continue
        print(f"[P1-{level}] Processing {len(pending)} pending images across {args.workers} low-priority CPU workers...", flush=True)
        shards = [pending[i :: args.workers] for i in range(args.workers)]
        tasks = [(i, sh, pages_dir, cache_dir, level) for i, sh in enumerate(shards) if sh]
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for sid, cnt in ex.map(_worker_shard, tasks):
                print(f"[P1-{level} W{sid}] Completed {cnt} images.", flush=True)


if __name__ == "__main__":
    main()
