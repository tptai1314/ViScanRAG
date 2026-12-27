"""Offline Frozen Teacher Extraction & Confidence-Filtered Pseudo-Query Mining (8 GB VRAM safe).

Never loads Teacher and Student simultaneously:
  Stage A: Encode all clean unlabeled images `I_clean` in `D_U` with frozen 4-bit
           `vidore/colqwen2.5-v0.2` (max_side=512) -> `teacher_clean_embs.pt`.
  Stage B: Generate 1 self-contained Vietnamese retrieval pseudo-query per `I_clean`
           with 4-bit `Qwen/Qwen2.5-VL-3B-Instruct` -> `pseudo_queries_raw.jsonl`.
  Stage C: Score every pseudo-query against the cached Teacher `I_clean` bank via
           exact MaxSim, retain only high-confidence self-retrieval matches
           (rank == 1 and margin >= min_margin), and mine Top-K hard negatives ->
           `pseudo_queries_filtered.jsonl`.

Usage:
    python -m src.semi_supervised.extract_teacher_and_pseudo --config configs/experiment.yaml --max-images 1000
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

from src.pipelines.common import load_config, load_corpus, load_qa, resolve_image_path
from src.pipelines.p2b_vlm_ocr import load_qwen25_vl
from src.pipelines.p3_colqwen2 import load_colqwen

PSEUDO_QUERY_PROMPT = (
    "Hãy tạo ĐÚNG MỘT câu hỏi truy vấn ngắn gọn bằng tiếng Việt (10 đến 25 từ) "
    "dựa trên thông tin văn bản, con số, tiêu đề hoặc tên riêng cụ thể nhìn thấy trong ảnh này. "
    "Câu hỏi phải tự đầy đủ ngữ cảnh để tìm đúng trang ảnh này trong kho lớn; "
    "KHÔNG dùng các cụm chỉ xuất như 'ảnh này', 'hình này', 'trang này', 'cuốn sách này'. "
    "Chỉ xuất duy nhất câu hỏi, không giải thích."
)

BANNED_DEICTIC = ("ảnh này", "hình này", "trang này", "bức ảnh", "bức hình", "tấm hình")


def resize_pil_max_side(img_path: Path, max_side: int = 512) -> Image.Image:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        if max_side > 0:
            w, h = rgb.size
            scale = min(1.0, float(max_side) / max(1, max(w, h)))
            if scale < 1.0:
                rgb = rgb.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.BICUBIC,
                )
        return rgb


def load_unlabeled_manifest(manifest_path: Path, max_images: int | None = None) -> list[dict[str, str]]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:max_images] if max_images else rows


def _free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def extract_teacher_embeddings(
    model_name: str,
    rows: list[dict[str, str]],
    out_pt: Path,
    max_side: int = 512,
    load_in_4bit: bool = True,
) -> dict[str, Any]:
    """Encode clean unlabeled images with frozen ColQwen2.5 and store FP16 patch tensors on disk (resumable)."""
    import torch

    existing_map: dict[str, torch.Tensor] = {}
    if out_pt.exists():
        old_payload = torch.load(out_pt, map_location="cpu", weights_only=False)
        for iid, emb in zip(old_payload.get("image_ids", []), old_payload.get("embeddings", [])):
            existing_map[iid] = emb
        if all(r["image_id"] in existing_map for r in rows):
            print(f"[SKIP] Cached teacher embeddings cover all {len(rows)} imgs: {out_pt}")
            return {
                "image_ids": [r["image_id"] for r in rows],
                "embeddings": [existing_map[r["image_id"]] for r in rows],
                "max_side": max_side,
                "model": model_name,
            }
        print(f"[RESUME] Loaded {len(existing_map)} cached teacher embeddings; encoding missing rows up to {len(rows)}.")

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    todo_rows = [r for r in rows if r["image_id"] not in existing_map]
    model, processor = load_colqwen(model_name, load_in_4bit=load_in_4bit)

    newly_done = 0
    for r in tqdm(todo_rows, desc="Stage A: Frozen Teacher ColQwen2.5 [clean]"):
        pil_im = resize_pil_max_side(Path(r["clean_path"]), max_side=max_side)
        inputs = processor.process_images([pil_im]).to(model.device)
        with torch.no_grad():
            out = model(**inputs)
        # Ensure L2-normalized FP16 on CPU
        vec = torch.nn.functional.normalize(out[0].float(), p=2, dim=-1).to(dtype=torch.float16, device="cpu")
        existing_map[r["image_id"]] = vec
        newly_done += 1
        del inputs, out
        if newly_done % 500 == 0:
            partial_ids = [x["image_id"] for x in rows if x["image_id"] in existing_map]
            partial_embs = [existing_map[iid] for iid in partial_ids]
            torch.save(
                {"image_ids": partial_ids, "embeddings": partial_embs, "max_side": max_side, "model": model_name},
                out_pt,
            )

    image_ids = [r["image_id"] for r in rows if r["image_id"] in existing_map]
    embs = [existing_map[iid] for iid in image_ids]
    payload = {"image_ids": image_ids, "embeddings": embs, "max_side": max_side, "model": model_name}
    torch.save(payload, out_pt)
    print(f"[DONE] Saved {len(image_ids)} teacher clean embeddings -> {out_pt}")

    del model, processor
    _free_gpu()
    return payload


def generate_pseudo_queries(
    vlm_model_name: str,
    rows: list[dict[str, str]],
    out_jsonl: Path,
    max_side: int = 640,
    max_new_tokens: int = 48,
    load_in_4bit: bool = True,
) -> list[dict[str, Any]]:
    """Generate 1 self-contained Vietnamese retrieval pseudo-query per clean unlabeled image."""
    import torch

    existing: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["image_id"]] = rec

    todo = [r for r in rows if r["image_id"] not in existing]
    if not todo:
        print(f"[SKIP] All {len(rows)} pseudo-queries already cached in {out_jsonl}")
        return [existing[r["image_id"]] for r in rows if r["image_id"] in existing]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    model, processor = load_qwen25_vl(vlm_model_name, load_in_4bit=load_in_4bit)

    with open(out_jsonl, "a", encoding="utf-8") as fout:
        for r in tqdm(todo, desc="Stage B: Qwen2.5-VL Pseudo-Query Gen"):
            pil_im = resize_pil_max_side(Path(r["clean_path"]), max_side=max_side)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_im},
                        {"type": "text", "text": PSEUDO_QUERY_PROMPT},
                    ],
                }
            ]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=[pil_im], padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
            q_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
            q_text = " ".join(q_text.splitlines()).strip().strip('"').strip("'")
            del inputs, gen_ids

            rec = {
                "image_id": r["image_id"],
                "source": r["source"],
                "pseudo_query": q_text,
            }
            existing[r["image_id"]] = rec
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    del model, processor
    _free_gpu()
    return [existing[r["image_id"]] for r in rows if r["image_id"] in existing]


def _maxsim_batch_against_bank(
    q_embs: list[Any],
    doc_embs: list[Any],
    device: str = "cuda",
    doc_chunk: int = 128,
) -> Any:
    """Compute exact MaxSim score matrix (num_queries, num_docs) in VRAM-safe chunks."""
    import torch

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    nq, nd = len(q_embs), len(doc_embs)
    scores = torch.empty((nq, nd), dtype=torch.float32)

    q_gpu = [q.to(dev, dtype=torch.float16) for q in q_embs]
    for start in range(0, nd, doc_chunk):
        end = min(nd, start + doc_chunk)
        d_chunk = [d.to(dev, dtype=torch.float16) for d in doc_embs[start:end]]
        for qi, qv in enumerate(q_gpu):
            for offset, dv in enumerate(d_chunk):
                # qv: (Lq, D), dv: (Ld, D) -> MaxSim = sum_t max_p (qv_t . dv_p)
                sim = torch.matmul(qv, dv.T)
                scores[qi, start + offset] = sim.max(dim=-1).values.sum().item()
        del d_chunk
    del q_gpu
    return scores


def filter_pseudo_queries_and_mine_negatives(
    model_name: str,
    teacher_payload: dict[str, Any],
    raw_pseudo_records: list[dict[str, Any]],
    out_filtered_jsonl: Path,
    min_margin: float = 0.5,
    top_k_negatives: int = 16,
    load_in_4bit: bool = True,
) -> list[dict[str, Any]]:
    """Keep only high-confidence self-retrieved pseudo-queries (Rank 1 + margin) and mine hard negatives."""
    import torch

    id_to_idx = {iid: idx for idx, iid in enumerate(teacher_payload["image_ids"])}
    doc_embs = teacher_payload["embeddings"]

    valid_recs = []
    for rec in raw_pseudo_records:
        q = rec.get("pseudo_query", "").strip()
        ql = q.lower()
        if len(q) < 16 or any(b in ql for b in BANNED_DEICTIC):
            continue
        if rec["image_id"] in id_to_idx:
            valid_recs.append(rec)

    if not valid_recs:
        print("[WARN] No valid pseudo-queries found to filter.")
        return []

    model, processor = load_colqwen(model_name, load_in_4bit=load_in_4bit)
    q_embs: list[torch.Tensor] = []
    for start in tqdm(range(0, len(valid_recs), 8), desc="Stage C: Encode Pseudo-Queries"):
        batch_q = [r["pseudo_query"] for r in valid_recs[start : start + 8]]
        inputs = processor.process_queries(batch_q).to(model.device)
        with torch.no_grad():
            out = model(**inputs)
        for vec in out:
            q_embs.append(torch.nn.functional.normalize(vec.float(), p=2, dim=-1).to(dtype=torch.float16, device="cpu"))
        del inputs, out

    del model, processor
    _free_gpu()

    print(f"[INFO] Scoring {len(valid_recs)} pseudo-queries against {len(doc_embs)} teacher clean pages...")
    score_mat = _maxsim_batch_against_bank(q_embs, doc_embs)

    kept: list[dict[str, Any]] = []
    for qi, rec in enumerate(valid_recs):
        gold_idx = id_to_idx[rec["image_id"]]
        row_scores = score_mat[qi]
        order = torch.argsort(row_scores, descending=True).tolist()
        rank = order.index(gold_idx) + 1
        gold_sc = float(row_scores[gold_idx].item())
        best_neg_idx = order[1] if order[0] == gold_idx else order[0]
        best_neg_sc = float(row_scores[best_neg_idx].item())
        margin = gold_sc - best_neg_sc

        if rank == 1 and margin >= min_margin:
            hard_negs = [teacher_payload["image_ids"][j] for j in order if j != gold_idx][:top_k_negatives]
            kept.append(
                {
                    "image_id": rec["image_id"],
                    "source": rec["source"],
                    "pseudo_query": rec["pseudo_query"],
                    "teacher_rank": rank,
                    "teacher_score": round(gold_sc, 4),
                    "teacher_margin": round(margin, 4),
                    "hard_negative_ids": hard_negs,
                }
            )

    out_filtered_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_filtered_jsonl, "w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    keep_pct = 100.0 * len(kept) / max(1, len(valid_recs))
    print(
        f"[DONE] Confidence filter kept {len(kept)}/{len(valid_recs)} ({keep_pct:.1f}%) "
        f"pseudo-queries (Rank 1 & margin >= {min_margin}) -> {out_filtered_jsonl}"
    )
    return kept


def mine_dev_hard_negatives(
    cfg: dict[str, Any],
    model_name: str,
    out_dir: Path,
    max_side: int = 512,
    top_k_negatives: int = 16,
    load_in_4bit: bool = True,
) -> None:
    """Optional: encode labeled VI Dev clean pages & mine hard negatives for L_sup."""
    import torch

    pages_dir = Path(cfg["paths"]["pages_dir"])
    if not (pages_dir / "clean").exists():
        print("[INFO] `data/pages/clean` not present locally; skipping labeled Dev bank pre-extraction.")
        return

    out_pt = out_dir / "teacher_dev_clean_embs.pt"
    out_json = out_dir / "dev_hard_negatives.json"
    if out_pt.exists() and out_json.exists():
        print(f"[SKIP] Cached Dev teacher bank & hard negatives exist under {out_dir}")
        return

    corpus_rows = [r for r in load_corpus(cfg["paths"]["corpus_file"]) if r["language"] == "vi"]
    dev_qa = [q for q in load_qa(cfg["paths"]["qa_file"]) if q["language"] == "vi" and q.get("split") == "dev"]
    if not corpus_rows or not dev_qa:
        return

    model, processor = load_colqwen(model_name, load_in_4bit=load_in_4bit)
    image_ids: list[str] = []
    doc_embs: list[torch.Tensor] = []
    for row in tqdm(corpus_rows, desc="Stage D: Encode VI Benchmark Clean Bank (for Dev L_sup)"):
        p = resolve_image_path(row, pages_dir, "clean")
        if not p.exists():
            continue
        pil_im = resize_pil_max_side(p, max_side=max_side)
        inputs = processor.process_images([pil_im]).to(model.device)
        with torch.no_grad():
            out = model(**inputs)
        vec = torch.nn.functional.normalize(out[0].float(), p=2, dim=-1).to(dtype=torch.float16, device="cpu")
        image_ids.append(row["image_id"])
        doc_embs.append(vec)
        del inputs, out

    q_embs: list[torch.Tensor] = []
    for start in range(0, len(dev_qa), 8):
        batch_q = [q["question"] for q in dev_qa[start : start + 8]]
        inputs = processor.process_queries(batch_q).to(model.device)
        with torch.no_grad():
            out = model(**inputs)
        for vec in out:
            q_embs.append(torch.nn.functional.normalize(vec.float(), p=2, dim=-1).to(dtype=torch.float16, device="cpu"))
        del inputs, out

    del model, processor
    _free_gpu()

    torch.save({"image_ids": image_ids, "embeddings": doc_embs, "max_side": max_side}, out_pt)

    score_mat = _maxsim_batch_against_bank(q_embs, doc_embs)
    hard_negs_by_qid: dict[str, list[str]] = {}
    for qi, q in enumerate(dev_qa):
        gold_set = set(q["evidence_images"])
        order = torch.argsort(score_mat[qi], descending=True).tolist()
        negs = [image_ids[j] for j in order if image_ids[j] not in gold_set][:top_k_negatives]
        hard_negs_by_qid[q["qid"]] = negs

    out_json.write_text(json.dumps(hard_negs_by_qid, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Dev teacher bank & hard negatives for {len(hard_negs_by_qid)} VI Dev queries.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Teacher extraction & pseudo-query mining.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--manifest", default="data/unlabeled_vi/unlabeled_manifest.csv")
    parser.add_argument("--out-dir", default="artifacts_cache/semi_sup")
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--min-margin", type=float, default=0.5)
    parser.add_argument("--top-k-negatives", type=int, default=16)
    parser.add_argument("--skip-pseudo", action="store_true", help="Only extract teacher clean embeddings (for cons_only).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    colqwen_name = cfg["retrieval"]["colqwen_model"]
    vlm_name = cfg["retrieval"]["vlm_ocr_model"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_unlabeled_manifest(Path(args.manifest), max_images=args.max_images)
    teacher_payload = extract_teacher_embeddings(
        colqwen_name, rows, out_dir / "teacher_clean_embs.pt", max_side=args.max_side
    )
    if not args.skip_pseudo:
        raw_pseudo = generate_pseudo_queries(
            vlm_name, rows, out_dir / "pseudo_queries_raw.jsonl", max_side=640
        )
        filter_pseudo_queries_and_mine_negatives(
            colqwen_name,
            teacher_payload,
            raw_pseudo,
            out_dir / "pseudo_queries_filtered.jsonl",
            min_margin=args.min_margin,
            top_k_negatives=args.top_k_negatives,
        )
    mine_dev_hard_negatives(cfg, colqwen_name, out_dir, max_side=args.max_side, top_k_negatives=args.top_k_negatives)


if __name__ == "__main__":
    main()
