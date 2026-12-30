"""Q1 Component: Second Late-Interaction Backbone Generalization (ColSmol-500M / ColIdefics3).

Runs Zero-Shot, Offline Teacher Cache (u=1,000 stratified in-domain VI), sup_only (u=0),
and AnchorPatch (cons_only, u=1,000, lambda_q=1.0) on vidore/colSmol-500M (bf16, ~1 GB VRAM)
to prove AnchorPatch generalizes across distinct VLM retriever architectures.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from colpali_engine.models import ColIdefics3, ColIdefics3Processor
from peft import LoraConfig, PeftModel, get_peft_model

from src.eval.retrieval_metrics import evaluate_rankings, paired_bootstrap_pvalue
from src.pipelines.common import (
    load_config,
    load_corpus,
    load_qa,
    load_rankings,
    resolve_image_path,
    save_rankings,
)
from src.semi_supervised.train_qlora_colqwen import (
    load_unlabeled_view_pil,
    bidirectional_patch_maxsim_loss,
    maxsim_infonce_loss,
    query_consistency_loss,
)


def _cap_pil(im: Image.Image, max_side: int) -> Image.Image:
    w, h = im.size
    scale = min(1.0, float(max_side) / max(1, max(w, h)))
    if scale < 1.0:
        return im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
    return im


def _maxsim_score(q_emb: torch.Tensor, d_emb: torch.Tensor) -> float:
    # q_emb: [Lq, D], d_emb: [Ld, D], both normalized
    sim = q_emb @ d_emb.T
    return float(sim.max(dim=-1).values.sum())


def load_colsmol_processor(model_name: str) -> Any:
    from huggingface_hub import snapshot_download

    try:
        return ColIdefics3Processor.from_pretrained(model_name)
    except TypeError:
        local_dir = snapshot_download(
            model_name, ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.jinja"]
        )
        return ColIdefics3Processor.from_pretrained(local_dir)


def load_colsmol(model_name: str, adapter_dir: Path | None = None, trainable: bool = False) -> tuple[Any, Any]:
    proc = load_colsmol_processor(model_name)
    model = ColIdefics3.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="cuda:0")
    if adapter_dir is not None and (adapter_dir / "adapter_config.json").exists():
        if hasattr(model, "peft_config"):
            model.load_adapter(str(adapter_dir), adapter_name="anchorpatch")
            model.set_adapter("anchorpatch")
        else:
            model = PeftModel.from_pretrained(model, str(adapter_dir))
    if trainable:
        if hasattr(model, "config"):
            model.config.use_cache = False
        if hasattr(model, "peft_config") or isinstance(model, PeftModel):
            for n, p in model.named_parameters():
                p.requires_grad = ("lora_" in n)
        else:
            lcfg = LoraConfig(
                r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            )
            model = get_peft_model(model, lcfg)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
        model.train()
    else:
        model.eval()
    return model, proc


def encode_single_image(model: Any, proc: Any, im: Image.Image) -> torch.Tensor:
    batch = proc.process_images([im]).to(model.device)
    out = model(**batch)[0]
    mask = batch["attention_mask"][0].bool()
    return F.normalize(out[mask], dim=-1)


def encode_single_query(model: Any, proc: Any, text: str) -> torch.Tensor:
    batch = proc.process_queries([text]).to(model.device)
    out = model(**batch)[0]
    mask = batch["attention_mask"][0].bool()
    return F.normalize(out[mask], dim=-1)


def encode_images_batch(model: Any, proc: Any, imgs: list[Image.Image]) -> list[torch.Tensor]:
    batch = proc.process_images(imgs).to(model.device)
    outs = model(**batch)
    masks = batch["attention_mask"].bool()
    return [F.normalize(outs[i][masks[i]], dim=-1) for i in range(len(imgs))]


def evaluate_colsmol(
    cfg: dict[str, Any],
    model_name: str,
    adapter_dir: Path | None,
    tag: str,
    levels: list[str] = ["clean", "mild", "severe"],
    max_side: int = 768,
    batch_size: int = 2,
) -> list[dict[str, Any]]:
    cache_dir = Path(cfg["paths"]["cache_dir"])
    pages_dir = Path(cfg["paths"]["pages_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    out_csv = results_dir / f"q1_{tag}.csv"
    if out_csv.exists():
        print(f"[SKIP] {out_csv} already exists.")
        return list(csv.DictReader(out_csv.open(encoding="utf-8")))

    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    qa_rows = load_qa(cfg["paths"]["qa_file"])
    model, proc = load_colsmol(model_name, adapter_dir=adapter_dir, trainable=False)

    t_q0 = time.perf_counter()
    q_embs: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for q in tqdm(qa_rows, desc=f"{tag} queries"):
            q_embs[q["qid"]] = encode_single_query(model, proc, q["question"]).float().cpu()
    query_ms = round((time.perf_counter() - t_q0) * 1000.0 / max(1, len(qa_rows)), 2)

    by_ds_corpus: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in corpus_rows:
        by_ds_corpus[r["source_dataset"]].append(r)

    rows_out: list[dict[str, Any]] = []
    for level in levels:
        t0 = time.perf_counter()
        img_embs: dict[str, torch.Tensor] = {}
        # Group similar aspect ratios / resolutions to minimize Idefics3 tile-padding waste and prevent 8 GB WDDM paging
        ordered_rows = []
        for r in corpus_rows:
            p = resolve_image_path(r, pages_dir, level)
            with Image.open(p) as im:
                w, h = im.size
            ar = max(w, h) / max(1, min(w, h))
            ordered_rows.append((ar, w * h, r))
        ordered_rows.sort(key=lambda x: (round(x[0], 1), x[1]))
        sorted_corpus = [x[2] for x in ordered_rows]

        with torch.inference_mode():
            for bi, i in enumerate(tqdm(range(0, len(sorted_corpus), batch_size), desc=f"{tag} encode [{level}|bs={batch_size}]")):
                sub = sorted_corpus[i : i + batch_size]
                rgbs = []
                max_ar = 1.0
                for r in sub:
                    with Image.open(resolve_image_path(r, pages_dir, level)) as im:
                        rgb = _cap_pil(im.convert("RGB"), max_side)
                        w, h = rgb.size
                        max_ar = max(max_ar, max(w, h) / max(1, min(w, h)))
                        rgbs.append(rgb)
                if max_ar >= 2.2 and len(rgbs) > 1:
                    embs = [encode_single_image(model, proc, im) for im in rgbs]
                else:
                    try:
                        embs = encode_images_batch(model, proc, rgbs)
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower():
                            torch.cuda.empty_cache()
                            embs = [encode_single_image(model, proc, im) for im in rgbs]
                        else:
                            raise
                for r, e in zip(sub, embs):
                    img_embs[r["image_id"]] = e.to(torch.float16).cpu()
                if bi % 16 == 15:
                    torch.cuda.empty_cache()
        idx_sec = round((time.perf_counter() - t0) / max(1, len(corpus_rows)), 4)

        records: list[dict[str, Any]] = []
        for q in qa_rows:
            ds = q["source_dataset"]
            qe = q_embs[q["qid"]]
            scored = []
            for r in by_ds_corpus[ds]:
                iid = r["image_id"]
                de = img_embs[iid].float()
                scored.append((iid, _maxsim_score(qe, de)))
            scored.sort(key=lambda x: x[1], reverse=True)
            records.append({
                "qid": q["qid"],
                "split": q.get("split", "test"),
                "language": q["language"],
                "source_dataset": ds,
                "evidence_images": q["evidence_images"],
                "results": [{"image_id": iid, "score": round(float(sc), 5)} for iid, sc in scored[:20]],
            })
        save_rankings(records, cache_dir / f"rankings_{tag}_{level}.jsonl")

        def _eval_recs(recs: list[dict[str, Any]]) -> dict[str, float]:
            preds = {r["qid"]: [x["image_id"] for x in r["results"]] for r in recs}
            gts = {r["qid"]: r["evidence_images"] for r in recs}
            return evaluate_rankings(preds, gts)

        test_recs = [r for r in records if r.get("split", "test") == "test"]
        vi_recs = [r for r in test_recs if r["language"] == "vi"]
        en_recs = [r for r in test_recs if r["language"] == "en"]
        vi_m = _eval_recs(vi_recs)
        en_m = _eval_recs(en_recs)

        p_vs_zs = ""
        zs_rank_path = cache_dir / f"rankings_colsmol_zs_{level}.jsonl"
        if tag != "colsmol_zs" and zs_rank_path.exists():
            zs_recs = {r["qid"]: r for r in load_rankings(zs_rank_path) if r.get("split", "test") == "test" and r["language"] == "vi"}
            cur_recs = {r["qid"]: r for r in vi_recs}
            qids = sorted(set(zs_recs) & set(cur_recs))
            def _ndcg5_one(rec: dict[str, Any]) -> float:
                ev = set(rec["evidence_images"])
                top = [x["image_id"] for x in rec["results"][:5]]
                dcg = sum(1.0 / math.log2(rank + 1) for rank, iid in enumerate(top, 1) if iid in ev)
                idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(ev), 5) + 1))
                return dcg / idcg if idcg > 0 else 0.0
            p_vs_zs = round(paired_bootstrap_pvalue([_ndcg5_one(cur_recs[q]) for q in qids], [_ndcg5_one(zs_recs[q]) for q in qids], num_resamples=5000, seed=42), 5)

        row = {
            "tag": tag, "level": level,
            "vi_r1": round(vi_m["recall@1"] * 100.0, 2),
            "vi_ndcg5": round(vi_m["ndcg@5"] * 100.0, 2),
            "en_ndcg5": round(en_m["ndcg@5"] * 100.0, 2),
            "p_vs_zs": p_vs_zs,
            "index_sec_per_img": idx_sec,
            "query_ms": query_ms,
        }
        rows_out.append(row)
        print(f"[{tag} | {level}] VI R@1={row['vi_r1']:.2f}%, VI NDCG@5={row['vi_ndcg5']:.2f}%, EN={row['en_ndcg5']:.2f}%, p={p_vs_zs}, idx={idx_sec:.3f}s")

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    return rows_out


def build_colsmol_teacher_cache(
    cfg: dict[str, Any],
    model_name: str,
    cache_subdir: Path,
    unlabeled_size: int = 1000,
    max_side: int = 512,
    k_neg: int = 16,
) -> list[dict[str, Any]]:
    cache_subdir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("data/unlabeled_vi/unlabeled_manifest.csv")
    with open(manifest_path, "r", encoding="utf-8") as f:
        raw_u = list(csv.DictReader(f))
    allowed = {"viinfographic_train", "viocrvqa_train", "vitextvqa_train"}
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_u:
        if r.get("source") in allowed:
            by_src[r["source"]].append(r)
    # Stratified round-robin slice
    unlab_rows: list[dict[str, Any]] = []
    srcs = sorted(by_src.keys())
    idx = 0
    while len(unlab_rows) < unlabeled_size:
        added = False
        for s in srcs:
            if idx < len(by_src[s]) and len(unlab_rows) < unlabeled_size:
                unlab_rows.append(by_src[s][idx])
                added = True
        if not added:
            break
        idx += 1

    u_pt = cache_subdir / "teacher_unlab_embs.pt"
    dev_pt = cache_subdir / "teacher_dev_bundle.pt"
    if u_pt.exists() and dev_pt.exists():
        print(f"[SKIP] ColSmol teacher cache already ready in {cache_subdir}")
        return unlab_rows

    corpus_rows = load_corpus(cfg["paths"]["corpus_file"])
    corpus_by_id = {r["image_id"]: r for r in corpus_rows}
    qa_rows = [q for q in load_qa(cfg["paths"]["qa_file"]) if q.get("split") == "dev" and q.get("language") == "vi"]
    pages_dir = Path(cfg["paths"]["pages_dir"])

    model, proc = load_colsmol(model_name, adapter_dir=None, trainable=False)
    with torch.inference_mode():
        # 1. Unlabeled clean patch embeddings (adaptive bs=2 to stay strictly inside 8 GB GDDR6)
        u_embs: dict[str, torch.Tensor] = {}
        bs = 2
        for bi, i in enumerate(tqdm(range(0, len(unlab_rows), bs), desc="ColSmol Teacher [unlab|bs=2]")):
            sub = unlab_rows[i : i + bs]
            rgbs = []
            max_ar = 1.0
            for r in sub:
                with Image.open(r["clean_path"]) as im:
                    rgb = _cap_pil(im.convert("RGB"), max_side)
                    w, h = rgb.size
                    max_ar = max(max_ar, max(w, h) / max(1, min(w, h)))
                    rgbs.append(rgb)
            if max_ar >= 2.2 and len(rgbs) > 1:
                embs = [encode_single_image(model, proc, im) for im in rgbs]
            else:
                try:
                    embs = encode_images_batch(model, proc, rgbs)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        torch.cuda.empty_cache()
                        embs = [encode_single_image(model, proc, im) for im in rgbs]
                    else:
                        raise
            for r, e in zip(sub, embs):
                u_embs[r["image_id"]] = e.to(torch.float16).cpu()
            if bi % 20 == 19:
                torch.cuda.empty_cache()
        torch.save(u_embs, u_pt)

        # 2. Dev clean corpus pages + query anchors + hard negatives (adaptive bs=2)
        vi_corpus = [r for r in corpus_rows if r["language"] == "vi"]
        dev_img_embs: dict[str, torch.Tensor] = {}
        for bi, i in enumerate(tqdm(range(0, len(vi_corpus), bs), desc="ColSmol Teacher [dev_pool|bs=2]")):
            sub = vi_corpus[i : i + bs]
            rgbs = []
            max_ar = 1.0
            for r in sub:
                with Image.open(resolve_image_path(r, pages_dir, "clean")) as im:
                    rgb = _cap_pil(im.convert("RGB"), max_side)
                    w, h = rgb.size
                    max_ar = max(max_ar, max(w, h) / max(1, min(w, h)))
                    rgbs.append(rgb)
            if max_ar >= 2.2 and len(rgbs) > 1:
                embs = [encode_single_image(model, proc, im) for im in rgbs]
            else:
                try:
                    embs = encode_images_batch(model, proc, rgbs)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        torch.cuda.empty_cache()
                        embs = [encode_single_image(model, proc, im) for im in rgbs]
                    else:
                        raise
            for r, e in zip(sub, embs):
                dev_img_embs[r["image_id"]] = e.to(torch.float16).cpu()
            if bi % 20 == 19:
                torch.cuda.empty_cache()

        q_anchors: dict[str, torch.Tensor] = {}
        hard_negs: dict[str, list[str]] = {}
        by_ds: dict[str, list[str]] = defaultdict(list)
        for r in vi_corpus:
            by_ds[r["source_dataset"]].append(r["image_id"])

        for q in tqdm(qa_rows, desc="ColSmol Teacher [dev_negs]"):
            qe = encode_single_query(model, proc, q["question"]).to(torch.float16).cpu()
            q_anchors[q["qid"]] = qe
            ev = set(q["evidence_images"])
            cands = [iid for iid in by_ds[q["source_dataset"]] if iid not in ev]
            scored = [(iid, _maxsim_score(qe.float(), dev_img_embs[iid].float())) for iid in cands]
            scored.sort(key=lambda x: x[1], reverse=True)
            hard_negs[q["qid"]] = [iid for iid, _ in scored[:k_neg]]

        torch.save({"dev_img_embs": dev_img_embs, "q_anchors": q_anchors, "hard_negs": hard_negs}, dev_pt)

    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    return unlab_rows


def train_colsmol_anchorpatch(
    cfg: dict[str, Any],
    model_name: str,
    cache_subdir: Path,
    unlab_rows: list[dict[str, Any]],
    mode: str,
    out_dir: Path,
    epochs: int = 2,
    lr: float = 1.5e-5,
    lambda_q: float = 1.0,
    grad_accum: int = 8,
    max_side: int = 512,
    seed: int = 42,
) -> Path:
    if (out_dir / "train_summary.json").exists():
        print(f"[SKIP] {out_dir} already trained.")
        return out_dir

    random.seed(seed)
    torch.manual_seed(seed)
    corpus_by_id = {r["image_id"]: r for r in load_corpus(cfg["paths"]["corpus_file"])}
    dev_qa = [q for q in load_qa(cfg["paths"]["qa_file"]) if q.get("split") == "dev" and q.get("language") == "vi"]
    pages_dir = Path(cfg["paths"]["pages_dir"])

    dev_bundle = torch.load(cache_subdir / "teacher_dev_bundle.pt", map_location="cpu", weights_only=False)
    dev_img_embs = dev_bundle["dev_img_embs"]
    q_anchors = dev_bundle["q_anchors"]
    hard_negs = dev_bundle["hard_negs"]
    u_embs = torch.load(cache_subdir / "teacher_unlab_embs.pt", map_location="cpu", weights_only=False) if mode == "cons_only" else {}

    model, proc = load_colsmol(model_name, adapter_dir=None, trainable=True)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"[ColSmol Train {mode}] trainable params: {sum(p.numel() for p in trainable_params):,}")
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    schedule_base: list[tuple[str, Any]] = [("sup", q) for q in dev_qa]
    if mode == "cons_only":
        schedule_base.extend([("unlab", r) for r in unlab_rows])

    total_opt_steps = max(1, (len(schedule_base) * epochs) // grad_accum)
    warmup = max(1, int(0.1 * total_opt_steps))
    def _lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1, total_opt_steps - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_fn)

    levels = ["clean", "mild", "severe"]
    probs = [0.2, 0.4, 0.4]
    opt_step = 0
    optimizer.zero_grad(set_to_none=True)
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        rng = random.Random(seed + ep * 7919)
        sched = list(schedule_base)
        rng.shuffle(sched)
        losses = []
        pbar = tqdm(sched, desc=f"ColSmol [{mode}] Ep {ep}/{epochs}")
        for idx, (kind, item) in enumerate(pbar, start=1):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if kind == "sup":
                    lvl = rng.choices(levels, weights=probs, k=1)[0]
                    gold_id = item["evidence_images"][0]
                    with Image.open(resolve_image_path(corpus_by_id[gold_id], pages_dir, lvl)) as im:
                        rgb = _cap_pil(im.convert("RGB"), max_side)
                    q_emb = encode_single_query(model, proc, item["question"])
                    p_emb = encode_single_image(model, proc, rgb)
                    negs = [dev_img_embs[nid].to(model.device, dtype=torch.bfloat16) for nid in hard_negs[item["qid"]]]
                    l_sup = maxsim_infonce_loss(q_emb, p_emb, negs, temperature=0.07)
                    t_q = q_anchors[item["qid"]].to(model.device, dtype=torch.bfloat16)
                    l_q = query_consistency_loss(q_emb, t_q)
                    loss_val = l_sup + lambda_q * l_q
                else:
                    lvl_key = rng.choices(["clean_path", "mild_path", "severe_path"], weights=probs, k=1)[0]
                    rgb = load_unlabeled_view_pil(item, lvl_key, cfg, epoch=ep, seed=seed, max_side=max_side)
                    s_emb = encode_single_image(model, proc, rgb)
                    t_emb = u_embs[item["image_id"]].to(model.device, dtype=torch.bfloat16)
                    loss_val = bidirectional_patch_maxsim_loss(s_emb, t_emb)

            (loss_val / float(grad_accum)).backward()
            losses.append(float(loss_val.detach().cpu()))
            if idx % grad_accum == 0 or idx == len(sched):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                pbar.set_postfix(loss=f"{losses[-1]:.3f}", step=opt_step)
                if opt_step % 16 == 0:
                    torch.cuda.empty_cache()

        mean_l = sum(losses) / max(1, len(losses))
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        history.append({"epoch": ep, "opt_step": opt_step, "mean_loss": round(mean_l, 4), "peak_vram_mb": peak_mb, "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2)})
        print(f"[ColSmol {mode} Ep {ep}] loss={mean_l:.4f} peak_vram={peak_mb}MB")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    (out_dir / "train_summary.json").write_text(json.dumps({"mode": mode, "model": model_name, "history": history}, indent=2), encoding="utf-8")
    del model, proc, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--model", default="vidore/colSmol-500M")
    parser.add_argument("--unlabeled-size", type=int, default=1000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_subdir = Path(cfg["paths"]["cache_dir"]) / "semi_sup_colsmol"
    ckpt_root = cache_subdir / "checkpoints"

    # 1. Zero-shot ColSmol-500M
    evaluate_colsmol(cfg, args.model, adapter_dir=None, tag="colsmol_zs")

    # 2. Offline Teacher cache
    unlab_rows = build_colsmol_teacher_cache(cfg, args.model, cache_subdir, unlabeled_size=args.unlabeled_size)

    # 3. sup_only (u=0, 2 ep, lr=1.5e-5)
    sup_dir = train_colsmol_anchorpatch(cfg, args.model, cache_subdir, unlab_rows, mode="sup_only", out_dir=ckpt_root / "colsmol_sup_only_s42")
    evaluate_colsmol(cfg, args.model, adapter_dir=sup_dir, tag="colsmol_sup_only")

    # 4. AnchorPatch (cons_only, u=1000, 2 ep, lr=1.5e-5, lambda_q=1.0)
    ap_dir = train_colsmol_anchorpatch(cfg, args.model, cache_subdir, unlab_rows, mode="cons_only", out_dir=ckpt_root / "colsmol_anchorpatch_u1000_s42")
    evaluate_colsmol(cfg, args.model, adapter_dir=ap_dir, tag="colsmol_anchorpatch_u1000")


if __name__ == "__main__":
    main()
