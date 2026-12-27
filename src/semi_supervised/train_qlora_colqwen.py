"""8 GB VRAM Semi-Supervised QLoRA Adaptation for ColQwen2.5-v0.2 (Branch: extend).

Optimizes the journal semi-supervised objective over labeled Vietnamese Dev pairs D_L
and unlabeled Vietnamese visual-text images D_U:

    L_total = L_sup(D_L) + lambda_cons * L_cons(D_U) + lambda_pseudo * L_pseudo(D_U)

where:
  - L_sup:    Hard-negative MaxSim InfoNCE on labeled VI Dev (clean/mild/severe views).
  - L_cons:   Rotation- & skew-invariant Bidirectional Patch-MaxSim Consistency
              distilling frozen Teacher(I_clean) -> QLoRA Student(I_noisy) on D_U.
  - L_pseudo: Hard-negative MaxSim InfoNCE on confidence-filtered pseudo-queries
              generated from I_clean in D_U, matched against degraded I_noisy views.

Memory engineering for RTX 4060 Laptop (8 GB VRAM):
  - Offline frozen Teacher cache (Teacher and Student never co-reside in VRAM).
  - 4-bit NF4 double quantization + bfloat16 compute + gradient checkpointing.
  - Paged 8-bit AdamW (`bitsandbytes.optim.PagedAdamW8bit`).
  - Cached FP16 Teacher hard-negative bank -> 16 hard negatives at batch_size=1.

Usage:
    python -m src.semi_supervised.train_qlora_colqwen --mode full --unlabeled-size 1000 --epochs 2
    python -m src.semi_supervised.train_qlora_colqwen --mode cons_only --unlabeled-size 500 --epochs 2
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.data.degrade import degrade_mild, degrade_severe, deterministic_seed
from src.pipelines.common import load_config, load_corpus, load_qa, resolve_image_path
from src.semi_supervised.extract_teacher_and_pseudo import resize_pil_max_side


def _cap_pil_max_side(rgb: Image.Image, max_side: int) -> Image.Image:
    if max_side > 0:
        w, h = rgb.size
        scale = min(1.0, float(max_side) / max(1, max(w, h)))
        if scale < 1.0:
            return rgb.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.BICUBIC,
            )
    return rgb


def load_unlabeled_view_pil(
    item: dict[str, Any],
    lvl_key: str,
    cfg: dict[str, Any],
    epoch: int,
    seed: int,
    max_side: int,
) -> Image.Image:
    """Load pre-rendered unlabeled view or synthesize Mild/Severe on-the-fly in RAM."""
    path_str = str(item.get(lvl_key, "") or "").strip()
    if lvl_key == "clean_path" or (path_str and Path(path_str).exists()):
        return resize_pil_max_side(Path(path_str or item["clean_path"]), max_side=max_side)

    with Image.open(item["clean_path"]) as im:
        rgb = im.convert("RGB")
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    clean_dpi = int(cfg.get("rendering", {}).get("clean_dpi", 200))
    deg_seed = deterministic_seed(seed, f"{lvl_key}:ep{epoch}:{item['image_id']}")
    if lvl_key == "mild_path":
        out_bgr = degrade_mild(bgr, clean_dpi, cfg["degradation"]["mild"], deg_seed)
    else:
        out_bgr = degrade_severe(bgr, clean_dpi, cfg["degradation"]["severe"], deg_seed)
    out_rgb = Image.fromarray(cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB))
    return _cap_pil_max_side(out_rgb, max_side)


def bidirectional_patch_maxsim_loss(student_emb: torch.Tensor, teacher_emb: torch.Tensor) -> torch.Tensor:
    """Rotation- and skew-invariant bidirectional patch-MaxSim consistency loss.

    Args:
        student_emb: (N_s, D) patch embeddings of degraded image I_noisy (with grad).
        teacher_emb: (N_t, D) frozen patch embeddings of clean image I_clean (detached).
    """
    s = F.normalize(student_emb.float(), p=2, dim=-1)
    t = F.normalize(teacher_emb.detach().float(), p=2, dim=-1)
    sim = torch.matmul(s, t.T)  # (N_s, N_t)
    s2t = sim.max(dim=1).values.mean()
    t2s = sim.max(dim=0).values.mean()
    return 1.0 - 0.5 * (s2t + t2s)


def query_consistency_loss(q_student: torch.Tensor, q_teacher: torch.Tensor) -> torch.Tensor:
    """Token-aligned cosine anchor preventing Student query embeddings from drifting out of Teacher space."""
    qs = F.normalize(q_student.float(), p=2, dim=-1)
    qt = F.normalize(q_teacher.detach().float().to(qs.device), p=2, dim=-1)
    if qs.shape[0] == qt.shape[0]:
        return (1.0 - F.cosine_similarity(qs, qt, dim=-1)).mean()
    return bidirectional_patch_maxsim_loss(qs, qt)


def maxsim_infonce_loss(
    q_emb: torch.Tensor,
    pos_doc_emb: torch.Tensor,
    neg_doc_embs: list[torch.Tensor],
    temperature: float = 0.05,
) -> torch.Tensor:
    """Length-normalized MaxSim InfoNCE loss using cached FP16 Teacher hard negatives."""
    q = F.normalize(q_emb.float(), p=2, dim=-1)  # (Lq, D)
    pos = F.normalize(pos_doc_emb.float(), p=2, dim=-1)  # (Ld, D)

    pos_score = torch.matmul(q, pos.T).max(dim=-1).values.mean()
    scores = [pos_score]
    for neg in neg_doc_embs:
        n = F.normalize(neg.detach().float().to(q.device), p=2, dim=-1)
        scores.append(torch.matmul(q, n.T).max(dim=-1).values.mean())

    logits = torch.stack(scores) / float(temperature)
    target = torch.zeros(1, dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits.unsqueeze(0), target)


def load_qlora_colqwen_student(
    model_name: str,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    gradient_checkpointing: bool = True,
) -> tuple[Any, Any]:
    """Load 4-bit NF4 ColQwen2.5-v0.2 and attach memory-efficient PEFT LoRA adapters."""
    from colpali_engine.models import ColQwen2_5
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig
    from src.pipelines.p3_colqwen2 import load_colqwen25_processor

    use_cuda = torch.cuda.is_available()
    compute_dtype = (
        torch.bfloat16
        if (use_cuda and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )

    quant_cfg = None
    if use_cuda:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    base_model = ColQwen2_5.from_pretrained(
        model_name,
        torch_dtype=compute_dtype,
        device_map="auto" if use_cuda else "cpu",
        quantization_config=quant_cfg,
    )
    if hasattr(base_model, "config"):
        base_model.config.use_cache = False

    if use_cuda:
        base_model = prepare_model_for_kbit_training(
            base_model, use_gradient_checkpointing=gradient_checkpointing
        )
    elif gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()

    if getattr(base_model, "peft_config", None):
        # vidore/colqwen2.5-v0.2 already ships with a pre-trained LoRA adapter (`default`)
        # covering LLM projections + custom_text_proj. Continue QLoRA adaptation directly
        # on those LoRA weights without double-wrapping PEFT.
        for cfg_obj in base_model.peft_config.values():
            cfg_obj.inference_mode = False
        trainable_params = 0
        all_params = 0
        for name, param in base_model.named_parameters():
            all_params += param.numel()
            if "lora_" in name:
                param.requires_grad = True
                trainable_params += param.numel()
            else:
                param.requires_grad = False
        pct = 100.0 * trainable_params / max(1, all_params)
        print(
            f"[INFO] Adapting existing ColQwen2.5 LoRA adapter directly: "
            f"trainable params: {trainable_params:,} || all params: {all_params:,} || trainable%: {pct:.2f}%"
        )
        model = base_model
    else:
        modules_to_save = ["custom_text_proj"] if hasattr(base_model, "custom_text_proj") else None
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            modules_to_save=modules_to_save,
        )
        model = get_peft_model(base_model, lora_cfg)
        model.print_trainable_parameters()

    processor = load_colqwen25_processor(model_name)
    return model, processor


def _save_resume_checkpoint(
    ckpt_path: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    epoch: int,
    next_idx: int,
    opt_step: int,
    micro_step: int,
    history: list[dict[str, Any]],
    elapsed_offset_sec: float,
    rng_state: Any,
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    trainable_params = {
        name: p.detach().cpu()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    payload = {
        "trainable_params": trainable_params,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "next_idx": next_idx,
        "opt_step": opt_step,
        "micro_step": micro_step,
        "history": history,
        "elapsed_offset_sec": elapsed_offset_sec,
        "rng_state": rng_state,
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(ckpt_path)


def _load_resume_checkpoint(
    ckpt_path: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    loaded_tensors = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad and name in ckpt["trainable_params"]:
                p.copy_(ckpt["trainable_params"][name].to(device=p.device, dtype=p.dtype))
                loaded_tensors += 1
    try:
        optimizer.load_state_dict(ckpt["optimizer"])
    except Exception as exc:
        print(f"[WARN] Could not restore optimizer state ({exc}); continuing with restored weights & scheduler.")
    try:
        scheduler.load_state_dict(ckpt["scheduler"])
    except Exception as exc:
        print(f"[WARN] Could not restore scheduler state ({exc}).")
    print(
        f"[RESUME] Restored {loaded_tensors} trainable tensors from {ckpt_path} "
        f"(epoch={ckpt['epoch']}, next_idx={ckpt['next_idx']}, opt_step={ckpt['opt_step']})"
    )
    return ckpt


def _build_optimizer(model: Any, lr: float, weight_decay: float = 0.01) -> Any:
    trainable = [p for p in model.parameters() if p.requires_grad]
    if torch.cuda.is_available():
        try:
            import bitsandbytes as bnb

            return bnb.optim.PagedAdamW8bit(trainable, lr=lr, weight_decay=weight_decay)
        except Exception:
            pass
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)


def _load_unlabeled_items(
    manifest_path: Path,
    teacher_pt: Path,
    pseudo_jsonl: Path,
    unlabeled_size: int,
    include_sources: list[str] | None = None,
    stratified: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    if unlabeled_size <= 0 or not manifest_path.exists() or not teacher_pt.exists():
        return [], {}, {}

    with open(manifest_path, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    if include_sources:
        allowed = set(include_sources)
        all_rows = [r for r in all_rows if r.get("source") in allowed]

    if stratified and all_rows:
        by_src: dict[str, list[dict[str, Any]]] = {}
        for r in all_rows:
            by_src.setdefault(r.get("source", "unknown"), []).append(r)
        interleaved: list[dict[str, Any]] = []
        src_keys = list(by_src.keys())
        max_len = max(len(v) for v in by_src.values())
        for i in range(max_len):
            for sk in src_keys:
                if i < len(by_src[sk]):
                    interleaved.append(by_src[sk][i])
        rows = interleaved[:unlabeled_size]
    else:
        rows = all_rows[:unlabeled_size]

    payload = torch.load(teacher_pt, map_location="cpu", weights_only=False)
    teacher_by_id = {iid: emb for iid, emb in zip(payload["image_ids"], payload["embeddings"])}

    pseudo_by_id: dict[str, dict[str, Any]] = {}
    if pseudo_jsonl.exists():
        for line in pseudo_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                pseudo_by_id[rec["image_id"]] = rec

    valid_rows = [r for r in rows if r["image_id"] in teacher_by_id]
    return valid_rows, teacher_by_id, pseudo_by_id


def _load_labeled_dev_items(
    cfg: dict[str, Any],
    semi_cache_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor], dict[str, list[str]]]:
    pages_dir = Path(cfg["paths"]["pages_dir"])
    if not (pages_dir / "clean").exists():
        return [], {}, {}

    corpus_by_id = {r["image_id"]: r for r in load_corpus(cfg["paths"]["corpus_file"])}
    dev_qa = [q for q in load_qa(cfg["paths"]["qa_file"]) if q["language"] == "vi" and q.get("split") == "dev"]

    dev_pt = semi_cache_dir / "teacher_dev_clean_embs.pt"
    dev_negs_json = semi_cache_dir / "dev_hard_negatives.json"
    dev_bank: dict[str, torch.Tensor] = {}
    hard_negs: dict[str, list[str]] = {}
    if dev_pt.exists():
        pl = torch.load(dev_pt, map_location="cpu", weights_only=False)
        dev_bank = {iid: emb for iid, emb in zip(pl["image_ids"], pl["embeddings"])}
    if dev_negs_json.exists():
        hard_negs = json.loads(dev_negs_json.read_text(encoding="utf-8"))

    items: list[dict[str, Any]] = []
    for q in dev_qa:
        gold_id = q["evidence_images"][0]
        if gold_id not in corpus_by_id:
            continue
        row = corpus_by_id[gold_id]
        paths = {}
        for lvl in ("clean", "mild", "severe"):
            p = resolve_image_path(row, pages_dir, lvl)
            if p.exists():
                paths[lvl] = p
        if paths:
            items.append(
                {
                    "qid": q["qid"],
                    "question": q["question"],
                    "gold_id": gold_id,
                    "paths": paths,
                }
            )
    return items, dev_bank, hard_negs


def _build_or_load_teacher_query_cache(
    model: Any,
    processor: Any,
    dev_items: list[dict[str, Any]],
    pseudo_by_id: dict[str, dict[str, Any]],
    cache_pt: Path,
) -> dict[str, torch.Tensor]:
    """Cache initial frozen Teacher query embeddings once (~10s) before any LoRA gradient updates."""
    cached: dict[str, torch.Tensor] = {}
    if cache_pt.exists():
        cached = torch.load(cache_pt, map_location="cpu", weights_only=False)

    needed: list[tuple[str, str]] = []
    for it in dev_items:
        k = f"dev:{it['qid']}"
        if k not in cached:
            needed.append((k, it["question"]))
    for iid, rec in pseudo_by_id.items():
        k = f"pseudo:{iid}"
        if k not in cached:
            needed.append((k, rec["pseudo_query"]))

    if needed:
        was_training = model.training
        model.eval()
        for start in tqdm(range(0, len(needed), 8), desc="Caching Teacher query anchors"):
            batch = needed[start : start + 8]
            q_in = processor.process_queries([txt for _, txt in batch]).to(model.device)
            with torch.no_grad():
                q_out = model(**q_in)
            attn_mask = q_in.get("attention_mask")
            for j, ((k, _), vec) in enumerate(zip(batch, q_out)):
                if attn_mask is not None:
                    vec = vec[attn_mask[j].bool()]
                cached[k] = F.normalize(vec.float(), p=2, dim=-1).to(dtype=torch.float16, device="cpu")
            del q_in, q_out
        if was_training:
            model.train()
        cache_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cached, cache_pt)
        print(f"[DONE] Cached {len(cached)} Teacher query anchors -> {cache_pt}")
    return cached


def train_semi_supervised(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_config(args.config)
    model_name = cfg["retrieval"]["colqwen_model"]
    semi_cache_dir = Path(args.semi_cache_dir)
    out_dir = semi_cache_dir / "checkpoints" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    use_cons = args.mode in ("cons_only", "full") and args.lambda_cons > 0
    use_pseudo = args.mode in ("pseudo_only", "full") and args.lambda_pseudo > 0
    use_sup = args.mode in ("sup_only", "cons_only", "pseudo_only", "full")

    unlab_rows, teacher_by_id, pseudo_by_id = _load_unlabeled_items(
        Path(args.manifest),
        semi_cache_dir / "teacher_clean_embs.pt",
        semi_cache_dir / "pseudo_queries_filtered.jsonl",
        args.unlabeled_size if args.mode != "sup_only" else 0,
        include_sources=getattr(args, "include_sources", None),
        stratified=not getattr(args, "no_stratified", False),
    )
    dev_items, dev_bank, dev_hard_negs = _load_labeled_dev_items(cfg, semi_cache_dir)

    # Build unified step schedule with explicit Dev repeat control
    unlab_schedule: list[tuple[str, dict[str, Any]]] = []
    if use_cons or use_pseudo:
        for r in unlab_rows:
            has_pseudo = r["image_id"] in pseudo_by_id
            if use_cons and use_pseudo and has_pseudo:
                unlab_schedule.append(("unlab_both", r))
            elif use_cons:
                unlab_schedule.append(("unlab_cons", r))
            elif use_pseudo and has_pseudo:
                unlab_schedule.append(("unlab_pseudo", r))

    sup_schedule: list[tuple[str, dict[str, Any]]] = []
    if use_sup and dev_items:
        sup_repeats = max(1, int(getattr(args, "sup_repeats", 1)))
        target_sup = len(dev_items) * sup_repeats
        if unlab_schedule and getattr(args, "sup_unlab_ratio", 0.0) > 0:
            target_sup = max(target_sup, int(round(args.sup_unlab_ratio * len(unlab_schedule))))
        for idx in range(target_sup):
            sup_schedule.append(("sup", dev_items[idx % len(dev_items)]))

    schedule = sup_schedule + unlab_schedule
    src_counts: dict[str, int] = {}
    for r in unlab_rows:
        src_counts[r.get("source", "unknown")] = src_counts.get(r.get("source", "unknown"), 0) + 1
    print(f"[SCHEDULE] sup_steps={len(sup_schedule)} (dev={len(dev_items)}), unlab_steps={len(unlab_schedule)}, sources={src_counts}")

    if not schedule:
        raise RuntimeError(
            "Empty training schedule. Ensure unlabeled pool & teacher cache exist "
            "(run build_unlabeled_pool.py and extract_teacher_and_pseudo.py first)."
        )

    model, processor = load_qlora_colqwen_student(
        model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        gradient_checkpointing=True,
    )
    teacher_q_by_key = _build_or_load_teacher_query_cache(
        model,
        processor,
        dev_items,
        pseudo_by_id,
        semi_cache_dir / "teacher_query_embs.pt",
    )
    optimizer = _build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    total_micro_steps = len(schedule) * args.epochs
    if args.max_steps > 0:
        total_micro_steps = min(total_micro_steps, args.max_steps * args.grad_accum)
    total_opt_steps = max(1, math.ceil(total_micro_steps / args.grad_accum))
    warmup_steps = max(1, int(0.1 * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    all_unlab_ids = list(teacher_by_id.keys())
    all_dev_ids = list(dev_bank.keys())
    rng = random.Random(args.seed)

    history: list[dict[str, Any]] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    micro_step = 0
    start_epoch = 1
    start_idx = 0
    elapsed_offset_sec = 0.0
    resume_ckpt = out_dir / "resume_ckpt.pt"
    if getattr(args, "resume", False) and resume_ckpt.exists():
        rstate = _load_resume_checkpoint(resume_ckpt, model, optimizer, scheduler)
        start_epoch = int(rstate.get("epoch", 1))
        start_idx = int(rstate.get("next_idx", 0))
        opt_step = int(rstate.get("opt_step", 0))
        micro_step = int(rstate.get("micro_step", 0))
        history = list(rstate.get("history", []))
        elapsed_offset_sec = float(rstate.get("elapsed_offset_sec", 0.0))
        if rstate.get("rng_state") is not None:
            rng.setstate(rstate["rng_state"])

    save_every = int(getattr(args, "save_every_steps", 0))
    t0 = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        ep_rng = random.Random(args.seed + epoch * 10007)
        ep_schedule = list(schedule)
        ep_rng.shuffle(ep_schedule)
        ep_losses: dict[str, list[float]] = {"total": [], "sup": [], "cons": [], "pseudo": []}

        cur_start = start_idx if epoch == start_epoch else 0
        last_saved_idx = cur_start
        pbar = tqdm(
            enumerate(ep_schedule[cur_start:], start=cur_start),
            total=len(ep_schedule),
            initial=cur_start,
            desc=f"Epoch {epoch}/{args.epochs} [{args.mode}]",
        )
        for step_idx, (kind, item) in pbar:
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break

            loss_val = None
            log_sup = log_cons = log_pseudo = None

            if kind == "sup":
                lvl = rng.choice(list(item["paths"].keys()))
                pil_doc = resize_pil_max_side(item["paths"][lvl], max_side=args.max_side)
                doc_in = processor.process_images([pil_doc]).to(model.device)
                q_in = processor.process_queries([item["question"]]).to(model.device)
                doc_out = model(**doc_in)[0]
                q_out = model(**q_in)[0]

                neg_ids = dev_hard_negs.get(item["qid"], [])[: args.num_negatives]
                if not neg_ids and len(all_dev_ids) > 1:
                    neg_ids = [x for x in rng.sample(all_dev_ids, min(args.num_negatives + 1, len(all_dev_ids))) if x != item["gold_id"]][: args.num_negatives]
                neg_embs = [dev_bank[nid] for nid in neg_ids if nid in dev_bank]
                if not neg_embs and len(all_unlab_ids) >= args.num_negatives:
                    neg_embs = [teacher_by_id[nid] for nid in rng.sample(all_unlab_ids, args.num_negatives)]

                if neg_embs:
                    l_sup = maxsim_infonce_loss(q_out, doc_out, neg_embs, temperature=args.temperature)
                    q_key = f"dev:{item['qid']}"
                    if args.lambda_q_cons > 0 and q_key in teacher_q_by_key:
                        l_sup = l_sup + args.lambda_q_cons * query_consistency_loss(q_out, teacher_q_by_key[q_key])
                    loss_val = l_sup
                    log_sup = float(l_sup.item())
                del doc_in, q_in, doc_out, q_out

            else:
                # Sample Clean (20%), Mild (40%), or Severe (40%) views of unlabeled image (supports on-the-fly RAM degradation)
                lvl_key = rng.choices(["clean_path", "mild_path", "severe_path"], weights=[0.2, 0.4, 0.4])[0]
                pil_view = load_unlabeled_view_pil(item, lvl_key, cfg, epoch, args.seed, max_side=args.max_side)
                doc_in = processor.process_images([pil_view]).to(model.device)
                doc_out = model(**doc_in)[0]

                total_l = torch.tensor(0.0, device=doc_out.device, dtype=torch.float32)

                if kind in ("unlab_cons", "unlab_both"):
                    t_clean = teacher_by_id[item["image_id"]].to(doc_out.device)
                    l_cons = bidirectional_patch_maxsim_loss(doc_out, t_clean)
                    total_l = total_l + args.lambda_cons * l_cons
                    log_cons = float(l_cons.item())

                if kind in ("unlab_pseudo", "unlab_both") and item["image_id"] in pseudo_by_id:
                    prec = pseudo_by_id[item["image_id"]]
                    q_in = processor.process_queries([prec["pseudo_query"]]).to(model.device)
                    q_out = model(**q_in)[0]
                    neg_ids = prec.get("hard_negative_ids", [])[: args.num_negatives]
                    neg_embs = [teacher_by_id[nid] for nid in neg_ids if nid in teacher_by_id]
                    if neg_embs:
                        l_pseudo = maxsim_infonce_loss(q_out, doc_out, neg_embs, temperature=args.temperature)
                        q_key = f"pseudo:{item['image_id']}"
                        if args.lambda_q_cons > 0 and q_key in teacher_q_by_key:
                            l_pseudo = l_pseudo + args.lambda_q_cons * query_consistency_loss(q_out, teacher_q_by_key[q_key])
                        total_l = total_l + args.lambda_pseudo * l_pseudo
                        log_pseudo = float(l_pseudo.item())
                    del q_in, q_out

                loss_val = total_l
                del doc_in, doc_out

            if loss_val is not None and loss_val.requires_grad:
                (loss_val / float(args.grad_accum)).backward()
                ep_losses["total"].append(float(loss_val.item()))
                if log_sup is not None:
                    ep_losses["sup"].append(log_sup)
                if log_cons is not None:
                    ep_losses["cons"].append(log_cons)
                if log_pseudo is not None:
                    ep_losses["pseudo"].append(log_pseudo)

            micro_step += 1
            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                pbar.set_postfix(
                    step=opt_step,
                    loss=f"{ep_losses['total'][-1]:.4f}" if ep_losses["total"] else "0",
                    lr=f"{scheduler.get_last_lr()[0]:.1e}",
                )
                if save_every > 0 and (step_idx + 1 - last_saved_idx) >= save_every:
                    _save_resume_checkpoint(
                        resume_ckpt,
                        model,
                        optimizer,
                        scheduler,
                        epoch=epoch,
                        next_idx=step_idx + 1,
                        opt_step=opt_step,
                        micro_step=micro_step,
                        history=history,
                        elapsed_offset_sec=elapsed_offset_sec + (time.perf_counter() - t0),
                        rng_state=rng.getstate(),
                    )
                    last_saved_idx = step_idx + 1
                    print(f"[CKPT] Saved mid-epoch resume checkpoint -> {resume_ckpt} (epoch={epoch}, step={step_idx + 1}/{len(ep_schedule)})")

        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        ep_summary = {
            "epoch": epoch,
            "opt_step": opt_step,
            "mean_total_loss": round(sum(ep_losses["total"]) / max(1, len(ep_losses["total"])), 5),
            "mean_sup_loss": round(sum(ep_losses["sup"]) / max(1, len(ep_losses["sup"])), 5) if ep_losses["sup"] else None,
            "mean_cons_loss": round(sum(ep_losses["cons"]) / max(1, len(ep_losses["cons"])), 5) if ep_losses["cons"] else None,
            "mean_pseudo_loss": round(sum(ep_losses["pseudo"]) / max(1, len(ep_losses["pseudo"])), 5) if ep_losses["pseudo"] else None,
            "peak_vram_mb": peak_vram_mb,
            "elapsed_min": round((elapsed_offset_sec + (time.perf_counter() - t0)) / 60.0, 2),
        }
        history.append(ep_summary)
        print(f"[EPOCH {epoch}] {json.dumps(ep_summary)}")

        if save_every > 0 and epoch < args.epochs:
            if micro_step % args.grad_accum != 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            _save_resume_checkpoint(
                resume_ckpt,
                model,
                optimizer,
                scheduler,
                epoch=epoch + 1,
                next_idx=0,
                opt_step=opt_step,
                micro_step=micro_step,
                history=history,
                elapsed_offset_sec=elapsed_offset_sec + (time.perf_counter() - t0),
                rng_state=rng.getstate(),
            )
            print(f"[CKPT] Saved end-of-epoch {epoch} resume checkpoint -> {resume_ckpt}")

        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

    # Flush trailing accumulated gradients if any
    if micro_step % args.grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    model.save_pretrained(str(out_dir))
    if resume_ckpt.exists():
        resume_ckpt.unlink()
    meta = {
        "run_name": args.run_name,
        "mode": args.mode,
        "base_model": model_name,
        "unlabeled_size": len(unlab_rows),
        "labeled_dev_size": len(dev_items),
        "lambda_cons": args.lambda_cons,
        "lambda_pseudo": args.lambda_pseudo,
        "lambda_q_cons": args.lambda_q_cons,
        "lora_r": args.lora_r,
        "max_side": args.max_side,
        "epochs": args.epochs,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] Saved QLoRA adapter & training log -> {out_dir}")

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="8 GB VRAM Semi-Supervised QLoRA ColQwen2.5 Trainer.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--manifest", default="data/unlabeled_vi/unlabeled_manifest.csv")
    parser.add_argument("--semi-cache-dir", default="artifacts_cache/semi_sup")
    parser.add_argument(
        "--mode",
        choices=["sup_only", "cons_only", "pseudo_only", "full"],
        default="full",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--unlabeled-size", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lambda-cons", type=float, default=1.0)
    parser.add_argument("--lambda-pseudo", type=float, default=0.25)
    parser.add_argument("--lambda-q-cons", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--num-negatives", type=int, default=16)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument(
        "--sup-unlab-ratio",
        type=float,
        default=0.0,
        help="Optional floor ratio of sup_steps / unlab_steps (0 disables automatic oversampling).",
    )
    parser.add_argument(
        "--sup-repeats",
        type=int,
        default=1,
        help="Explicit number of passes over labeled Dev items per epoch (e.g. 2 when epochs=1).",
    )
    parser.add_argument(
        "--include-sources",
        nargs="*",
        default=None,
        help="Optional list of unlabeled manifest source names to keep (e.g. viinfographic_train viocrvqa_train vitextvqa_train).",
    )
    parser.add_argument(
        "--no-stratified",
        action="store_true",
        help="Disable round-robin interleaving across unlabeled sources before slicing.",
    )
    parser.add_argument("--max-steps", type=int, default=0, help="Optional optimizer-step cap (e.g. 5 for VRAM smoke test).")
    parser.add_argument(
        "--save-every-steps",
        type=int,
        default=1000,
        help="Save resumable mid-epoch checkpoint every N micro-steps and at end of each epoch (0 disables).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume mid-run from out_dir/resume_ckpt.pt if present.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.run_name:
        args.run_name = f"colqwen25_{args.mode}_u{args.unlabeled_size}_s{args.seed}"

    train_semi_supervised(args)


if __name__ == "__main__":
    main()
