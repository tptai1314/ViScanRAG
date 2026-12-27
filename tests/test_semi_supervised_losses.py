"""Unit tests for the Semi-Supervised Degradation-Invariant ColQwen2.5 pipeline."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.degrade import load_config
from src.semi_supervised.build_unlabeled_pool import (
    FastDHashIndex,
    build_unlabeled_pool,
    compute_dhash64,
    hamming_distance64,
)
from src.semi_supervised.train_qlora_colqwen import (
    _load_resume_checkpoint,
    _save_resume_checkpoint,
    bidirectional_patch_maxsim_loss,
    load_unlabeled_view_pil,
    maxsim_infonce_loss,
    query_consistency_loss,
)


def run_tests() -> None:
    # 1. Verify perceptual dHash detects identical/slightly-perturbed images & rejects distinct ones
    rng = np.random.default_rng(42)
    arr1 = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    arr2 = np.clip(arr1.astype(np.int16) + rng.integers(-2, 3, size=arr1.shape), 0, 255).astype(np.uint8)
    arr3 = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    h1 = compute_dhash64(Image.fromarray(arr1))
    h2 = compute_dhash64(Image.fromarray(arr2))
    h3 = compute_dhash64(Image.fromarray(arr3))
    assert hamming_distance64(h1, h2) <= 2, f"Expected tiny dHash distance, got {hamming_distance64(h1, h2)}"
    assert hamming_distance64(h1, h3) > 10, f"Expected large dHash distance, got {hamming_distance64(h1, h3)}"

    # 2. Verify Bidirectional Patch-MaxSim Consistency Loss is permutation/shift-invariant & differentiable
    torch.manual_seed(42)
    teacher = torch.randn(32, 128)
    perm = torch.randperm(32)
    student_perm = teacher[perm].clone().detach().requires_grad_(True)
    loss_same = bidirectional_patch_maxsim_loss(student_perm, teacher)
    assert loss_same.item() < 1e-5, f"Expected ~0 loss on permuted identical patches, got {loss_same.item()}"

    student_noisy = (teacher + 0.5 * torch.randn_like(teacher)).detach().requires_grad_(True)
    loss_noisy = bidirectional_patch_maxsim_loss(student_noisy, teacher)
    assert loss_noisy.item() > 0.05
    loss_noisy.backward()
    assert student_noisy.grad is not None and torch.isfinite(student_noisy.grad).all()

    # 3. Verify MaxSim InfoNCE loss lowers when positive matches query and propagates gradients
    q = torch.randn(10, 128, requires_grad=True)
    pos_good = (q.detach() + 0.1 * torch.randn(10, 128)).detach().requires_grad_(True)
    pos_bad = torch.randn(10, 128, requires_grad=True)
    negs = [torch.randn(24, 128) for _ in range(16)]

    l_good = maxsim_infonce_loss(q, pos_good, negs, temperature=0.05)
    l_bad = maxsim_infonce_loss(q.detach(), pos_bad, negs, temperature=0.05)
    assert l_good.item() < l_bad.item(), f"Expected l_good ({l_good.item()}) < l_bad ({l_bad.item()})"
    l_good.backward()
    assert pos_good.grad is not None and q.grad is not None

    # 4. Verify Query Consistency Anchor loss prevents query subspace drift
    tq = torch.randn(10, 128)
    sq_same = tq.clone().detach().requires_grad_(True)
    l_q_same = query_consistency_loss(sq_same, tq)
    assert l_q_same.item() < 1e-5, f"Expected ~0 loss on identical query embeddings, got {l_q_same.item()}"

    sq_noisy = (tq + 0.5 * torch.randn_like(tq)).detach().requires_grad_(True)
    l_q_noisy = query_consistency_loss(sq_noisy, tq)
    assert l_q_noisy.item() > 0.05, f"Expected >0.05 loss on perturbed query embeddings, got {l_q_noisy.item()}"
    l_q_noisy.backward()
    assert sq_noisy.grad is not None and torch.isfinite(sq_noisy.grad).all()

    # 5. Verify FastDHashIndex detects near-duplicates (<= 4 bits) and rejects >4-bit / distant hashes
    idx = FastDHashIndex([h1], max_hamming=4)
    assert idx.is_near_duplicate(h2), "FastDHashIndex failed to detect near-duplicate within Hamming <= 4"
    # Spread 4 bit flips across 4 separate bands so the 5th band matches exactly (pigeonhole check)
    assert idx.is_near_duplicate(h1 ^ 0x8000010000200001), "FastDHashIndex failed on synthetic 4-bit perturbation"
    assert not idx.is_near_duplicate(h1 ^ 0x0F010), "FastDHashIndex should reject 5-bit perturbation when max_hamming=4"
    assert not idx.is_near_duplicate(h3), "FastDHashIndex false-positived on distinct random image"

    # 6. Verify compact on-the-fly JPEG storage & deterministic RAM view degradation
    cfg = load_config("configs/experiment.yaml")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        local_src = tmp_path / "raw_imgs"
        out_pool = tmp_path / "pool"
        local_src.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            img_arr = rng.integers(0, 255, size=(640, 480, 3), dtype=np.uint8)
            Image.fromarray(img_arr).save(local_src / f"doc_{i}.png")

        manifest = build_unlabeled_pool(
            cfg=cfg,
            sources=["local_dir"],
            out_dir=out_pool,
            max_images=3,
            local_dir=local_src,
            on_the_fly=True,
        )
        assert not (out_pool / "mild").exists(), "on_the_fly should not create mild/ folder"
        assert not (out_pool / "severe").exists(), "on_the_fly should not create severe/ folder"

        with open(manifest, "r", encoding="utf-8") as f:
            manifest_rows = list(csv.DictReader(f))
        assert len(manifest_rows) == 3, f"Expected 3 rows in manifest, got {len(manifest_rows)}"
        row0 = manifest_rows[0]
        assert row0["clean_path"].endswith(".jpg") and Path(row0["clean_path"]).exists()
        assert row0["mild_path"] == "" and row0["severe_path"] == ""

        v_clean = load_unlabeled_view_pil(row0, "clean", cfg, epoch=1, seed=42, max_side=512)
        v_mild_a = load_unlabeled_view_pil(row0, "mild", cfg, epoch=1, seed=42, max_side=512)
        v_mild_b = load_unlabeled_view_pil(row0, "mild", cfg, epoch=1, seed=42, max_side=512)
        v_sev = load_unlabeled_view_pil(row0, "severe", cfg, epoch=1, seed=42, max_side=512)
        assert max(v_clean.size) <= 512 and max(v_mild_a.size) <= 512 and max(v_sev.size) <= 512
        assert np.array_equal(np.asarray(v_mild_a), np.asarray(v_mild_b)), "RAM degradation must be deterministic"

        # 7. Verify mid-epoch resume checkpoint round-trip restores trainable weights & progress
        dummy_model = torch.nn.Linear(8, 4)
        dummy_opt = torch.optim.AdamW(dummy_model.parameters(), lr=1e-3)
        dummy_sched = torch.optim.lr_scheduler.LambdaLR(dummy_opt, lambda s: 1.0)
        saved_w = dummy_model.weight.detach().clone()
        ckpt_p = tmp_path / "resume_ckpt.pt"
        _save_resume_checkpoint(
            ckpt_p, dummy_model, dummy_opt, dummy_sched,
            epoch=1, next_idx=1000, opt_step=125, micro_step=1000,
            history=[], elapsed_offset_sec=120.5, rng_state=None,
        )
        with torch.no_grad():
            dummy_model.weight.zero_()
        restored = _load_resume_checkpoint(ckpt_p, dummy_model, dummy_opt, dummy_sched)
        assert torch.allclose(dummy_model.weight, saved_w), "Resume checkpoint failed to restore trainable weights"
        assert restored["next_idx"] == 1000 and restored["opt_step"] == 125

    # 8. Verify all semi-supervised modules import cleanly
    import src.semi_supervised.eval_adapted_colqwen  # noqa: F401
    import src.semi_supervised.extract_teacher_and_pseudo  # noqa: F401

    print("[PASS] All semi-supervised unit tests passed 100%!")


if __name__ == "__main__":
    run_tests()
