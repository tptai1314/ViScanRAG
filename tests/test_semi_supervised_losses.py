"""Unit tests for the Semi-Supervised Degradation-Invariant ColQwen2.5 pipeline."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from src.semi_supervised.build_unlabeled_pool import compute_dhash64, hamming_distance64
from src.semi_supervised.train_qlora_colqwen import (
    bidirectional_patch_maxsim_loss,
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

    # 5. Verify all semi-supervised modules import cleanly
    import src.semi_supervised.eval_adapted_colqwen  # noqa: F401
    import src.semi_supervised.extract_teacher_and_pseudo  # noqa: F401

    print("[PASS] All semi-supervised unit tests passed 100%!")


if __name__ == "__main__":
    run_tests()
