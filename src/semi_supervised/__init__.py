"""Semi-Supervised Degradation-Invariant Visual Retrieval (Branch: extend).

Designed for 8 GB VRAM GPUs (e.g., NVIDIA RTX 4060 Laptop 8 GB) via:
  1. Unlabeled Vietnamese visual-text image pool construction with perceptual
     deduplication against held-out Test pages (zero leakage).
  2. Offline frozen Teacher (ColQwen2.5-v0.2) embedding extraction &
     confidence-filtered pseudo-query mining (Teacher and Student never
     co-reside in VRAM).
  3. 4-bit NF4 QLoRA Student adaptation combining supervised Dev loss,
     rotation-invariant bidirectional patch-MaxSim consistency distillation
     (Clean -> Mild/Severe), and hard-negative pseudo-query InfoNCE loss.
  4. Held-out Test evaluation + paired bootstrap / Holm-Bonferroni comparison
     against zero-shot P3.
"""
