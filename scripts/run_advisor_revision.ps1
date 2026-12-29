param(
    [ValidateSet("all", "ablation", "baselines")]
    [string]$Phase = "all"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_XET = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

$Root = "D:\NCKH\TAIMMA2027\ViScanRAG\ViScanRAG"
Set-Location $Root

$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$LogFile = Join-Path $LogDir "advisor_revision_8gb.log"

function Write-Log {
    param([string]$Msg)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $Msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

function Run-Step {
    param(
        [string]$StepName,
        [string]$DoneMarker,
        [string[]]$CommandArgs
    )
    if ($DoneMarker -and (Test-Path $DoneMarker)) {
        Write-Log "SKIP (already done: $DoneMarker): $StepName"
        return
    }
    Write-Log "START: $StepName"
    Write-Log "CMD: python $($CommandArgs -join ' ')"
    $t0 = Get-Date
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & python @CommandArgs 2>&1 | ForEach-Object {
            $txt = "$_"
            Write-Host $txt
            Add-Content -Path $LogFile -Value $txt -Encoding UTF8
        }
        $rc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEAP
    }
    $elapsed = [math]::Round(((Get-Date) - $t0).TotalMinutes, 2)
    if ($rc -ne 0) {
        Write-Log "FAILED (exit=$rc, ${elapsed}m): $StepName"
        throw "Step failed: $StepName (exit code $rc)"
    }
    Write-Log "DONE (${elapsed}m): $StepName"
}

function Copy-If-Best-Is-Epoch2 {
    param(
        [string]$SummaryJson,
        [string]$SrcTag,
        [string]$DstTag
    )
    if (-not (Test-Path $SummaryJson)) { return $false }
    $meta = Get-Content $SummaryJson -Raw | ConvertFrom-Json
    if ([int]$meta.best_dev_epoch -eq 2) {
        $srcCsv = "results\semi_supervised_eval_$SrcTag.csv"
        $dstCsv = "results\semi_supervised_eval_$DstTag.csv"
        if (Test-Path $srcCsv) {
            Copy-Item $srcCsv $dstCsv -Force
            foreach ($lv in @("clean", "mild", "severe")) {
                $sr = "artifacts_cache\rankings_${SrcTag}_${lv}.jsonl"
                $dr = "artifacts_cache\rankings_${DstTag}_${lv}.jsonl"
                if (Test-Path $sr) { Copy-Item $sr $dr -Force }
            }
            Write-Log "FAST-SKIP: best_dev_epoch==2; mirrored $SrcTag -> $DstTag (saved ~20m)"
            return $true
        }
    }
    return $false
}

Write-Log "=================================================================="
Write-Log "ADVISOR REVISION SUITE (FAST 8 GB RTX 4060, lr=1.5e-5) Phase=$Phase"
Write-Log "=================================================================="

$DocSources = @("viinfographic_train", "viocrvqa_train", "vitextvqa_train")

if ($Phase -eq "all" -or $Phase -eq "ablation") {
    # All ColQwen2.5 weights & processors are cached locally -> instant offline loading!
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"

    # ------------------------------------------------------------------
    # 1. sup_only (u=0, lr=1.5e-5, 5 epochs + Dev convergence curve)
    # ------------------------------------------------------------------
    $SupDir = "artifacts_cache\semi_sup\checkpoints\colqwen25_sup_only_u0_lr15_e5_s42"
    Run-Step "1a. Train sup_only (u=0, lr=1.5e-5, 5 epochs + Dev curve)" `
        "$SupDir\train_summary.json" `
        @("-m", "src.semi_supervised.train_qlora_colqwen",
          "--config", "configs/experiment.yaml",
          "--mode", "sup_only",
          "--unlabeled-size", "0",
          "--epochs", "5",
          "--lr", "1.5e-5",
          "--grad-accum", "8",
          "--max-side", "512",
          "--seed", "42",
          "--eval-dev-every-epoch",
          "--eval-dev-levels", "severe",
          "--save-epoch-ckpts",
          "--save-best-dev",
          "--save-every-steps", "500",
          "--resume",
          "--run-name", "colqwen25_sup_only_u0_lr15_e5_s42")

    Run-Step "1b. Eval sup_only epoch_2 (lr=1.5e-5, bs=2)" `
        "results\semi_supervised_eval_p3_sup_only_u0_lr15_e2.csv" `
        @("-m", "src.semi_supervised.eval_adapted_colqwen",
          "--config", "configs/experiment.yaml",
          "--adapter", "$SupDir\epoch_2",
          "--tag", "p3_sup_only_u0_lr15_e2",
          "--batch-size", "2",
          "--overwrite")

    if (-not (Copy-If-Best-Is-Epoch2 "$SupDir\train_summary.json" "p3_sup_only_u0_lr15_e2" "p3_sup_only_u0_lr15_best")) {
        Run-Step "1c. Eval sup_only best_dev (lr=1.5e-5, bs=2)" `
            "results\semi_supervised_eval_p3_sup_only_u0_lr15_best.csv" `
            @("-m", "src.semi_supervised.eval_adapted_colqwen",
              "--config", "configs/experiment.yaml",
              "--adapter", "$SupDir\best_dev",
              "--tag", "p3_sup_only_u0_lr15_best",
              "--batch-size", "2",
              "--overwrite")
    }

    # ------------------------------------------------------------------
    # 2. cons_only NO ANCHOR (u=1000, lr=1.5e-5, lambda_q_cons=0.0, 2 epochs)
    # ------------------------------------------------------------------
    $NoAncDir = "artifacts_cache\semi_sup\checkpoints\colqwen25_cons_only_noanchor_u1000_lr15_s42"
    Run-Step "2a. Train cons_only NO-ANCHOR (u=1000, lr=1.5e-5, lq=0)" `
        "$NoAncDir\train_summary.json" `
        (@("-m", "src.semi_supervised.train_qlora_colqwen",
          "--config", "configs/experiment.yaml",
          "--mode", "cons_only",
          "--unlabeled-size", "1000",
          "--include-sources") + $DocSources + @(
          "--epochs", "2",
          "--lr", "1.5e-5",
          "--lambda-q-cons", "0.0",
          "--grad-accum", "8",
          "--max-side", "512",
          "--seed", "42",
          "--eval-dev-every-epoch",
          "--eval-dev-levels", "severe",
          "--save-every-steps", "500",
          "--resume",
          "--run-name", "colqwen25_cons_only_noanchor_u1000_lr15_s42"))

    Run-Step "2b. Eval cons_only NO-ANCHOR (u=1000, lr=1.5e-5, bs=2)" `
        "results\semi_supervised_eval_p3_cons_only_noanchor_u1000_lr15.csv" `
        @("-m", "src.semi_supervised.eval_adapted_colqwen",
          "--config", "configs/experiment.yaml",
          "--adapter", $NoAncDir,
          "--tag", "p3_cons_only_noanchor_u1000_lr15",
          "--batch-size", "2",
          "--overwrite")

    # ------------------------------------------------------------------
    # 3. cons_only (u=1000, lr=1.5e-5, 5 epochs + Dev convergence curve)
    # ------------------------------------------------------------------
    $Cons1kDir = "artifacts_cache\semi_sup\checkpoints\colqwen25_cons_only_u1000_lr15_e5_s42"
    Run-Step "3a. Train cons_only (u=1000, lr=1.5e-5, 5 epochs + Dev curve)" `
        "$Cons1kDir\train_summary.json" `
        (@("-m", "src.semi_supervised.train_qlora_colqwen",
          "--config", "configs/experiment.yaml",
          "--mode", "cons_only",
          "--unlabeled-size", "1000",
          "--include-sources") + $DocSources + @(
          "--epochs", "5",
          "--lr", "1.5e-5",
          "--grad-accum", "8",
          "--max-side", "512",
          "--seed", "42",
          "--eval-dev-every-epoch",
          "--eval-dev-levels", "severe",
          "--save-epoch-ckpts",
          "--save-best-dev",
          "--save-every-steps", "500",
          "--resume",
          "--run-name", "colqwen25_cons_only_u1000_lr15_e5_s42"))

    Run-Step "3b. Eval cons_only u=1000 epoch_2 (lr=1.5e-5, bs=2)" `
        "results\semi_supervised_eval_p3_cons_only_u1000_lr15_e2.csv" `
        @("-m", "src.semi_supervised.eval_adapted_colqwen",
          "--config", "configs/experiment.yaml",
          "--adapter", "$Cons1kDir\epoch_2",
          "--tag", "p3_cons_only_u1000_lr15_e2",
          "--batch-size", "2",
          "--overwrite")

    if (-not (Copy-If-Best-Is-Epoch2 "$Cons1kDir\train_summary.json" "p3_cons_only_u1000_lr15_e2" "p3_cons_only_u1000_lr15_best")) {
        Run-Step "3c. Eval cons_only u=1000 best_dev (lr=1.5e-5, bs=2)" `
            "results\semi_supervised_eval_p3_cons_only_u1000_lr15_best.csv" `
            @("-m", "src.semi_supervised.eval_adapted_colqwen",
              "--config", "configs/experiment.yaml",
              "--adapter", "$Cons1kDir\best_dev",
              "--tag", "p3_cons_only_u1000_lr15_best",
              "--batch-size", "2",
              "--overwrite")
    }

    # ------------------------------------------------------------------
    # 4. pseudo_only (u=1000, lr=1.5e-5, 2 epochs - no redundant Dev eval)
    # ------------------------------------------------------------------
    $PsDir = "artifacts_cache\semi_sup\checkpoints\colqwen25_pseudo_only_u1000_lr15_s42"
    Run-Step "4a. Train pseudo_only (u=1000, lr=1.5e-5, 2 epochs)" `
        "$PsDir\train_summary.json" `
        (@("-m", "src.semi_supervised.train_qlora_colqwen",
          "--config", "configs/experiment.yaml",
          "--mode", "pseudo_only",
          "--unlabeled-size", "1000",
          "--include-sources") + $DocSources + @(
          "--epochs", "2",
          "--lr", "1.5e-5",
          "--grad-accum", "8",
          "--max-side", "512",
          "--seed", "42",
          "--save-every-steps", "500",
          "--resume",
          "--run-name", "colqwen25_pseudo_only_u1000_lr15_s42"))

    Run-Step "4b. Eval pseudo_only (u=1000, lr=1.5e-5, bs=2)" `
        "results\semi_supervised_eval_p3_pseudo_only_u1000_lr15.csv" `
        @("-m", "src.semi_supervised.eval_adapted_colqwen",
          "--config", "configs/experiment.yaml",
          "--adapter", $PsDir,
          "--tag", "p3_pseudo_only_u1000_lr15",
          "--batch-size", "2",
          "--overwrite")

    # ------------------------------------------------------------------
    # 5. full (u=1000, lr=1.5e-5, 2 epochs - no redundant Dev eval)
    # ------------------------------------------------------------------
    $FullDir = "artifacts_cache\semi_sup\checkpoints\colqwen25_full_u1000_lr15_s42"
    Run-Step "5a. Train full (u=1000, lr=1.5e-5, 2 epochs)" `
        "$FullDir\train_summary.json" `
        (@("-m", "src.semi_supervised.train_qlora_colqwen",
          "--config", "configs/experiment.yaml",
          "--mode", "full",
          "--unlabeled-size", "1000",
          "--include-sources") + $DocSources + @(
          "--epochs", "2",
          "--lr", "1.5e-5",
          "--grad-accum", "8",
          "--max-side", "512",
          "--seed", "42",
          "--save-every-steps", "500",
          "--resume",
          "--run-name", "colqwen25_full_u1000_lr15_s42"))

    Run-Step "5b. Eval full (u=1000, lr=1.5e-5, bs=2)" `
        "results\semi_supervised_eval_p3_full_u1000_lr15.csv" `
        @("-m", "src.semi_supervised.eval_adapted_colqwen",
          "--config", "configs/experiment.yaml",
          "--adapter", $FullDir,
          "--tag", "p3_full_u1000_lr15",
          "--batch-size", "2",
          "--overwrite")

    # ------------------------------------------------------------------
    # 6. cons_only u=3750 2-epoch convergence verification (lr=1.5e-5)
    # ------------------------------------------------------------------
    $Doc3750E2 = "artifacts_cache\semi_sup\checkpoints\colqwen25_cons_only_doc3750_e2_lr15_s42"
    Run-Step "6a. Train cons_only u=3750 2-epoch convergence check (lr=1.5e-5)" `
        "$Doc3750E2\train_summary.json" `
        (@("-m", "src.semi_supervised.train_qlora_colqwen",
          "--config", "configs/experiment.yaml",
          "--mode", "cons_only",
          "--unlabeled-size", "3750",
          "--include-sources") + $DocSources + @(
          "--epochs", "2",
          "--sup-repeats", "2",
          "--lr", "1.5e-5",
          "--grad-accum", "8",
          "--max-side", "512",
          "--seed", "42",
          "--eval-dev-every-epoch",
          "--eval-dev-levels", "severe",
          "--save-epoch-ckpts",
          "--save-best-dev",
          "--save-every-steps", "1000",
          "--resume",
          "--run-name", "colqwen25_cons_only_doc3750_e2_lr15_s42"))

    Run-Step "6b. Eval cons_only u=3750 epoch_2 (lr=1.5e-5, bs=2)" `
        "results\semi_supervised_eval_p3_cons_only_doc3750_e2_lr15.csv" `
        @("-m", "src.semi_supervised.eval_adapted_colqwen",
          "--config", "configs/experiment.yaml",
          "--adapter", "$Doc3750E2\epoch_2",
          "--tag", "p3_cons_only_doc3750_e2_lr15",
          "--batch-size", "2",
          "--overwrite")
}

if ($Phase -eq "all" -or $Phase -eq "baselines") {
    # Re-enable online mode for BAAI/bge-m3 and PaddleOCR model downloads if not yet cached
    Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
    Remove-Item Env:TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue

    # ------------------------------------------------------------------
    # 7. Unified 8 GB P2b (Qwen2.5-VL-3B 4-bit OCR + BGE-M3 + DER)
    # ------------------------------------------------------------------
    Run-Step "7. Unified 8 GB P2b VLM-OCR + BGE-M3" `
        "artifacts_cache\rankings_p2b_severe.jsonl" `
        @("-m", "src.pipelines.p2b_vlm_ocr",
          "--config", "configs/experiment.yaml",
          "--levels", "clean", "mild", "severe",
          "--ocr-batch-size", "4")

    # ------------------------------------------------------------------
    # 8. Unified 8 GB B0 (BM25 + Clean-NoDiacritics causal ablation)
    # ------------------------------------------------------------------
    Run-Step "8. Unified 8 GB B0 BM25 + Diacritic-Stripping Ablation" `
        "artifacts_cache\rankings_p2b_clean_nodiacritics.jsonl" `
        @("-m", "src.pipelines.b0_bm25_and_ablations",
          "--config", "configs/experiment.yaml",
          "--source", "p2b")

    # ------------------------------------------------------------------
    # 9. Unified 8 GB P1 (PaddleOCR v3 + BGE-M3 + DER)
    # ------------------------------------------------------------------
    Run-Step "9. Unified 8 GB P1 PaddleOCR + BGE-M3" `
        "artifacts_cache\rankings_p1_severe.jsonl" `
        @("-m", "src.pipelines.p1_paddleocr",
          "--config", "configs/experiment.yaml",
          "--levels", "clean", "mild", "severe")

    # ------------------------------------------------------------------
    # 10. Unified 8 GB P4 Fusion (F-MM, F-Z, RRF-* using 8 GB P2b + 8 GB P3)
    # ------------------------------------------------------------------
    Run-Step "10. Unified 8 GB P4 Fusion Suite (P2b + P3)" `
        "artifacts_cache\rankings_combsum_zscore_severe.jsonl" `
        @("-m", "src.pipelines.p4_hybrid_rrf",
          "--config", "configs/experiment.yaml",
          "--ocr-branch", "p2b")

    # ------------------------------------------------------------------
    # 11. Unified 8 GB End-to-End QA ANLS (F-Z, P1, P2b on RTX 4060 8 GB)
    # ------------------------------------------------------------------
    Run-Step "11a. Unified 8 GB QA ANLS (F-Z + P3 + sup_only + AnchorPatch)" `
        "artifacts_cache\qa_outputs_open\combsum_zscore_severe_image.jsonl" `
        @("-m", "src.generation.eval_semisup_qa",
          "--config", "configs/experiment.yaml",
          "--tags", "combsum_zscore", "p3", "p3_sup_only_u0_lr15_best", "p3_cons_only_doc3750_e1",
          "--levels", "clean", "mild", "severe",
          "--batch-size", "2")

    Run-Step "11b. Unified 8 GB QA ANLS Native (P1, P2b)" `
        "artifacts_cache\qa_outputs_open\p2b_severe_native.jsonl" `
        @("-m", "src.generation.open_vlm_generator",
          "--config", "configs/experiment.yaml",
          "--pipelines", "p1", "p2b",
          "--levels", "clean", "mild", "severe",
          "--context-mode", "native")

    Run-Step "11c. Unified 8 GB QA ANLS Severe Image Control (P1, P2b)" `
        "artifacts_cache\qa_outputs_open\p2b_severe_image.jsonl" `
        @("-m", "src.generation.open_vlm_generator",
          "--config", "configs/experiment.yaml",
          "--pipelines", "p1", "p2b",
          "--levels", "severe",
          "--context-mode", "image")
}

Write-Log "ALL REQUESTED ADVISOR REVISION STEPS COMPLETED SUCCESSFULLY!"
