$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "D:\NCKH\TAIMMA2027\ViScanRAG\ViScanRAG"
$env:HF_HUB_DISABLE_XET = "1"
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

$Root = "D:\NCKH\TAIMMA2027\ViScanRAG\ViScanRAG"
Set-Location $Root

$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$LogFile = Join-Path $LogDir "unified_gpu_finish.log"
$PaddlePy = Join-Path $Root ".venv_paddle\Scripts\python.exe"
$DocSources = @("viinfographic_train", "viocrvqa_train", "vitextvqa_train")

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
        [string]$Exe,
        [string[]]$CommandArgs
    )
    if ($DoneMarker -and (Test-Path $DoneMarker)) {
        Write-Log "SKIP (already done: $DoneMarker): $StepName"
        return
    }
    Write-Log "START: $StepName"
    Write-Log "CMD: $Exe $($CommandArgs -join ' ')"
    $t0 = Get-Date
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Exe @CommandArgs 2>&1 | ForEach-Object {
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

Write-Log "========================================================================="
Write-Log "UNIFIED 8 GB RTX 4060 GPU FINISH QUEUE (2x2 LR x Anchor + P1 GPU + QA)"
Write-Log "========================================================================="

# 1a/1b. Exact 2-epoch cosine anchored cons_only at lr=1.5e-5
$D1 = "artifacts_cache\semi_sup\checkpoints\colqwen25_cons_only_anchored_u1000_lr15_2ep_s42"
Run-Step "1a. Train anchored cons_only u=1000 lr=1.5e-5 (2-ep cosine)" "$D1\train_summary.json" "python" `
    (@("-m","src.semi_supervised.train_qlora_colqwen","--config","configs/experiment.yaml",
       "--mode","cons_only","--unlabeled-size","1000","--include-sources") + $DocSources + @(
       "--epochs","2","--lr","1.5e-5","--lambda-q-cons","1.0","--grad-accum","8","--max-side","512",
       "--seed","42","--save-every-steps","500","--resume",
       "--run-name","colqwen25_cons_only_anchored_u1000_lr15_2ep_s42"))

Run-Step "1b. Eval anchored cons_only u=1000 lr=1.5e-5 (2-ep)" "results\semi_supervised_eval_p3_cons_only_anchored_u1000_lr15_2ep.csv" "python" `
    @("-m","src.semi_supervised.eval_adapted_colqwen","--config","configs/experiment.yaml",
      "--adapter",$D1,"--tag","p3_cons_only_anchored_u1000_lr15_2ep","--batch-size","2","--overwrite")

# 2a/2b. Exact 2-epoch cosine anchored cons_only at lr=1e-4 (skip redundant per-epoch Dev eval -> saves ~20m!)
$D2 = "artifacts_cache\semi_sup\checkpoints\colqwen25_cons_only_anchored_u1000_lr1e4_2ep_s42"
Run-Step "2a. Train anchored cons_only u=1000 lr=1e-4 (2-ep cosine, fast)" "$D2\train_summary.json" "python" `
    (@("-m","src.semi_supervised.train_qlora_colqwen","--config","configs/experiment.yaml",
       "--mode","cons_only","--unlabeled-size","1000","--include-sources") + $DocSources + @(
       "--epochs","2","--lr","1e-4","--lambda-q-cons","1.0","--grad-accum","8","--max-side","512",
       "--seed","42","--save-every-steps","500","--resume",
       "--run-name","colqwen25_cons_only_anchored_u1000_lr1e4_2ep_s42"))

Run-Step "2b. Eval anchored cons_only u=1000 lr=1e-4 (2-ep)" "results\semi_supervised_eval_p3_cons_only_anchored_u1000_lr1e4_2ep.csv" "python" `
    @("-m","src.semi_supervised.eval_adapted_colqwen","--config","configs/experiment.yaml",
      "--adapter",$D2,"--tag","p3_cons_only_anchored_u1000_lr1e4_2ep","--batch-size","2","--overwrite")

# 3. P1 PaddleOCR on RTX 4060 GPU via isolated .venv_paddle (resumes from 920+ cached Clean images!)
Run-Step "3a. P1 PaddleOCR GPU OCR (clean/mild/severe, RTX 4060)" "artifacts_cache\rankings_p1_severe.jsonl" $PaddlePy `
    @("-m","src.pipelines.p1_paddleocr","--config","configs/experiment.yaml",
      "--levels","clean","mild","severe","--use-gpu","--ocr-only")

# 4. P1 BGE-M3 Retrieval + DER on RTX 4060 GPU (uses cached OCR JSONs)
Run-Step "3b. P1 BGE-M3 Retrieval + DER (RTX 4060)" "artifacts_cache\rankings_p1_severe.jsonl" "python" `
    @("-m","src.pipelines.p1_paddleocr","--config","configs/experiment.yaml",
      "--levels","clean","mild","severe")

# 5. Refresh Unified 8 GB Retrieval Summary (P1 + P2b + P3 + Fusion)
Run-Step "4. Refresh Unified 8 GB Retrieval Summary" "" "python" `
    @("-m","src.pipelines.p4_hybrid_rrf","--config","configs/experiment.yaml","--ocr-branch","p2b")

# 6. P1 End-to-End QA (Severe Image Control + Clean/Mild/Severe Native Text)
Run-Step "5a. QA-P1-Img Severe Image Control (batched + cached)" "artifacts_cache\qa_outputs_open\p1_severe_image.jsonl" "python" `
    @("-m","src.generation.eval_semisup_qa","--config","configs/experiment.yaml",
      "--tags","p1","--levels","severe","--batch-size","2")

Run-Step "5b. QA-P1-Native Text QA (batched bs=8)" "artifacts_cache\qa_outputs_open\p1_severe_native.jsonl" "python" `
    @("-m","src.generation.open_vlm_generator","--config","configs/experiment.yaml",
      "--pipelines","p1","--levels","clean","mild","severe","--context-mode","native")

Write-Log "ALL UNIFIED 8 GB GPU EXPERIMENTS (2x2 + P1 + QA) COMPLETED 100%!"
