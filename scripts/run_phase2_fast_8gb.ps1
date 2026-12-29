$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "D:\NCKH\TAIMMA2027\ViScanRAG\ViScanRAG"
$env:HF_HUB_DISABLE_XET = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
Remove-Item Env:TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue

$Root = "D:\NCKH\TAIMMA2027\ViScanRAG\ViScanRAG"
Set-Location $Root

$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$LogFile = Join-Path $LogDir "phase2_fast_8gb.log"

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

Write-Log "========================================================================="
Write-Log "PHASE 2 OPTION-2 TURBO (GPU P2b bs=8 || 2w->6w OMP=1 CPU P1 -> Fusion/QA)"
Write-Log "========================================================================="

# 1. Spawn gentle 2-worker OMP=1 CPU P1 while P2b runs on GPU (only 10% CPU, zero GPU slowdown!)
$p1Proc = $null
if (-not (Test-Path "artifacts_cache\rankings_p1_severe.jsonl")) {
    Write-Log "SPAWN 2-WORKER OMP=1 LOW-PRIO CPU P1 OCR (parallel with GPU P2b)..."
    $p1Proc = Start-Process -FilePath "python" `
        -ArgumentList "scripts/run_p1_ocr_parallel_cpu.py", "--config", "configs/experiment.yaml", "--levels", "clean", "mild", "severe", "--workers", "2" `
        -WorkingDirectory $Root `
        -NoNewWindow `
        -PassThru `
        -RedirectStandardOutput "$LogDir\p1_cpu_stdout.log" `
        -RedirectStandardError "$LogDir\p1_cpu_stderr.log"
    Write-Log "P1 2-Worker CPU Parent PID = $($p1Proc.Id)"
}

# 2. Finish remaining P2b GPU OCR (adaptive bs=8, resumes from 1,628/3,276 cached!) + BGE-M3
Run-Step "P2b. Unified 8 GB VLM-OCR (adaptive bs=8) + BGE-M3" `
    "artifacts_cache\rankings_p2b_severe.jsonl" `
    @("-m", "src.pipelines.p2b_vlm_ocr",
      "--config", "configs/experiment.yaml",
      "--levels", "clean", "mild", "severe",
      "--ocr-batch-size", "8")

# 3. Run B0 (BM25 + NoDiac), P4 Fusion, and all P2b/F-Z/AnchorPatch QA immediately!
Run-Step "B0. Unified 8 GB BM25 + Diacritic-Stripping Ablation" `
    "artifacts_cache\rankings_p2b_clean_nodiacritics.jsonl" `
    @("-m", "src.pipelines.b0_bm25_and_ablations",
      "--config", "configs/experiment.yaml",
      "--source", "p2b")

Run-Step "P4. Unified 8 GB Fusion Suite (8 GB P2b + 8 GB P3)" `
    "artifacts_cache\rankings_combsum_zscore_severe.jsonl" `
    @("-m", "src.pipelines.p4_hybrid_rrf",
      "--config", "configs/experiment.yaml",
      "--ocr-branch", "p2b")

Run-Step "QA-Visual. Unified 8 GB Batched QA (F-Z, P3, sup_only_lr15, AnchorPatch)" `
    "artifacts_cache\qa_outputs_open\combsum_zscore_severe_image.jsonl" `
    @("-m", "src.generation.eval_semisup_qa",
      "--config", "configs/experiment.yaml",
      "--tags", "combsum_zscore", "p3", "p3_sup_only_u0_lr15_best", "p3_cons_only_doc3750_e1",
      "--levels", "clean", "mild", "severe",
      "--batch-size", "2")

Run-Step "QA-P2b-Img. Unified 8 GB Severe Image Control (P2b, batched + cached)" `
    "artifacts_cache\qa_outputs_open\p2b_severe_image.jsonl" `
    @("-m", "src.generation.eval_semisup_qa",
      "--config", "configs/experiment.yaml",
      "--tags", "p2b",
      "--levels", "severe",
      "--batch-size", "2")

Run-Step "QA-P2b-Native. Unified 8 GB Native Text QA (P2b, batched bs=8)" `
    "artifacts_cache\qa_outputs_open\p2b_severe_native.jsonl" `
    @("-m", "src.generation.open_vlm_generator",
      "--config", "configs/experiment.yaml",
      "--pipelines", "p2b",
      "--levels", "clean", "mild", "severe",
      "--context-mode", "native")

# 4. GPU work is done -> stop gentle 2-worker P1 and boost to 6-worker OMP=1 CPU P1 (3x faster on 20 cores!)
if ($null -ne $p1Proc -and -not $p1Proc.HasExited) {
    Write-Log "GPU P2b/QA done -> switching P1 CPU from 2 workers to 6 workers (3x boost)..."
    Stop-Process -Id $p1Proc.Id -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 3
}

Run-Step "P1-OCR-6W. Finish P1 PaddleOCR with 6 OMP=1 CPU workers" `
    "artifacts_cache\rankings_p1_severe.jsonl" `
    @("scripts/run_p1_ocr_parallel_cpu.py",
      "--config", "configs/experiment.yaml",
      "--levels", "clean", "mild", "severe",
      "--workers", "6")

Run-Step "P1. Unified 8 GB PaddleOCR BGE-M3 Retrieval + DER" `
    "artifacts_cache\rankings_p1_severe.jsonl" `
    @("-m", "src.pipelines.p1_paddleocr",
      "--config", "configs/experiment.yaml",
      "--levels", "clean", "mild", "severe")

Run-Step "P4-Full. Refresh Unified 8 GB Retrieval Summary (P1+P2b+P3+Fusion)" `
    "" `
    @("-m", "src.pipelines.p4_hybrid_rrf",
      "--config", "configs/experiment.yaml",
      "--ocr-branch", "p2b")

Run-Step "QA-P1-Img. Unified 8 GB Severe Image Control (P1, batched + cached)" `
    "artifacts_cache\qa_outputs_open\p1_severe_image.jsonl" `
    @("-m", "src.generation.eval_semisup_qa",
      "--config", "configs/experiment.yaml",
      "--tags", "p1",
      "--levels", "severe",
      "--batch-size", "2")

Run-Step "QA-P1-Native. Unified 8 GB Native Text QA (P1, batched bs=8)" `
    "artifacts_cache\qa_outputs_open\p1_severe_native.jsonl" `
    @("-m", "src.generation.open_vlm_generator",
      "--config", "configs/experiment.yaml",
      "--pipelines", "p1",
      "--levels", "clean", "mild", "severe",
      "--context-mode", "native")

Write-Log "ALL OPTION-2 UNIFIED 8 GB EXPERIMENTS COMPLETED SUCCESSFULLY!"
