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
$LogFile = Join-Path $LogDir "q1_compact_8gb.log"
$DocSources = @("viinfographic_train", "viocrvqa_train", "vitextvqa_train")

function Write-Log {
    param([string]$Msg)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $Msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

function Run-Step {
    param([string]$StepName, [string]$DoneMarker, [string[]]$CommandArgs)
    if ($DoneMarker -and (Test-Path $DoneMarker)) {
        Write-Log "SKIP (already done: $DoneMarker): $StepName"
        return
    }
    Write-Log "START: $StepName"
    Write-Log "CMD: python $($CommandArgs -join ' ')"
    $t0 = Get-Date
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & python @CommandArgs 2>&1 | ForEach-Object {
            $txt = "$_"
            Write-Host $txt
            Add-Content -Path $LogFile -Value $txt -Encoding UTF8
        }
        $rc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
    $elapsed = [math]::Round(((Get-Date) - $t0).TotalMinutes, 2)
    if ($rc -ne 0) {
        Write-Log "FAILED (exit=$rc, ${elapsed}m): $StepName"
        throw "Step failed: $StepName (exit code $rc)"
    }
    Write-Log "DONE (${elapsed}m): $StepName"
}

Write-Log "========================================================================="
Write-Log "Q1 COMPACT TURBO SUITE (ZERO GPU IDLE: PREFETCH || GPU CACHED-FIRST)"
Write-Log "========================================================================="

# 0. Background network prefetch of lightweight SigLIP-2-base (~600MB) + ColSmol-500M (~1GB)
#    while GPU IMMEDIATELY starts Q1-2 using already-cached Qwen2.5-VL-3B!
Write-Log "SPAWN background HF prefetch (siglip2-base + colSmol-500M) while GPU runs Q1-2..."
$prefetchProc = Start-Process -FilePath "python" `
    -ArgumentList "-c", "from huggingface_hub import snapshot_download; [snapshot_download(m) for m in ['google/siglip2-base-patch16-384', 'vidore/colSmol-500M']]; print('PREFETCH_DONE')" `
    -WorkingDirectory $Root `
    -NoNewWindow `
    -PassThru `
    -RedirectStandardOutput "$LogDir\q1_prefetch_stdout.log" `
    -RedirectStandardError "$LogDir\q1_prefetch_stderr.log"

# 1. IMMEDIATELY ENGAGE GPU: Degradation-Adapted QLoRA Reader (Qwen2.5-VL-3B, cached! ~30-35 min)
Run-Step "Q1-1. Degradation-Adapted QLoRA Reader (Severe QA ANLS)" `
    "results\q1_adapted_reader_severe_qa.csv" `
    @("-m", "src.generation.adapt_reader_severe_qa", "--config", "configs/experiment.yaml", "--epochs", "3", "--lr", "1e-4", "--batch-size", "2")

# Wait for lightweight prefetch if somehow still finishing
if ($null -ne $prefetchProc -and -not $prefetchProc.HasExited) {
    Write-Log "Waiting briefly for background prefetch to finish..."
    $prefetchProc.WaitForExit()
}

# 2. Single-Vector Visual Baseline (SigLIP-2 Base 384, bs=32, ~2-3 min!)
Run-Step "Q1-2. Single-Vector Visual Baseline (SigLIP-2 Base 384, bs=32)" `
    "results\q1_single_vector_siglip2.csv" `
    @("-m", "src.pipelines.eval_single_vector_visual", "--config", "configs/experiment.yaml", "--model", "google/siglip2-base-patch16-384", "--batch-size", "32")

# 3. Second Late-Interaction Backbone Generalization (ColSmol-500M, batched bs=4, ~25-30 min!)
Run-Step "Q1-3. Backbone #2 Generalization (ColSmol-500M ZS + sup_only + AnchorPatch)" `
    "results\q1_colsmol_anchorpatch_u1000.csv" `
    @("-m", "src.semi_supervised.run_colsmol_generalization", "--config", "configs/experiment.yaml", "--unlabeled-size", "1000")

# 4. Large-Scale No-Anchor Control at u=3,750 (unified lr=1.5e-5, 1 ep, R_dev=2, s42, ~75 min)
$D_NOANC = "artifacts_cache\semi_sup\checkpoints\colqwen25_cons_only_noanchor_doc3750_e1_s42"
Run-Step "Q1-4a. Train No-Anchor u=3,750 (lr=1.5e-5, 1 ep, R_dev=2, s42)" "$D_NOANC\train_summary.json" `
    (@("-m","src.semi_supervised.train_qlora_colqwen","--config","configs/experiment.yaml",
       "--mode","cons_only","--unlabeled-size","3750","--include-sources") + $DocSources + @(
       "--epochs","1","--sup-repeats","2","--lr","1.5e-5","--lambda-q-cons","0.0","--grad-accum","8","--max-side","512",
       "--seed","42","--save-every-steps","500","--resume",
       "--run-name","colqwen25_cons_only_noanchor_doc3750_e1_s42"))

Run-Step "Q1-4b. Eval No-Anchor u=3,750" "results\semi_supervised_eval_p3_cons_only_noanchor_doc3750_e1.csv" `
    @("-m","src.semi_supervised.eval_adapted_colqwen","--config","configs/experiment.yaml",
      "--adapter",$D_NOANC,"--tag","p3_cons_only_noanchor_doc3750_e1","--batch-size","2","--overwrite")

# 5. Clean 4-Point Query Anchor Sensitivity: lambda_q in {0.0, 0.25, 1.0, 2.0} (only 0.25 & 2.0 new -> ~2h!)
foreach ($lq in @("0.25", "2.0")) {
    $lqTag = $lq -replace '\.', 'p'
    $D_LQ = "artifacts_cache\semi_sup\checkpoints\colqwen25_cons_only_lq${lqTag}_u1000_lr15_2ep_s42"
    Run-Step "Q1-5a. Train lambda_q=$lq (u=1000, lr=1.5e-5, 2 ep)" "$D_LQ\train_summary.json" `
        (@("-m","src.semi_supervised.train_qlora_colqwen","--config","configs/experiment.yaml",
           "--mode","cons_only","--unlabeled-size","1000","--include-sources") + $DocSources + @(
           "--epochs","2","--lr","1.5e-5","--lambda-q-cons",$lq,"--grad-accum","8","--max-side","512",
           "--seed","42","--save-every-steps","500","--resume",
           "--run-name","colqwen25_cons_only_lq${lqTag}_u1000_lr15_2ep_s42"))

    Run-Step "Q1-5b. Eval lambda_q=$lq" "results\semi_supervised_eval_p3_cons_only_lq${lqTag}_u1000_lr15_2ep.csv" `
        @("-m","src.semi_supervised.eval_adapted_colqwen","--config","configs/experiment.yaml",
          "--adapter",$D_LQ,"--tag","p3_cons_only_lq${lqTag}_u1000_lr15_2ep","--batch-size","2","--overwrite")
}

Write-Log "ALL Q1 COMPACT TURBO UPGRADE EXPERIMENTS COMPLETED 100%!"
