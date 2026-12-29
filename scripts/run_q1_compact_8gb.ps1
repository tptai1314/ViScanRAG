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
Write-Log "Q1 COMPACT UPGRADE SUITE (8 GB RTX 4060 UNIFIED ENVIRONMENT)"
Write-Log "========================================================================="

# 1. Single-Vector Visual Baseline (SigLIP-2 So400M Multilingual, ~5-10 min)
Run-Step "Q1-1. Single-Vector Visual Baseline (SigLIP-2 So400M)" `
    "results\q1_single_vector_siglip2.csv" `
    @("-m", "src.pipelines.eval_single_vector_visual", "--config", "configs/experiment.yaml", "--batch-size", "8")

# 2. Degradation-Adapted QLoRA Reader (Qwen2.5-VL-3B) -> Severe End-to-End QA ANLS (~35 min)
Run-Step "Q1-2. Degradation-Adapted QLoRA Reader (Severe QA ANLS)" `
    "results\q1_adapted_reader_severe_qa.csv" `
    @("-m", "src.generation.adapt_reader_severe_qa", "--config", "configs/experiment.yaml", "--epochs", "3", "--lr", "1e-4", "--batch-size", "2")

# 3. Second Late-Interaction Backbone Generalization (ColSmol-500M, ~50-60 min)
Run-Step "Q1-3. Backbone #2 Generalization (ColSmol-500M ZS + sup_only + AnchorPatch)" `
    "results\q1_colsmol_anchorpatch_u1000.csv" `
    @("-m", "src.semi_supervised.run_colsmol_generalization", "--config", "configs/experiment.yaml", "--unlabeled-size", "1000")

# 4. Large-Scale No-Anchor Control at u=3,750 (unified lr=1.5e-5, 1 ep, R_dev=2, s42, ~77 min)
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

# 5. Query Anchor Weight Sensitivity: lambda_q in {0.1, 0.5, 2.0} (0.0 & 1.0 already done! ~3h total)
foreach ($lq in @("0.1", "0.5", "2.0")) {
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

Write-Log "ALL Q1 COMPACT UPGRADE EXPERIMENTS COMPLETED 100%!"
