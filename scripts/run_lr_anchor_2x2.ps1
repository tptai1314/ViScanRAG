$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"

$Root = "D:\NCKH\TAIMMA2027\ViScanRAG\ViScanRAG"
Set-Location $Root

$LogFile = Join-Path $Root "logs\lr_anchor_2x2.log"
$DocSources = @("viinfographic_train", "viocrvqa_train", "vitextvqa_train")

function Run-Step {
    param([string]$Name, [string]$Marker, [string[]]$ArgsList)
    if ($Marker -and (Test-Path $Marker)) {
        Add-Content $LogFile "[$(Get-Date -Format 'HH:mm:ss')] SKIP: $Name"
        return
    }
    Add-Content $LogFile "[$(Get-Date -Format 'HH:mm:ss')] START: $Name"
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try {
        & python @ArgsList 2>&1 | ForEach-Object { Add-Content $LogFile "$_" }
        $rc = $LASTEXITCODE
    } finally { $ErrorActionPreference = $prev }
    if ($rc -ne 0) {
        Add-Content $LogFile "[$(Get-Date -Format 'HH:mm:ss')] FAILED ($rc): $Name"
        throw "Failed: $Name"
    }
    Add-Content $LogFile "[$(Get-Date -Format 'HH:mm:ss')] DONE: $Name"
}

# 1. Exact 2-epoch cosine anchored cons_only at lr=1.5e-5 (apples-to-apples vs noanchor_u1000_lr15)
$D1 = "artifacts_cache\semi_sup\checkpoints\colqwen25_cons_only_anchored_u1000_lr15_2ep_s42"
Run-Step "1a. Train anchored cons_only u=1000 lr=1.5e-5 (exact 2-ep cosine)" "$D1\train_summary.json" `
    (@("-m","src.semi_supervised.train_qlora_colqwen","--config","configs/experiment.yaml",
       "--mode","cons_only","--unlabeled-size","1000","--include-sources") + $DocSources + @(
       "--epochs","2","--lr","1.5e-5","--lambda-q-cons","1.0","--grad-accum","8","--max-side","512",
       "--seed","42","--eval-dev-every-epoch","--eval-dev-levels","severe","--save-every-steps","500","--resume",
       "--run-name","colqwen25_cons_only_anchored_u1000_lr15_2ep_s42"))

Run-Step "1b. Eval anchored cons_only u=1000 lr=1.5e-5 (2-ep)" "results\semi_supervised_eval_p3_cons_only_anchored_u1000_lr15_2ep.csv" `
    @("-m","src.semi_supervised.eval_adapted_colqwen","--config","configs/experiment.yaml",
      "--adapter",$D1,"--tag","p3_cons_only_anchored_u1000_lr15_2ep","--batch-size","2","--overwrite")

# 2. Exact 2-epoch cosine anchored cons_only at lr=1e-4 (apples-to-apples vs unanchored collapse at lr=1e-4!)
$D2 = "artifacts_cache\semi_sup\checkpoints\colqwen25_cons_only_anchored_u1000_lr1e4_2ep_s42"
Run-Step "2a. Train anchored cons_only u=1000 lr=1e-4 (exact 2-ep cosine)" "$D2\train_summary.json" `
    (@("-m","src.semi_supervised.train_qlora_colqwen","--config","configs/experiment.yaml",
       "--mode","cons_only","--unlabeled-size","1000","--include-sources") + $DocSources + @(
       "--epochs","2","--lr","1e-4","--lambda-q-cons","1.0","--grad-accum","8","--max-side","512",
       "--seed","42","--eval-dev-every-epoch","--eval-dev-levels","severe","--save-every-steps","500","--resume",
       "--run-name","colqwen25_cons_only_anchored_u1000_lr1e4_2ep_s42"))

Run-Step "2b. Eval anchored cons_only u=1000 lr=1e-4 (2-ep)" "results\semi_supervised_eval_p3_cons_only_anchored_u1000_lr1e4_2ep.csv" `
    @("-m","src.semi_supervised.eval_adapted_colqwen","--config","configs/experiment.yaml",
      "--adapter",$D2,"--tag","p3_cons_only_anchored_u1000_lr1e4_2ep","--batch-size","2","--overwrite")

Add-Content $LogFile "[$(Get-Date -Format 'HH:mm:ss')] ALL 2x2 LR-ANCHOR ABLATIONS COMPLETED!"
