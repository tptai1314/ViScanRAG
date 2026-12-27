param(
    [int[]]$Sizes = @(500, 1000, 2500, 5000),
    [string]$Mode = "cons_only",
    [int]$Epochs = 2,
    [double]$SupUnlabRatio = 0.25,
    [int]$Seed = 42,
    [int]$MaxSide = 512,
    [switch]$CleanRawZips,
    [switch]$Resume,
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

New-Item -ItemType Directory -Path "logs" -Force | Out-Null
$LogFile = Join-Path $Root "logs\scaling_overnight.log"
$StatusFile = Join-Path $Root "logs\scaling_status.txt"
$MaxImages = ($Sizes | Measure-Object -Maximum).Maximum

# Keep Windows awake (no standby/sleep while plugged in; no Admin required)
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class PowerKeepAwake {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
    public const uint ES_CONTINUOUS = 0x80000000;
    public const uint ES_SYSTEM_REQUIRED = 0x00000001;
}
"@ -ErrorAction SilentlyContinue

function Write-Status([string]$Msg) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$ts] $Msg"
    Write-Host $line -ForegroundColor Cyan
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
    Set-Content -Path $StatusFile -Value $line -Encoding UTF8
}

function Invoke-LoggedStep([string]$StepName, [string[]]$CmdArgs) {
    Write-Status "START: $StepName"
    $cmdDisplay = "python " + ($CmdArgs -join " ")
    Add-Content -Path $LogFile -Value ">>> $cmdDisplay" -Encoding UTF8
    if ($DryRun) {
        Write-Host "[DRY-RUN] $cmdDisplay" -ForegroundColor Yellow
        Write-Status "DONE (dry-run): $StepName"
        return
    }
    $t0 = Get-Date
    & python @CmdArgs 2>&1 | ForEach-Object {
        $txt = $_.ToString()
        Write-Host $txt
        Add-Content -Path $LogFile -Value $txt -Encoding UTF8
    }
    $rc = $LASTEXITCODE
    $elapsed = [math]::Round(((Get-Date) - $t0).TotalMinutes, 2)
    if ($rc -ne 0) {
        Write-Status "FAILED (exit=$rc, ${elapsed}m): $StepName"
        throw "Step failed: $StepName (exit code $rc)"
    }
    Write-Status "DONE (${elapsed}m): $StepName"
}

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

try {
    [PowerKeepAwake]::SetThreadExecutionState([PowerKeepAwake]::ES_CONTINUOUS -bor [PowerKeepAwake]::ES_SYSTEM_REQUIRED) | Out-Null
    Write-Status "Overnight scaling started | Sizes=$($Sizes -join ',') | Mode=$Mode | MaxImages=$MaxImages | Resume=$Resume"

    # Step 1: Rebuild 1,092 benchmark pages (clean/mild/severe seed=42)
    $cleanPages = (Get-ChildItem "data\pages\clean" -Recurse -File -ErrorAction SilentlyContinue | Measure-Object).Count
    if ($Resume -and $cleanPages -ge 1092 -and (Test-Path "data\pages\severe")) {
        Write-Status "SKIP Step 1 (benchmark pages already present: $cleanPages)"
    } else {
        Invoke-LoggedStep "Step 1: rebuild_pages (1,092 benchmark images)" @("-m", "src.data.rebuild_pages")
        if ($CleanRawZips -and -not $DryRun) {
            Remove-Item "data\external\viocrvqa\images.zip", "data\external\vitextvqa\images.zip" -ErrorAction SilentlyContinue
            Write-Status "Cleaned raw external images.zip files"
        }
    }

    # Step 2: Build compact --on-the-fly unlabeled pool
    Invoke-LoggedStep "Step 2: unlabeled pool ($MaxImages imgs, on-the-fly)" @(
        "scripts/run_semi_supervised_8gb.py",
        "--stage", "unlabeled",
        "--sources", "viinfographic_train", "openvivqa_train", "viocrvqa_train", "vitextvqa_train",
        "--max-images", "$MaxImages",
        "--on-the-fly"
    )

    # Step 3: Extract frozen Teacher embeddings (--skip-pseudo for cons_only)
    $teacherArgs = @(
        "scripts/run_semi_supervised_8gb.py",
        "--stage", "teacher",
        "--max-images", "$MaxImages",
        "--max-side", "$MaxSide"
    )
    if ($Mode -eq "cons_only") { $teacherArgs += "--skip-pseudo" }
    Invoke-LoggedStep "Step 3: teacher embeddings ($MaxImages imgs)" $teacherArgs

    # Avoid midnight Wi-Fi hiccups once HF weights/processor are cached locally
    if (-not $DryRun) {
        $env:HF_HUB_OFFLINE = "1"
        $env:TRANSFORMERS_OFFLINE = "1"
        Write-Status "Enabled HF_HUB_OFFLINE=1 for training & evaluation steps"
    }

    # Step 4: Train + Eval scaling milestones one by one
    foreach ($sz in $Sizes) {
        $effU = if ($Mode -eq "sup_only") { 0 } else { $sz }
        $runName = "colqwen25_${Mode}_u${effU}_s${Seed}"
        $ckptDir = "artifacts_cache\semi_sup\checkpoints\$runName"
        $evalTag = if ($Seed -eq 42) { "p3_${Mode}_u${effU}" } else { "p3_${Mode}_u${effU}_s${Seed}" }
        $evalDoneMarker = Join-Path $ckptDir ".scaling_r${SupUnlabRatio}_eval.done"

        if ($Resume -and (Test-Path $evalDoneMarker)) {
            Write-Status "SKIP milestone u=$effU (marker exists: $evalDoneMarker)"
            continue
        }

        if ($Resume -and (Test-Path (Join-Path $ckptDir "adapter_model.safetensors")) -and (Test-Path (Join-Path $ckptDir "train_summary.json"))) {
            Write-Status "SKIP train u=$effU (checkpoint already complete)"
        } else {
            $trainCmd = @(
                "-m", "src.semi_supervised.train_qlora_colqwen",
                "--config", "configs/experiment.yaml",
                "--mode", "$Mode",
                "--unlabeled-size", "$effU",
                "--epochs", "$Epochs",
                "--grad-accum", "8",
                "--max-side", "$MaxSide",
                "--sup-unlab-ratio", "$SupUnlabRatio",
                "--save-every-steps", "1000",
                "--seed", "$Seed",
                "--run-name", "$runName"
            )
            if ($Resume) { $trainCmd += "--resume" }
            Invoke-LoggedStep "Step 4a: Train $Mode u=$effU (epochs=$Epochs, ratio=$SupUnlabRatio)" $trainCmd
        }

        $evalCmd = @(
            "-m", "src.semi_supervised.eval_adapted_colqwen",
            "--config", "configs/experiment.yaml",
            "--adapter", "$ckptDir",
            "--tag", "$evalTag"
        )
        if (-not $Resume) { $evalCmd += "--overwrite" }
        Invoke-LoggedStep "Step 4b: Eval $Mode u=$effU ($evalTag)" $evalCmd

        if (-not $DryRun) {
            Set-Content -Path $evalDoneMarker -Value (Get-Date).ToString("o") -Encoding UTF8
        }
    }

    Write-Status "ALL DONE! Check results\semi_supervised_eval_*.csv"
} finally {
    [PowerKeepAwake]::SetThreadExecutionState([PowerKeepAwake]::ES_CONTINUOUS) | Out-Null
    $env:HF_HUB_OFFLINE = $null
    $env:TRANSFORMERS_OFFLINE = $null
}
