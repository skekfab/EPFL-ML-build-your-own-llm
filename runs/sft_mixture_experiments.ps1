param(
    [string]$BaseTag = "d12_baseline",
    [int]$Steps = 85,
    [int]$BatchSize = 256,
    [int]$DeviceBatchSize = 32,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Get-Location).Path
$BaseDir = if ($env:NANOCHAT_BASE_DIR) {
    $env:NANOCHAT_BASE_DIR
} else {
    Join-Path $env:USERPROFILE ".cache\nanochat"
}

$CheckpointDir = Join-Path $BaseDir "base_checkpoints\$BaseTag"
$ResultsDir = Join-Path $ProjectRoot "results\sft_mixtures"

if (!(Test-Path ".\scripts\chat_sft.py")) {
    throw "Run this script from the project root."
}

# A dry run must not require an existing checkpoint.
if (!$DryRun) {
    if (!(Test-Path $CheckpointDir)) {
        throw "Checkpoint not found: $CheckpointDir"
    }

    $ModelFiles = Get-ChildItem $CheckpointDir -Filter "model_*.pt"
    if (!$ModelFiles) {
        throw "No model checkpoint found in $CheckpointDir"
    }
}

$env:PYTHONPATH = $ProjectRoot
New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null

$Experiments = @(
    @{
        Name = "baseline"
        Mixture = "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
    },
    @{
        Name = "math"
        Mixture = "gsm8k:1,tinygsm:1"
    },
    @{
        Name = "code"
        Mixture = "mbpp:1,tinygsm:0.5"
    }
)

Write-Host "`nSFT MIXTURE EXPERIMENTS" -ForegroundColor Cyan
Write-Host "Base checkpoint: $BaseTag"
Write-Host "Steps: $Steps"
Write-Host "Batch size: $BatchSize"

foreach ($Experiment in $Experiments) {

    $Name = $Experiment.Name
    $Mixture = $Experiment.Mixture
    $OutputTag = "${BaseTag}_sft_${Name}"
    $EvaluationFile = Join-Path $ResultsDir "$Name.json"

    Write-Host "`nExperiment: $Name" -ForegroundColor Cyan
    Write-Host "Mixture: $Mixture"

    $TrainArgs = @(
        "-m", "scripts.chat_sft",
        "--source=base",
        "--model-tag=$BaseTag",
        "--output-tag=$OutputTag",
        "--mixture=$Mixture",
        "--num-iterations=$Steps",
        "--batch-size=$BatchSize",
        "--device-batch-size=$DeviceBatchSize",
        "--max-seq-len=1024",
        "--val-every=0",
        "--save-every=-1"
    )

    $EvalArgs = @(
        "-m", "scripts.evaluate",
        "--model=sft:$OutputTag",
        "--output=$EvaluationFile"
    )

    if ($DryRun) {
        Write-Host "[DRY RUN] python $($TrainArgs -join ' ')"
        Write-Host "[DRY RUN] python $($EvalArgs -join ' ')"
        continue
    }

    Write-Host "Training $Name..." -ForegroundColor Yellow
    & python @TrainArgs

    if ($LASTEXITCODE -ne 0) {
        throw "Training failed: $Name"
    }

    Write-Host "Evaluating $Name..." -ForegroundColor Yellow
    & python @EvalArgs

    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation failed: $Name"
    }
}

Write-Host "`nExperiments completed." -ForegroundColor Green
Write-Host "Results: $ResultsDir"