$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Checking CUDA..."
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); raise SystemExit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) { throw "CUDA is unavailable. Install/use a CUDA-enabled PyTorch build before running the GPU queue." }

$CampaignDate = Get-Date -Format "yyyy-MM-dd"

Write-Host "Running structured GPU campaign (groups 01-08)..."
python run_refined_queue.py `
  --campaign-date $CampaignDate `
  --gpu-fraction 0.25 `
  --cpus-per-client 2 `
  --groups 01_clean_baseline 02_poison_fraction 03_target_family 04_sign_flip_scale 05_training_hyperparams 06_alcmt_ablation 07_seed_stability 08_runtime
if ($LASTEXITCODE -ne 0) { throw "Experiment queue failed." }

Write-Host "Preparing alternate Dirichlet partitions for non-IID sensitivity..."
python prepare_non_iid_partitions.py
if ($LASTEXITCODE -ne 0) { throw "Non-IID partition preparation failed." }

Write-Host "Running non-IID sensitivity group..."
python run_refined_queue.py `
  --campaign-date $CampaignDate `
  --gpu-fraction 0.25 `
  --cpus-per-client 2 `
  --groups 09_non_iid
if ($LASTEXITCODE -ne 0) { throw "Non-IID experiment group failed." }

Write-Host "All structured experiments completed."
