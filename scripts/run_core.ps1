# Core version (plan weeks 1-5): data -> baselines -> 3 models -> evaluation.
# Run from the project folder:  powershell -ExecutionPolicy Bypass -File scripts\run_core.ps1
# Edit $Raw and $Epochs first. Run the --pilot step by hand once to choose $Epochs.
$ErrorActionPreference = "Stop"
$Raw    = "C:\Users\madhu\Downloads\40000_42045"
$Epochs = 30
$D      = "uv run python -m deblurdet"

Invoke-Expression "$D check"
Invoke-Expression "$D prepare --raw-dir `"$Raw`""
Invoke-Expression "$D pseudo-labels --split val"
Invoke-Expression "$D pseudo-labels --split test"
Invoke-Expression "$D evaluate --split test --methods sharp blurred unsharp wiener"
Invoke-Expression "$D experiments --group core --epochs $Epochs"
Invoke-Expression "$D evaluate --split test"
Invoke-Expression "$D figures --kind qualitative"
Invoke-Expression "$D figures --kind severity --methods blurred nafnet16_l1 deblurdet sharp"
Invoke-Expression "$D benchmark"
