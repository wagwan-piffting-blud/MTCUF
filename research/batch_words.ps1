# Auto-spec + Phase B decode for a word list. Logs: data\batch\<word>.log
#   batch_words.ps1 -Words chance,percent,...
param([string[]]$Words)
$py = "C:\Program Files\Python312\python.exe"
$root = Split-Path $PSScriptRoot -Parent
$logs = Join-Path $root "data\batch"
New-Item -ItemType Directory -Force $logs | Out-Null
foreach ($w in $Words) {
    $log = Join-Path $logs "$w.log"
    "==== $w" | Tee-Object -FilePath $log
    & $py -u (Join-Path $root "tools\make_spec.py") $w 2>&1 | Tee-Object -FilePath $log -Append
    $spec = Join-Path $root "specs\$w.json"
    if (Test-Path $spec) {
        & $py -u (Join-Path $root "tools\phase_b.py") $spec 2>&1 | Tee-Object -FilePath $log -Append |
            Select-String -Pattern "takes with anchor|consensus chain|agrees|positions|total"
    }
}
