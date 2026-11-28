# Speed-decoder lever matrix (research/speed_decode.py), contiguous and synthetic-join segments.
# Each config: NAME STEP D DC EV DS [BETA]. Output: data\phaseA\<LOG>.log
#   speed_matrix.ps1 [-Set levers|slack|beta] [-Log speed_matrix]
param([string]$Set = "levers", [string]$Log = "speed_matrix")
$py = "C:\Program Files\Python312\python.exe"
$env:PYTHONWARNINGS = "ignore"
$log = Join-Path (Split-Path $PSScriptRoot -Parent) "data\phaseA\$Log.log"
$sets = @{
    "levers" = @(
        @("base",  "0.04", "24", "24", "whole", "24"),
        @("grid02", "0.02", "24", "24", "whole", "24"),
        @("slack48", "0.04", "48", "48", "whole", "24"),
        @("split", "0.04", "24", "24", "split", "24")
    );
    "slack" = @(
        @("D48_DC24", "0.04", "48", "24", "whole", "24"),
        @("D24_DC48", "0.04", "24", "48", "whole", "24"),
        @("slack72", "0.04", "72", "72", "whole", "24"),
        @("slack96", "0.04", "96", "96", "whole", "24")
    );
    "beta" = @(
        @("s48_b025", "0.04", "48", "48", "whole", "24", "0.25"),
        @("s48_b0", "0.04", "48", "48", "whole", "24", "0")
    )
}
foreach ($c in $sets[$Set]) {
    foreach ($sp in "0", "1") {
        $env:SD_STEP = $c[1]; $env:SD_D = $c[2]; $env:SD_DC = $c[3]; $env:SD_EV = $c[4]; $env:SD_DS = $c[5]
        $env:SD_BETA = if ($c.Count -gt 6) { $c[6] } else { "1.0" }
        $env:PA3_SPLICE = $sp
        "==== $($c[0]) splice=$sp" | Tee-Object -FilePath $log -Append
        & $py (Join-Path $PSScriptRoot "speed_decode.py") 120 1.0 0.9,1.0,1.15,1.3 30 2>&1 |
            Select-Object -Last 5 | Tee-Object -FilePath $log -Append
    }
}
