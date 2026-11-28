# Landmark-match the simulated-channel Wayback clips (sim_clips.py) against tom8 with spfy2's wb_match.py,
# for severity calibration (match_stats.py). MTCUF_WBMATCH / MTCUF_DATA as in mtcuf\paths.py.
$env:SZ_WORKERS = "20"
$py = "C:\Program Files\Python312\python.exe"
$wb = if ($env:MTCUF_WBMATCH) { $env:MTCUF_WBMATCH } else { "C:\tmp\spfy2" }
$data = if ($env:MTCUF_DATA) { $env:MTCUF_DATA } else { Join-Path (Split-Path $PSScriptRoot -Parent) "data" }
$sc = Join-Path $data "phaseA\simclips"
foreach ($d in "raw", "sev0.5", "sev1.0", "sev1.5", "sev2.0") {
    & $py (Join-Path $wb "wb_match.py") query tom8 (Join-Path $sc $d) (Join-Path $sc "$d.vs_tom8.json") 2>&1 |
        Select-String -Pattern "tom8 <-"
}
