# Render every line of TEXTFILE with every SAPI voice whose token id is in TOKENS to OUTDIR\<token>_<NN>.wav (22 kHz
# 16-bit mono). Run in 32-bit PowerShell for 32-bit voices.
#   sapi_batch.ps1 -TextFile lines.txt -OutDir DIR -Tokens "RealSpeakTom,ScanSoftTom"
param([string]$TextFile, [string]$OutDir, [string]$Tokens)
$want = $Tokens -split ","
$lines = Get-Content -Encoding UTF8 $TextFile
New-Item -ItemType Directory -Force $OutDir | Out-Null
$v = New-Object -ComObject SAPI.SpVoice
foreach ($t in $v.GetVoices()) {
    $id = ($t.Id -split "\\")[-1]
    if ($want -notcontains $id) { continue }
    $v.Voice = $t
    $safe = $id -replace '[^A-Za-z0-9_-]', '_'
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $fs = New-Object -ComObject SAPI.SpFileStream
        $fmt = New-Object -ComObject SAPI.SpAudioFormat
        $fmt.Type = 22
        $fs.Format = $fmt
        $out = Join-Path $OutDir ("{0}_{1:D2}.wav" -f $safe, $i)
        $fs.Open($out, 3, $false)
        $v.AudioOutputStream = $fs
        [void]$v.Speak($lines[$i], 0)
        $fs.Close()
    }
    "$id -> $($lines.Count) files"
}
