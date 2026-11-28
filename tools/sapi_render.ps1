# Render TEXT with every SAPI voice whose token id matches one of TOKENS to OUTDIR\<token>.wav (run in 32-bit PowerShell
# for 32-bit voices).  sapi_render.ps1 -Text "..." -OutDir DIR -Tokens RealSpeakTom,ScanSoftTom,...
param([string]$Text, [string]$OutDir, [string]$Tokens)
$want = $Tokens -split ","
New-Item -ItemType Directory -Force $OutDir | Out-Null
$v = New-Object -ComObject SAPI.SpVoice
foreach ($t in $v.GetVoices()) {
    $id = ($t.Id -split "\\")[-1]
    if ($want -notcontains $id) { continue }
    $fs = New-Object -ComObject SAPI.SpFileStream
    $fmt = New-Object -ComObject SAPI.SpAudioFormat
    $fmt.Type = 22   # SAFT22kHz16BitMono
    $fs.Format = $fmt
    $out = Join-Path $OutDir (($id -replace '[^A-Za-z0-9_-]', '_') + ".wav")
    $fs.Open($out, 3, $false)
    $v.AudioOutputStream = $fs
    $v.Voice = $t
    [void]$v.Speak($Text, 0)
    $fs.Close()
    "$id -> $out"
}
