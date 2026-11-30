param([string]$Tag = "chk", [string]$Seq = "seq_0009", [string]$Config = "Debug")
# Replays a held-out sequence through the engine (both U-Net paths), counts validation messages and
# compares every stage against PyTorch. Prints mask agreement range and per-stage worst/mean errors.
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location "$Repo\PoVulkan"
foreach ($v in "PO_CAPTURE", "PO_FOG_SCALAR", "PO_FOG_LAYER_TIMERS", "PO_FOG_COMPOSITE", "PO_FOG_WEIGHTS") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
$env:PO_RES = "1280x720"; $env:PO_REPLAY = "$Repo\data\full\$Seq"; $env:PO_REPLAY_FRAMES = "8"
foreach ($mode in "coopmat", "scalar") {
    if ($mode -eq "scalar") { $env:PO_FOG_SCALAR = "1" } else { Remove-Item Env:PO_FOG_SCALAR -ErrorAction SilentlyContinue }
    $out = "$Repo\data\replay\${Tag}_${Seq}_$mode"
    Remove-Item -Recurse -Force $out -ErrorAction SilentlyContinue
    $env:PO_REPLAY_OUT = $out
    $o = "$env:TEMP\po_${Tag}_$mode"
    $p = Start-Process "..\x64\$Config\PoVulkan.exe" -PassThru -NoNewWindow -RedirectStandardOutput "$o.txt" -RedirectStandardError "$o.err"
    if (!$p.WaitForExit(240000)) { Stop-Process $p -Force; "TIMEOUT" }
    $path = (Get-Content "$o.txt" | Select-String "^\[FogNet\]" | Select-Object -First 1).Line
    $val = (Get-Content "$o.err" | Select-String '^validation layer: (vk|Validation)').Count
    "=== $mode | $path | validation msgs: $val"
    Push-Location $Repo
    $r = py -3.13 training\compare_engine.py --capture "data/full/$Seq" --engine "data/replay/${Tag}_${Seq}_$mode" --weights training/export/fog_unet --frames 8 2>&1
    Pop-Location
    $agree = $r | Select-String "mask agree ([0-9.]+)" | ForEach-Object { [double]$_.Matches[0].Groups[1].Value }
    if ($agree) { "mask agree min {0:F5}" -f ($agree | Measure-Object -Minimum).Minimum }
    $r | Select-String "worst|mean abs|Error|Traceback" | ForEach-Object { $_.Line }
}
Remove-Item Env:PO_REPLAY, Env:PO_REPLAY_OUT, Env:PO_REPLAY_FRAMES, Env:PO_FOG_SCALAR -ErrorAction SilentlyContinue
