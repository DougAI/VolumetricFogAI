param([string]$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path, [string]$Weights = "", [string]$Tag = "run", [int]$Seconds = 20, [switch]$LayerTimers, [string[]]$Res = @("1920x1080", "1280x720"), [string[]]$Modes = @("coopmat", "scalar"))
# Release neural-mode GPU timings (PO_FOG_COMPOSITE=4); prints the last [GpuTimer] line (running averages) per config
# and keeps the logs in data\bench\<tag>_<res>_<path>.txt for tools\timing_tables.py.
# Example: .\tools\bench_fog.ps1 -Tag after -LayerTimers
Set-Location "$Root\PoVulkan"
foreach ($v in "PO_REPLAY", "PO_REPLAY_OUT", "PO_CAPTURE", "PO_FOG_SCALAR", "PO_FOG_LAYER_TIMERS", "PO_FOG_WEIGHTS") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
$env:PO_FOG_COMPOSITE = "4"
if ($LayerTimers) { $env:PO_FOG_LAYER_TIMERS = "1" }
if ($Weights) { $env:PO_FOG_WEIGHTS = $Weights }
$outDir = Join-Path $PSScriptRoot "..\data\bench"
New-Item -ItemType Directory -Force $outDir | Out-Null
foreach ($r in $Res) {
    foreach ($m in $Modes) {
        $env:PO_RES = $r
        if ($m -eq "scalar") { $env:PO_FOG_SCALAR = "1" } else { Remove-Item Env:PO_FOG_SCALAR -ErrorAction SilentlyContinue }
        $o = "$outDir\${Tag}_${r}_$m.txt"
        $p = Start-Process ..\x64\Release\PoVulkan.exe -PassThru -NoNewWindow -RedirectStandardOutput $o -RedirectStandardError "$o.err"
        Start-Sleep $Seconds
        if (!$p.HasExited) { Stop-Process $p -Force }
        $line = Get-Content $o | Select-String "^\[GpuTimer\]" | Select-Object -Last 1
        $path = Get-Content $o | Select-String "^\[FogNet\]" | Select-Object -First 1
        "$r $m | $($line.Line -replace '^\[GpuTimer\] ', '')"
        if ($path -and $path.Line -notmatch ($(if ($m -eq "scalar") { "scalar" } else { "cooperative" }))) { "  !! unexpected path: $($path.Line)" }
    }
}
