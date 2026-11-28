<#
Record proof_demo.py full-screen on Windows.
Usage: .\record.ps1 <config.json> <out_dir> [act1,act2]
Writes proof_1080p.mp4 (native desktop size), proof_720p.mp4, summary.json and console.log into <out_dir>.

ffmpeg comes from PATH, or set $env:FFMPEG. Python from PATH, or set $env:PROOF_PYTHON.
Encoder order (first one that works): h264_amf, h264_qsv, h264_nvenc, libx264 ultrafast.
Override with $env:PROOF_ENCODER (e.g. "h264_qsv"). A GPU encoder that is not the inference
GPU (for example an AMD iGPU next to an Intel or NVIDIA card) keeps the measurement fair.
Optional hooks: $env:PROOF_BEFORE / $env:PROOF_AFTER (PowerShell commands, e.g. stop other GPU jobs).
#>
param(
    [Parameter(Mandatory = $true)][string]$Config,
    [Parameter(Mandatory = $true)][string]$OutDir,
    [string]$Acts = ""
)
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Config = (Resolve-Path $Config).Path
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$Ffmpeg = if ($env:FFMPEG) { $env:FFMPEG } else { "ffmpeg" }
$Python = if ($env:PROOF_PYTHON) { $env:PROOF_PYTHON } else { "python" }
$Tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("proof_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $Tmp | Out-Null
$Done = Join-Path $Tmp "done"
$Raw = Join-Path $Tmp "raw.mp4"

function Test-Encoder([string]$enc) {
    & $Ffmpeg -hide_banner -loglevel error -f lavfi -i "nullsrc=s=256x256" -frames:v 1 -c:v $enc -f null - 2>$null
    return ($LASTEXITCODE -eq 0)
}
$EncArgs = $null
$order = if ($env:PROOF_ENCODER) { @($env:PROOF_ENCODER) } else { @("h264_amf", "h264_qsv", "h264_nvenc") }
foreach ($enc in $order) {
    if (Test-Encoder $enc) {
        $EncArgs = switch ($enc) {
            "h264_amf"   { @("-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", "21", "-qp_p", "23") }
            "h264_qsv"   { @("-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "23") }
            "h264_nvenc" { @("-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21") }
            default      { @("-c:v", $enc) }
        }
        break
    }
}
if (-not $EncArgs) { $EncArgs = @("-c:v", "libx264", "-preset", "ultrafast", "-crf", "21") }
Write-Host "Encoder: $($EncArgs[1])"

$ff = $null
try {
    if ($env:PROOF_BEFORE) { Invoke-Expression $env:PROOF_BEFORE }

    # The demo runs in its own maximised Windows Terminal window; the done-file marks its end.
    $demoArgs = "-u `"$Here\proof_demo.py`" `"$Config`" --summary `"$OutDir\summary.json`" --log `"$OutDir\console.log`""
    if ($Acts) { $demoArgs += " --acts `"$Acts`"" }
    $inner = "$Python $demoArgs & type nul > `"$Done`""
    if (Get-Command wt.exe -ErrorAction SilentlyContinue) {
        Start-Process wt.exe -ArgumentList @("-M", "cmd", "/c", $inner)
    } else {
        Start-Process cmd.exe -ArgumentList @("/c", $inner) -WindowStyle Maximized
    }
    Start-Sleep -Seconds 3

    # ffmpeg is stopped by sending "q" on stdin, so the mp4 is finalised properly.
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = (Get-Command $Ffmpeg).Source
    $psi.Arguments = (@("-y", "-loglevel", "warning", "-f", "gdigrab", "-framerate", "15", "-draw_mouse", "0", "-i", "desktop") +
                      $EncArgs + @("-pix_fmt", "yuv420p", "`"$Raw`"")) -join " "
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $ff = [System.Diagnostics.Process]::Start($psi)

    while (-not (Test-Path $Done)) { Start-Sleep -Seconds 1 }
    Start-Sleep -Seconds 1
    $ff.StandardInput.Write("q"); $ff.StandardInput.Flush()
    if (-not $ff.WaitForExit(30000)) { $ff.Kill() }
    $ff = $null

    Copy-Item $Raw (Join-Path $OutDir "proof_1080p.mp4") -Force
    & $Ffmpeg -y -loglevel warning -i $Raw -vf "scale=-2:720" -c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p (Join-Path $OutDir "proof_720p.mp4")
    Get-ChildItem $OutDir | Format-Table Name, Length -AutoSize
}
finally {
    if ($ff -and -not $ff.HasExited) { try { $ff.StandardInput.Write("q") } catch {}; $ff.WaitForExit(10000) | Out-Null }
    if ($env:PROOF_AFTER) { Invoke-Expression $env:PROOF_AFTER }
    Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
}
