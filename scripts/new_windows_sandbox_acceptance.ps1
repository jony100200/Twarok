# Generate a private, offline Windows Sandbox .wsb acceptance setup.
# This script does NOT enable Windows features, reboot, launch Sandbox, or load a model.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Archive,
    [Parameter(Mandatory = $true)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$ExpectedSha256,
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [string]$Model,
    [switch]$ExecuteModel,
    [ValidateRange(4096, 16384)][int]$MemoryInMB = 6144
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'Windows host required' }
if ($ExecuteModel -and [string]::IsNullOrWhiteSpace($Model)) {
    throw 'Explicit GGUF required for model execution'
}
if (-not $ExecuteModel -and -not [string]::IsNullOrWhiteSpace($Model)) {
    throw 'Supplying a model requires -ExecuteModel'
}
$archiveFile = Get-Item -LiteralPath $Archive -ErrorAction Stop
if ($archiveFile.PSIsContainer -or $archiveFile.Extension -ne '.zip') {
    throw 'Expected ZIP archive'
}
$actual = (Get-FileHash -LiteralPath $archiveFile.FullName -Algorithm SHA256).Hash
if ($actual -ne $ExpectedSha256) { throw 'Archive SHA-256 mismatch' }
$acceptanceScript = Join-Path $PSScriptRoot 'windows_cpu_alpha_acceptance.ps1'
if (-not (Test-Path -LiteralPath $acceptanceScript -PathType Leaf)) {
    throw 'Acceptance script not found'
}
if ($ExecuteModel) {
    $modelFile = Get-Item -LiteralPath $Model -ErrorAction Stop
    if ($modelFile.PSIsContainer -or $modelFile.Length -le 0 -or
        $modelFile.Length -gt ([long]1536 * 1048576)) {
        throw 'GGUF must be a regular file no larger than 1536 MiB'
    }
}

$out = [System.IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $out) { throw 'Output directory already exists; refusing to overwrite' }
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
$inputDir = Join-Path $out 'input'
$resultsDir = Join-Path $out 'receipts'
New-Item -ItemType Directory -Path $inputDir | Out-Null
New-Item -ItemType Directory -Path $resultsDir | Out-Null
Copy-Item -LiteralPath $archiveFile.FullName -Destination (Join-Path $inputDir 'twarok-cpu.zip') -ErrorAction Stop
Copy-Item -LiteralPath $acceptanceScript -Destination (Join-Path $inputDir 'windows_cpu_alpha_acceptance.ps1') -ErrorAction Stop
if ((Get-FileHash -LiteralPath (Join-Path $inputDir 'twarok-cpu.zip') -Algorithm SHA256).Hash -ne $actual) {
    throw 'Staged ZIP checksum mismatch'
}

$inputSandbox = 'C:\TwarokInput'
$resultsSandbox = 'C:\TwarokResults'
$command = 'powershell.exe -NoProfile -NoExit -ExecutionPolicy Bypass -File "' +
    $inputSandbox + '\windows_cpu_alpha_acceptance.ps1" -Archive "' +
    $inputSandbox + '\twarok-cpu.zip" -ExpectedSha256 "' +
    $actual + '" -ReceiptPath "' + $resultsSandbox + '\receipt.json"'
if ($ExecuteModel) {
    $command += ' -ExecuteModel -Model "C:\TwarokModel\' + $modelFile.Name + '"'
}
function XmlText([string]$value) {
    return [System.Security.SecurityElement]::Escape($value)
}
$folders = @(
    '    <MappedFolder><HostFolder>' + (XmlText $inputDir) +
    '</HostFolder><SandboxFolder>' + $inputSandbox +
    '</SandboxFolder><ReadOnly>true</ReadOnly></MappedFolder>',
    '    <MappedFolder><HostFolder>' + (XmlText $resultsDir) +
    '</HostFolder><SandboxFolder>' + $resultsSandbox +
    '</SandboxFolder><ReadOnly>false</ReadOnly></MappedFolder>'
)
if ($ExecuteModel) {
    $folders += '    <MappedFolder><HostFolder>' + (XmlText $modelFile.DirectoryName) +
        '</HostFolder><SandboxFolder>C:\TwarokModel</SandboxFolder><ReadOnly>true</ReadOnly></MappedFolder>'
}
$wsb = @(
    '<Configuration>',
    '  <Networking>Disable</Networking>',
    '  <vGPU>Disable</vGPU>',
    '  <ClipboardRedirection>Disable</ClipboardRedirection>',
    '  <AudioInput>Disable</AudioInput>',
    '  <VideoInput>Disable</VideoInput>',
    '  <PrinterRedirection>Disable</PrinterRedirection>',
    '  <MemoryInMB>' + $MemoryInMB + '</MemoryInMB>',
    '  <MappedFolders>',
    ($folders -join "`n"),
    '  </MappedFolders>',
    '  <LogonCommand><Command>' + (XmlText $command) + '</Command></LogonCommand>',
    '</Configuration>'
) -join "`n"
[xml]$parsed = $wsb
if ($parsed.Configuration.Networking -ne 'Disable') {
    throw 'Sandbox network isolation failed validation'
}
$wsbPath = Join-Path $out 'Twarok-CPU-Alpha.wsb'
[System.IO.File]::WriteAllText($wsbPath, $wsb, (New-Object System.Text.UTF8Encoding($false)))
[pscustomobject]@{
    status = 'PREPARED_NOT_EXECUTED'
    sandbox_configuration = $wsbPath
    expected_sha256 = $actual.ToLowerInvariant()
    model_execution_configured = [bool]$ExecuteModel
    network_disabled = $true
    mappings = $(if ($ExecuteModel) { 3 } else { 2 })
    output_receipt_directory = $resultsDir
    note = 'Requires Windows Sandbox enabled separately. Launch the .wsb file after approval; a genuine clean-Windows PASS is not yet recorded.'
} | ConvertTo-Json -Depth 3
