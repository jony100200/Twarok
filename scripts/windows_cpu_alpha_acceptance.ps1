# Offline Windows CPU alpha acceptance. Works with built-in Windows PowerShell 5.1.
# Real GGUF inference is opt-in; the ZIP must be SHA-256 pinned before extraction.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Archive,
    [Parameter(Mandatory = $true)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$ExpectedSha256,
    [string]$Model,
    [switch]$ExecuteModel,
    [ValidateRange(1, 1536)][int]$MaxModelMiB = 1536,
    [ValidateRange(30, 240)][int]$ModelTimeoutSeconds = 180,
    [string]$ReceiptPath
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$report = [ordered]@{
    schema = 'twarok.windows_cpu_alpha_portability.v1'
    verdict = 'FAIL'
    failure_code = $null
    os_version = [Environment]::OSVersion.VersionString
    x64_windows = [Environment]::Is64BitOperatingSystem
    avx2_available = $false
    archive_sha256 = $null
    archive_revision = $null
    archive_verified = $false
    pe_images = 0
    bundled_dll_count = 0
    external_msvc_openmp_imports = @()
    model_execution_requested = [bool]$ExecuteModel
    model_bytes = $null
    first_token_verified = $false
    owned_native_process_stopped = $null
    bootstrap_verdict = $null
    bootstrap_seconds = $null
}
$staging = $null

try {
    if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitOperatingSystem) {
        throw 'WINDOWS_X64_REQUIRED'
    }
    if (-not ('TwarokWinCpuFeatures' -as [type])) {
        Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class TwarokWinCpuFeatures {
    [DllImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool IsProcessorFeaturePresent(uint feature);
}
'@
    }
    $report.avx2_available = [TwarokWinCpuFeatures]::IsProcessorFeaturePresent(40)
    if (-not $report.avx2_available) { throw 'AVX2_NOT_AVAILABLE' }
    if ($ExecuteModel -and [string]::IsNullOrWhiteSpace($Model)) {
        throw 'EXPLICIT_MODEL_REQUIRED'
    }
    if (-not $ExecuteModel -and -not [string]::IsNullOrWhiteSpace($Model)) {
        throw 'MODEL_REQUIRES_EXECUTE_MODEL'
    }
    $file = Get-Item -LiteralPath $Archive -ErrorAction Stop
    if ($file.PSIsContainer) { throw 'ARCHIVE_NOT_A_FILE' }
    $archivePath = $file.FullName
    $actualSha = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $report.archive_sha256 = $actualSha
    if ($actualSha -ne $ExpectedSha256.ToLowerInvariant()) {
        throw 'ARCHIVE_SHA256_MISMATCH'
    }

    if ($ExecuteModel) {
        $modelFile = Get-Item -LiteralPath $Model -ErrorAction Stop
        if ($modelFile.PSIsContainer -or $modelFile.Length -lt 1 -or
            $modelFile.Length -gt ([long]$MaxModelMiB * 1048576)) {
            throw 'MODEL_SIZE_NOT_ADMITTED'
        }
        $report.model_bytes = $modelFile.Length
    }

    $staging = Join-Path ([System.IO.Path]::GetTempPath()) ('twarok-alpha-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $staging -ErrorAction Stop | Out-Null
    Expand-Archive -LiteralPath $archivePath -DestinationPath $staging -ErrorAction Stop
    $hostExe = Join-Path $staging 'bin\twarok.exe'
    if (-not (Test-Path -LiteralPath $hostExe -PathType Leaf)) {
        throw 'BUNDLED_HOST_MISSING'
    }

    $verificationText = (& $hostExe release-verify $archivePath) -join "`n"
    if ($LASTEXITCODE -ne 0) { throw 'ARCHIVE_VERIFY_FAILED' }
    $verification = $verificationText | ConvertFrom-Json
    if ($verification.status -ne 'PASS' -or $verification.platform -ne 'windows-x86_64' -or
        $verification.variant -ne 'cpu') { throw 'ARCHIVE_VERIFY_FAILED' }
    $report.archive_verified = $true

    $peText = (& $hostExe release-pe-imports $archivePath) -join "`n"
    if ($LASTEXITCODE -ne 0) { throw 'PE_IMPORT_AUDIT_FAILED' }
    $pe = $peText | ConvertFrom-Json
    if ($pe.schema -ne 'twarok.windows_pe_imports.v1') { throw 'PE_IMPORT_AUDIT_FAILED' }
    $report.archive_revision = $pe.source_revision
    $report.pe_images = @($pe.files).Count
    $report.bundled_dll_count = @($pe.bundled_dlls).Count
    $report.external_msvc_openmp_imports = @($pe.external_runtime_imports)
    if (@($pe.external_runtime_imports).Count -ne 0) {
        throw 'MISSING_APP_LOCAL_RUNTIME'
    }
    $required = @('msvcp140.dll','vcomp140.dll','vcruntime140.dll','vcruntime140_1.dll')
    foreach ($name in $required) {
        if (@($pe.bundled_dlls) -notcontains $name) {
            throw 'REQUIRED_RUNTIME_NOT_BUNDLED'
        }
    }

    $argsForHost = @('release-first-run', $archivePath, '--timeout-seconds', '30')
    if ($ExecuteModel) {
        $argsForHost += @('--model', $modelFile.FullName, '--execute-model',
            '--backend', 'cpu', '--gpu-layers', '0',
            '--max-model-mib', $MaxModelMiB.ToString(),
            '--model-timeout-seconds', $ModelTimeoutSeconds.ToString())
    }
    $bootstrapText = (& $hostExe @argsForHost) -join "`n"
    if ($LASTEXITCODE -ne 0) { throw 'BOOTSTRAP_COMMAND_FAILED' }
    $bootstrap = $bootstrapText | ConvertFrom-Json
    $report.bootstrap_verdict = $bootstrap.verdict
    $report.bootstrap_seconds = $bootstrap.elapsed_seconds
    if ($bootstrap.verdict -ne 'PASS') { throw 'BOOTSTRAP_FAILED' }
    if ($ExecuteModel) {
        $report.first_token_verified = ($bootstrap.first_token_verified -eq $true)
        if (-not $report.first_token_verified -or $bootstrap.model_free -ne $false) {
            throw 'FIRST_TOKEN_NOT_VERIFIED'
        }
        $smokeStep = @($bootstrap.steps | Where-Object { $_.step -eq 'first_token' })
        if ($smokeStep.Count -ne 1 -or $smokeStep[0].smoke.native_process_stopped -ne $true -or
            $smokeStep[0].smoke.backend_kind -ne 'cpu') {
            throw 'OWNED_CPU_PROCESS_NOT_CLEANED'
        }
        $report.owned_native_process_stopped = $true
    } elseif ($bootstrap.model_free -ne $true -or $bootstrap.first_token_verified -ne $false) {
        throw 'MODEL_FREE_GATE_FAILED'
    }
    $report.verdict = 'PASS'
} catch {
    $detail = [string]$_.Exception.Message
    $report.failure_code = if ($detail -cmatch '^[A-Z0-9_]{4,64}$') {
        $detail
    } else {
        'CHECK_FAILED'
    }
} finally {
    if ($null -ne $staging -and (Test-Path -LiteralPath $staging)) {
        Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
    }
}
$receipt = $report | ConvertTo-Json -Depth 8
if (-not [string]::IsNullOrWhiteSpace($ReceiptPath)) {
    $parent = Split-Path -Parent ([System.IO.Path]::GetFullPath($ReceiptPath))
    if (-not (Test-Path -LiteralPath $parent -PathType Container)) {
        throw 'Receipt directory does not exist'
    }
    [System.IO.File]::WriteAllText([System.IO.Path]::GetFullPath($ReceiptPath), $receipt,
        (New-Object System.Text.UTF8Encoding($false)))
}
Write-Output $receipt
if ($report.verdict -ne 'PASS') { exit 1 }
