# save as: setup-llamacpp-for-unsloth.ps1
# run (Admin PowerShell recommended):
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\setup-llamacpp-for-unsloth.ps1
#
# optional:
#   .\setup-llamacpp-for-unsloth.ps1 -CpuOnly
#   .\setup-llamacpp-for-unsloth.ps1 -ForceReclone

[CmdletBinding()]
param(
    [switch]$CpuOnly,
    [switch]$ForceReclone,
    [string]$LlamaCppDir = "$env:USERPROFILE\.unsloth\llama.cpp"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Write-Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }

function Test-CommandAvailable([string]$Name) {
    try { Get-Command $Name -ErrorAction Stop | Out-Null; return $true } catch { return $false }
}

function Test-WingetWorking {
    try {
        $p = Start-Process -FilePath "winget" -ArgumentList "--version" -NoNewWindow -PassThru -Wait -ErrorAction Stop
        return ($p.ExitCode -eq 0)
    } catch { return $false }
}

function Refresh-Path {
    $machine = [System.Environment]::GetEnvironmentVariable("Path","Machine")
    $user    = [System.Environment]::GetEnvironmentVariable("Path","User")
    $env:Path = "$machine;$user"
}

function Find-Exe([string]$name, [string[]]$fallbacks) {
    try {
        $cmd = Get-Command $name -ErrorAction Stop
        return $cmd.Source
    } catch {}
    foreach ($f in $fallbacks) {
        if (Test-Path $f) { return $f }
    }
    return $null
}

function Ensure-Package([string]$toolName, [string]$wingetId, [string]$chocoName, [string[]]$extraWingetArgs=@()) {
    if (Test-CommandAvailable $toolName) { return }
    Write-Host "Missing $toolName. Installing..." -ForegroundColor Yellow

    if (Test-WingetWorking) {
        $args = @("install","-e","--id",$wingetId,"--source","winget","--accept-package-agreements","--accept-source-agreements") + $extraWingetArgs
        & winget @args
        if ($LASTEXITCODE -ne 0) { throw "winget failed installing $wingetId" }
        Refresh-Path
        return
    }

    if (Test-CommandAvailable "choco") {
        & choco install -y $chocoName
        if ($LASTEXITCODE -ne 0) { throw "choco failed installing $chocoName" }
        Refresh-Path
        return
    }

    throw "Cannot auto-install $toolName (winget/choco unavailable). Install manually, then rerun."
}

function Ensure-VSBuildTools {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $installed = $false
    if (Test-Path $vswhere) {
        $path = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($path) { $installed = $true }
    }
    if ($installed) { return }

    Write-Host "Missing Visual Studio C++ Build Tools. Installing..." -ForegroundColor Yellow
    $override = "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --wait"

    if (Test-WingetWorking) {
        & winget install -e --id Microsoft.VisualStudio.2022.BuildTools --source winget --accept-package-agreements --accept-source-agreements --override $override
        if ($LASTEXITCODE -ne 0) { throw "winget failed installing VS Build Tools" }
    } elseif (Test-CommandAvailable "choco") {
        & choco install -y visualstudio2022buildtools visualstudio2022-workload-vctools
        if ($LASTEXITCODE -ne 0) { throw "choco failed installing VS Build Tools" }
    } else {
        throw "Cannot auto-install VS Build Tools (winget/choco unavailable)."
    }
}

Write-Step "Validate/install prerequisites"
Ensure-Package -toolName "git"   -wingetId "Git.Git"       -chocoName "git"
Ensure-Package -toolName "cmake" -wingetId "Kitware.CMake" -chocoName "cmake"
Ensure-VSBuildTools
Refresh-Path

$gitExe = Find-Exe "git" @("C:\Program Files\Git\cmd\git.exe")
$cmakeExe = Find-Exe "cmake" @("C:\Program Files\CMake\bin\cmake.exe")
if (-not $gitExe)   { throw "git not found after install." }
if (-not $cmakeExe) { throw "cmake not found after install." }

Write-Step "Clone/update llama.cpp"
if ($ForceReclone -and (Test-Path $LlamaCppDir)) {
    Remove-Item -LiteralPath $LlamaCppDir -Recurse -Force
}
if (-not (Test-Path $LlamaCppDir)) {
    & $gitExe clone https://github.com/ggerganov/llama.cpp.git $LlamaCppDir
    if ($LASTEXITCODE -ne 0) { throw "git clone failed." }
} else {
    & $gitExe -C $LlamaCppDir fetch --all --tags --prune
    & $gitExe -C $LlamaCppDir pull --ff-only
}

Write-Step "Configure CMake"
$buildDir = Join-Path $LlamaCppDir "build"
$cmakeArgs = @("-S", $LlamaCppDir, "-B", $buildDir, "-G", "Visual Studio 17 2022", "-A", "x64")
if (-not $CpuOnly) {
    if (Test-CommandAvailable "nvidia-smi") {
        $cmakeArgs += "-DGGML_CUDA=ON"
        Write-Host "CUDA detected: enabling GGML_CUDA=ON" -ForegroundColor Green
    } else {
        Write-Host "No nvidia-smi found: building CPU-only" -ForegroundColor Yellow
    }
} else {
    Write-Host "CpuOnly requested" -ForegroundColor Yellow
}
& $cmakeExe @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed." }

Write-Step "Build binaries"
& $cmakeExe --build $buildDir --config Release --target llama-quantize llama-cli
if ($LASTEXITCODE -ne 0) {
    Write-Host "Targeted build failed; trying full Release build..." -ForegroundColor Yellow
    & $cmakeExe --build $buildDir --config Release
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed." }
}

Write-Step "Validate quantizer + converter for Unsloth"
$quantizerCandidates = @(
    (Join-Path $LlamaCppDir "build\bin\Release\llama-quantize.exe"),
    (Join-Path $LlamaCppDir "build\bin\Release\quantize.exe"),
    (Join-Path $LlamaCppDir "llama-quantize.exe"),
    (Join-Path $LlamaCppDir "quantize.exe")
)
$quantizer = $quantizerCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $quantizer) {
    throw "No quantizer binary found in expected locations.`nChecked:`n$($quantizerCandidates -join "`n")"
}
$converter = Join-Path $LlamaCppDir "convert_hf_to_gguf.py"
if (-not (Test-Path $converter)) {
    throw "Missing converter script: $converter"
}

Write-Step "Success"
Write-Host "llama.cpp ready for Unsloth GGUF export." -ForegroundColor Green
Write-Host "Quantizer: $quantizer"
Write-Host "Converter: $converter"
Write-Host "Unsloth search dir: $LlamaCppDir"
