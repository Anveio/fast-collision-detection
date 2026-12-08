param(
    [string]$Arch = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$BenchArgs
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
& (Join-Path $Root "scripts\build_cuda.ps1") -Arch $Arch | Out-Null
$ExePath = Join-Path $Root ".build\cuda\fcd-bench-cuda.exe"
& $ExePath @BenchArgs
exit $LASTEXITCODE
