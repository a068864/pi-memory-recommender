<#
.SYNOPSIS
    Starts zero-VRAM CPU-only auxiliary llama-server instances for Pi Memory Recommender.

.DESCRIPTION
    Enforces INV-2 (Main-Model VRAM & Slot Isolation) by pinning both auxiliary servers
    strictly to CPU (`-ngl 0`, 0 MiB GPU VRAM) on isolated loopback ports so the primary
    GPU coding LLM's VRAM and KV-cache slot remain untouched:
      - Port 8082: System One / Decision classifier (Laya-Q8_0.gguf, -c 8192 -b 4096 -ub 4096)
      - Port 8083 (optional, -WithEmbeddings): Embedding server (bge-small-en-v1.5-q8_0.gguf,
        --embeddings --pooling mean -c 512 -b 512 -ub 512)

.EXAMPLE
    .\scripts\start-cpu-aux-servers.ps1 -ModelsDir C:\models

.EXAMPLE
    .\scripts\start-cpu-aux-servers.ps1 -ModelsDir C:\models -WithEmbeddings
#>
[CmdletBinding()]
param(
    [string]$LlamaServerPath = "llama-server.exe",
    [string]$ModelsDir = (Join-Path $HOME ".pi\models"),
    [string]$ClassifierModel = "Laya-Q8_0.gguf",
    [int]$ClassifierPort = 8082,
    [string]$ListenHost = "127.0.0.1",
    [int]$Threads = [Math]::Max(1, [Math]::Min(8, [int][Math]::Floor([Environment]::ProcessorCount / 2))),
    [switch]$WithEmbeddings,
    [string]$EmbeddingModel = "bge-small-en-v1.5-q8_0.gguf",
    [int]$EmbeddingPort = 8083,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Resolve-ModelFile {
    param([string]$Dir, [string]$ModelName)
    if ([System.IO.Path]::IsPathRooted($ModelName)) {
        return $ModelName
    }
    return (Join-Path $Dir $ModelName)
}

function Format-ProcessArgs {
    param([string[]]$ArgList)
    return ($ArgList | ForEach-Object {
        if ($_ -match '[\s"]') {
            '"' + ($_ -replace '"', '\"') + '"'
        } else {
            $_
        }
    }) -join ' '
}

$classifierModelPath = Resolve-ModelFile -Dir $ModelsDir -ModelName $ClassifierModel
$embeddingModelPath = Resolve-ModelFile -Dir $ModelsDir -ModelName $EmbeddingModel

$classifierArgs = @(
    "-m", $classifierModelPath,
    "--host", $ListenHost,
    "--port", "$ClassifierPort",
    "-ngl", "0",
    "-c", "8192",
    "-b", "4096",
    "-ub", "4096",
    "-t", "$Threads",
    "--parallel", "1"
)

$embeddingArgs = @(
    "-m", $embeddingModelPath,
    "--host", $ListenHost,
    "--port", "$EmbeddingPort",
    "-ngl", "0",
    "--embeddings",
    "--pooling", "mean",
    "-c", "512",
    "-b", "512",
    "-ub", "512",
    "-t", "$Threads"
)

$formattedClassifierArgs = Format-ProcessArgs -ArgList $classifierArgs
$formattedEmbeddingArgs = Format-ProcessArgs -ArgList $embeddingArgs

if ($DryRun) {
    Write-Host "[DryRun] Classifier (0 MiB GPU VRAM): $LlamaServerPath $formattedClassifierArgs"
    if ($WithEmbeddings) {
        Write-Host "[DryRun] Embeddings (0 MiB GPU VRAM): $LlamaServerPath $formattedEmbeddingArgs"
    }
    return
}

if (-not (Get-Command $LlamaServerPath -ErrorAction SilentlyContinue)) {
    throw "Could not find '$LlamaServerPath'. Pass -LlamaServerPath <full path to llama-server.exe>."
}
if (-not (Test-Path -LiteralPath $classifierModelPath)) {
    throw "Classifier GGUF model not found at '$classifierModelPath'. Pass -ModelsDir or -ClassifierModel."
}
if ($WithEmbeddings -and -not (Test-Path -LiteralPath $embeddingModelPath)) {
    throw "Embedding GGUF model not found at '$embeddingModelPath'. Pass -ModelsDir or -EmbeddingModel."
}

$started = @()

Write-Host "Starting CPU-only classifier server (-ngl 0, 0 MiB GPU VRAM) on http://${ListenHost}:${ClassifierPort} ..."
$clsProc = Start-Process -FilePath $LlamaServerPath -ArgumentList $formattedClassifierArgs -PassThru -WindowStyle Hidden
$started += [PSCustomObject]@{
    Role   = "classifier"
    Pid    = $clsProc.Id
    Url    = "http://${ListenHost}:${ClassifierPort}/v1"
    Health = "http://${ListenHost}:${ClassifierPort}/health"
}

if ($WithEmbeddings) {
    Write-Host "Starting CPU-only embedding server (-ngl 0, 0 MiB GPU VRAM) on http://${ListenHost}:${EmbeddingPort} ..."
    $embProc = Start-Process -FilePath $LlamaServerPath -ArgumentList $formattedEmbeddingArgs -PassThru -WindowStyle Hidden
    $started += [PSCustomObject]@{
        Role   = "embeddings"
        Pid    = $embProc.Id
        Url    = "http://${ListenHost}:${EmbeddingPort}/v1/embeddings"
        Health = "http://${ListenHost}:${EmbeddingPort}/health"
    }
}

Write-Host ""
Write-Host "Auxiliary CPU servers launched (0 MiB GPU VRAM):"
$started | Format-Table -AutoSize
$pidList = ($started | ForEach-Object { $_.Pid }) -join ", "
Write-Host "To stop: Stop-Process -Id $pidList"
