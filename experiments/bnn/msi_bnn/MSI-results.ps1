param(
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]{0,64}$')][string]$RunId='bnn_20261222_28f932d_a',
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*(@[a-zA-Z0-9.-]+)?$')][string]$MsiHost
)
$ErrorActionPreference='Stop'
if (-not $MsiHost) {
    $userName = $env:NFLOW_MSI_USER
    $userFile = Join-Path $PSScriptRoot '..\..\..\data\bnn\msi-user.txt'
    if (-not $userName -and (Test-Path -LiteralPath $userFile)) {
        $userName = [IO.File]::ReadAllText($userFile).Trim()
    }
    if ($userName -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$') {
        throw 'Set NFLOW_MSI_USER or put your MSI login name in data\bnn\msi-user.txt.'
    }
    $MsiHost = "$userName@login.msi.umn.edu"
}
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$base=Join-Path $PSScriptRoot "..\..\..\data\bnn\msi_bnn\returns\$RunId"
[void](New-Item -Path $base -ItemType Directory -Force)
$destination = (Resolve-Path -LiteralPath $base).Path
& scp.exe -o StrictHostKeyChecking=yes -o ConnectTimeout=20 "$($MsiHost):NFlow/msi_bnn/$RunId/complete.json" "$($MsiHost):NFlow/msi_bnn/$RunId/compact.tar.gz" "$destination"
if ($LASTEXITCODE -ne 0) { throw 'MSI retrieval failed or final results not ready.' }
$python = Join-Path $env:USERPROFILE 'anaconda3\envs\nf311\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = 'python.exe' }
& $python -B -X utf8 (Join-Path $PSScriptRoot 'retrieve.py') "$destination"
if ($LASTEXITCODE -ne 0) { throw 'Final package incomplete or verification failed.' }
