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
$command = 'python3 -B NFlow/msi_bnn/bnn_20261222_28f932d_a/nflow_bnn_status ' + $RunId
& ssh.exe -T -o StrictHostKeyChecking=yes -o ConnectTimeout=20 $MsiHost $command
if ($LASTEXITCODE -ne 0) { throw "MSI status unavailable (SSH/Slurm exit $LASTEXITCODE). Completion is unconfirmed." }
