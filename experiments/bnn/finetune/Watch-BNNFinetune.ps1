# Dot-source once for Watch-BNNFinetune, or invoke this file for one snapshot.
param([switch]$DeploymentSession, [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*(@[a-zA-Z0-9.-]+)?$')][string]$MsiHost)

function Watch-BNNFinetune {
    [CmdletBinding()]
    param([switch]$DeploymentSession, [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*(@[a-zA-Z0-9.-]+)?$')][string]$MsiHost)

    $ErrorActionPreference = 'Stop'
    $run = 'finetune_20261222_79dd0ab_a'
    if (-not $DeploymentSession) {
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
        $remote = "NFlow/msi_bnn/$run"
        $command = "python3 -B $remote/src/experiments/bnn/finetune/status.py --root $remote"
        $encoding = [Console]::OutputEncoding
        try {
            [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
            & ssh.exe -T -o StrictHostKeyChecking=yes -o ConnectTimeout=25 $MsiHost $command
            if ($LASTEXITCODE -ne 0) {
                throw "MSI status unavailable or incomplete (SSH/Slurm exit $LASTEXITCODE)."
            }
        } finally {
            [Console]::OutputEncoding = $encoding
        }
        return
    }

    # Initial deployment only. Reuse the authenticated terminal for the same status command.
    $repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
    $local = Join-Path $repo "data\bnn\finetune\$run"
    if (-not (Test-Path -LiteralPath (Join-Path $local 'inventory.done'))) {
        throw 'No deployment session. Run Watch-BNNFinetune without -DeploymentSession.'
    }
    $python = Join-Path $env:USERPROFILE 'anaconda3\envs\nf311\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { $python = 'python.exe' }
    Push-Location -LiteralPath $repo
    try {
        & $python -B -X utf8 -m experiments.bnn.finetune.deploy status
        if ($LASTEXITCODE -ne 0) { throw 'Deployment status request failed.' }
    } finally {
        Pop-Location
    }
    $done = Join-Path $local 'status.done'
    $timer = [Diagnostics.Stopwatch]::StartNew()
    do {
        if (Test-Path -LiteralPath $done) {
            $code = [IO.File]::ReadAllText($done).Trim()
            if ($code) {
                Get-Content -LiteralPath (Join-Path $local 'status.output') -Encoding UTF8
                if ($code -ne '0') { throw "MSI status unavailable or incomplete (exit $code)." }
                return
            }
        }
        if (Test-Path -LiteralPath (Join-Path $local 'closed')) {
            throw 'Deployment session closed. Run Watch-BNNFinetune without -DeploymentSession.'
        }
        Start-Sleep -Milliseconds 500
    } while ($timer.Elapsed.TotalSeconds -lt 180)
    throw 'Timed out waiting for deployment status. Completion is unconfirmed.'
}

if ($MyInvocation.InvocationName -ne '.') {
    Watch-BNNFinetune @PSBoundParameters
}
