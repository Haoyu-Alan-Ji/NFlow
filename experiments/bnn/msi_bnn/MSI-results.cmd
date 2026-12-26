@echo off
setlocal
chcp 65001 >nul
if not defined NFLOW_MSI_USER if exist "%~dp0..\..\..\data\bnn\msi-user.txt" set /p "NFLOW_MSI_USER="<"%~dp0..\..\..\data\bnn\msi-user.txt"
2>nul set NFLOW_MSI_USER | "%SystemRoot%\System32\findstr.exe" /i /r /x /c:"NFLOW_MSI_USER=[a-z0-9][a-z0-9_.-]*" >nul
if errorlevel 1 (
    echo Set NFLOW_MSI_USER or put your MSI login name in data\bnn\msi-user.txt.
    pause
    exit /b 1
)
set "run=bnn_20261222_28f932d_a"
set "out=%~dp0..\..\..\data\bnn\msi_bnn\returns\%run%"
if not exist "%out%" mkdir "%out%"
if not exist "%out%" goto error
scp.exe -o StrictHostKeyChecking=yes -o ConnectTimeout=20 "%NFLOW_MSI_USER%@login.msi.umn.edu:NFlow/msi_bnn/%run%/complete.json" "%NFLOW_MSI_USER%@login.msi.umn.edu:NFlow/msi_bnn/%run%/compact.tar.gz" "%out%"
if errorlevel 1 goto error
set "py=%USERPROFILE%\anaconda3\envs\nf311\python.exe"
if not exist "%py%" set "py=python.exe"
"%py%" -B -X utf8 "%~dp0retrieve.py" "%out%"
if errorlevel 1 goto error
pause
exit /b 0
:error
echo Retrieval failed or results are not ready. Completion is unconfirmed.
pause
exit /b 1
