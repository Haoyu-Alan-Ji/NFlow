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
ssh.exe -T -o StrictHostKeyChecking=yes -o ConnectTimeout=20 %NFLOW_MSI_USER%@login.msi.umn.edu "python3 -B NFlow/msi_bnn/bnn_20261222_28f932d_a/nflow_bnn_status"
set "rc=%errorlevel%"
if not "%rc%"=="0" echo MSI status unavailable. Completion is unconfirmed.
pause
exit /b %rc%
