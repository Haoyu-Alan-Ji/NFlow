@echo off
setlocal
call "%~dp0MSI-CPU-status.cmd" --recover %*
exit /b %ERRORLEVEL%
