@echo off
setlocal
pushd "%~dp0\..\..\.."
set "PY=%USERPROFILE%\anaconda3\envs\nf311\python.exe"
if not exist "%PY%" set "PY=python.exe"
"%PY%" -B -X utf8 -m experiments.bnn.activation600.monitor --recover %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
