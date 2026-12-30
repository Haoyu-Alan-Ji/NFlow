@echo off
setlocal
set "NFLOW_RWF_CPU=1"
pushd "%~dp0\..\..\.."
set "PY=%USERPROFILE%\anaconda3\envs\nf311\python.exe"
if not exist "%PY%" set "PY=python.exe"
"%PY%" -B -X utf8 -m experiments.bnn.rwf_gating.monitor --recover %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
