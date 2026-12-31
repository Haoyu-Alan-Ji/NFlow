@echo off
setlocal
pushd "%~dp0\..\..\.."
set "PY=%USERPROFILE%\anaconda3\envs\nf311\python.exe"
if not exist "%PY%" set "PY=python.exe"
"%PY%" -Bu -X utf8 -m experiments.bnn.activation600.launch --login --watch
set "RC=%ERRORLEVEL%"
popd
pause
exit /b %RC%
