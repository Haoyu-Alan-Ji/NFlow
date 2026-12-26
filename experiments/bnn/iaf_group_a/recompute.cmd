@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0..\..\.." || exit /b 1
set "py=%USERPROFILE%\anaconda3\envs\nf311\python.exe"
"%py%" -B -X utf8 -u -m experiments.bnn.iaf_group_a.control recompute
set "code=%ERRORLEVEL%"
popd
if /i "%~1"=="--pause" pause
exit /b %code%
