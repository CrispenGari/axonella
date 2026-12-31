@echo off
setlocal
pushd "%~dp0"
if "%~1"=="" goto help
python -m sphinx -M %1 source build -W --keep-going
goto finish
:help
python -m sphinx -M help source build
:finish
set "code=%errorlevel%"
popd
exit /b %code%
