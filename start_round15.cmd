@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "ROUND15_SANDBOX="
if not exist ".venv-ocr\Scripts\python.exe" (
    echo Cannot find the local OCR environment.
    popd
    pause
    exit /b 1
)
".venv-ocr\Scripts\python.exe" -B -u "round15\launch.py" %*
set "STATUS=%errorlevel%"
popd
if not "%STATUS%"=="0" pause
exit /b %STATUS%
