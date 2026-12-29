@echo off
setlocal
call "%~dp0start_round15.cmd" --online %*
exit /b %ERRORLEVEL%
