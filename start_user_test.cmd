@echo off
setlocal
call "%~dp0start_round15.cmd" --user-test %*
exit /b %ERRORLEVEL%
