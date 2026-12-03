@echo off
setlocal
cd /d "%~dp0"

set "PORT=4174"
set "URL=http://127.0.0.1:%PORT%"

start "SkySentry Server" /D "%~dp0" cmd /k "set PORT=%PORT%&& node server.mjs"

timeout /t 2 /nobreak >nul
start "" "%URL%"
