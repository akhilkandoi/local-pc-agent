@echo off
rem start.bat: starts Ollama (if needed) and the web app, then opens the browser.
rem Needs: uv, Ollama installed, and a password set once with
rem   uv run python -m web.auth set-password
cd /d "%~dp0"

rem Is Ollama already answering? (curl is built into Windows 10/11)
curl -s http://localhost:11434 >nul 2>&1
if %errorlevel%==0 goto ollama_ready

rem Not running: start it in a minimized window
echo Ollama is not running. Starting it...
start "" /min ollama serve

rem Wait up to 20 seconds for it to answer.
rem (ping -n 2 waits about 1 second; unlike "timeout", it works even when
rem  the script is run from an editor button or any redirected input)
set tries=0
:wait
ping -n 2 127.0.0.1 >nul
curl -s http://localhost:11434 >nul 2>&1
if %errorlevel%==0 goto ollama_ready
set /a tries+=1
if %tries% lss 20 goto wait

echo Could not start Ollama. Install it from https://ollama.com and run this again.
pause
exit /b 1

:ollama_ready
rem Open the browser after about 4 seconds, while the server is starting
start "" /min cmd /c "ping -n 5 127.0.0.1 >nul & start http://127.0.0.1:8000"

uv run python -m web.server
pause