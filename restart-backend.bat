@echo off
setlocal EnableExtensions

set "ROOT_DIR=%~dp0"
set "ENV_FILE=%ROOT_DIR%.env"
set "BACKEND_DIR=%ROOT_DIR%backend"
set "UVICORN_EXE=%BACKEND_DIR%\.venv\Scripts\uvicorn.exe"

if not exist "%UVICORN_EXE%" (
    echo [ERROR] Virtual environment uvicorn not found at:
    echo         "%UVICORN_EXE%"
    echo Run "cd backend && uv venv && uv pip install -e ." first.
    pause
    exit /b 1
)

echo [1/3] Stopping any existing Python/Uvicorn backend on port 8000...
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R ":8000 .*LISTENING"') do (
    if not "%%P"=="0" (
        for /f "tokens=1 delims=," %%N in ('tasklist /FI "PID eq %%P" /FO CSV /NH 2^>nul') do (
            if /I "%%~N"=="python.exe" (
                echo       Stopping %%~N ^(PID %%P^)...
                taskkill /F /PID %%P >nul 2>&1
            ) else if /I "%%~N"=="uvicorn.exe" (
                echo       Stopping %%~N ^(PID %%P^)...
                taskkill /F /PID %%P >nul 2>&1
            ) else (
                echo       Skipping non-Python process %%~N ^(PID %%P^) on port 8000.
            )
        )
    )
)

echo [2/3] Injecting environment variables from "%ENV_FILE%"...
if exist "%ENV_FILE%" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%ENV_FILE%") do (
        call :set_env_var "%%A" "%%B"
    )
) else (
    echo [WARN] .env file not found at "%ENV_FILE%".
)

echo [3/3] Starting backend on http://127.0.0.1:8000...
cd /d "%BACKEND_DIR%"
"%UVICORN_EXE%" app.main:app --reload --port 8000
goto :eof

:set_env_var
set "KEY=%~1"
set "VAL=%~2"
if "%KEY%"=="" goto :eof
:: Trim leading/trailing spaces from KEY if any
for /f "tokens=1 delims= " %%K in ("%KEY%") do set "KEY=%%K"
set "%KEY%=%VAL%"
goto :eof
