@echo off
:: ============================================
:: 🌙 MoonBaby AI - Quick Start Script
:: One-click setup and launch
:: ============================================

echo.
echo  ╔═══════════════════════════════════════════════╗
echo  ║  🌙  MoonBaby AI — Quick Start                ║
echo  ║  Stable Diffusion Video Generator              ║
echo  ╚═══════════════════════════════════════════════╝
echo.

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python not found! Please install Python 3.9+
    echo    Download: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo ✅ Python found.
echo.

:: Create virtual environment if not exists
if not exist "venv" (
    echo 📦 Creating virtual environment...
    python -m venv venv
    echo ✅ Virtual environment created.
) else (
    echo ✅ Virtual environment exists.
)

:: Activate virtual environment
echo 🔄 Activating virtual environment...
call venv\Scripts\activate.bat

:: Install dependencies
echo.
echo 📥 Installing dependencies (this may take a while)...
pip install --upgrade pip
pip install -r requirements.txt
echo.
echo ✅ Dependencies installed.

:: Create output directory
if not exist "outputs" mkdir outputs

:: Launch app
echo.
echo 🚀 Launching MoonBaby AI...
echo    Open http://localhost:7860 in your browser
echo.
python app.py

pause
