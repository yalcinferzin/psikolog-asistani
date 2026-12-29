@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\kuruldu.txt" goto ilk
fc /b requirements.txt ".venv\kuruldu.txt" >nul 2>nul
if not errorlevel 1 goto calistir
echo Guncelleme icin yeni parcalar indiriliyor...
goto parcalar
:ilk
set "PY="
if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
if not defined PY for /f "delims=" %%i in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%i"
if not defined PY for /f "delims=" %%i in ('python -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%i"
if not defined PY goto pythonyok
echo Ilk kurulum yapiliyor. Yaklasik 1,5 GB indirilecek, bu pencereyi kapatma.
"%PY%" -m venv .venv
if errorlevel 1 goto hata
:parcalar
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto hata
copy /y requirements.txt ".venv\kuruldu.txt" >nul
:calistir
".venv\Scripts\python.exe" baslat.py
pause
exit /b
:pythonyok
echo Python bulunamadi. python.org adresinden kurup tekrar dene.
pause
exit /b 1
:hata
echo Kurulum tamamlanamadi. Yukaridaki kirmizi yaziyi Claude'a gonder.
pause
exit /b 1
