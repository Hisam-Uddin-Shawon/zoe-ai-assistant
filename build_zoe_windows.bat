@echo off
setlocal EnableExtensions
title Building Zoe Setup
cd /d "%~dp0"

echo.
echo  ==========================================
echo    Zoe - build the installer  Zoe-Setup.exe
echo  ==========================================
echo.

rem ---- 1. Check the files we need ----
for %%F in (app.py commands.csv zoe.ico zoe_setup.py) do (
  if not exist "%%F" (
    echo  [X] %%F is missing. Keep build_zoe_windows.bat in the same folder as app.py, commands.csv, zoe.ico and zoe_setup.py.
    pause
    exit /b 1
  )
)
python --version >nul 2>&1
if errorlevel 1 (
  echo  [X] Python was not found. Install Python from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

set "SRC=%~dp0"
rem The logo is optional: without it the installer window shows the name instead.
set "LOGO="
if exist "%SRC%zoe_logo.png" set LOGO=--add-data "%SRC%zoe_logo.png;."
set "WORK=%TEMP%\zoe_build"
set "PKG=%WORK%\pkg"
set "DATADIR=%APPDATA%\Zoe"

rem ---- 2. Close Zoe if it is running ----
echo  [1/6] Closing Zoe if it is running...
taskkill /im Zoe.exe /f >nul 2>&1
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*app.py*' -and $_.Name -like 'python*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1

rem ---- 3. Install the tools ----
echo  [2/6] Installing build tools - the first time can take a few minutes...
python -m pip install --upgrade --quiet pyinstaller pystray pillow scikit-learn joblib
if errorlevel 1 (
  echo  [X] Could not install the packages. Check your internet connection and try again.
  pause
  exit /b 1
)

rem ---- 4. Build the Zoe app ----
rem Build files go to the local Temp folder, so this folder can stay on Google Drive.
echo  [3/6] Building Zoe - 1 to 3 minutes...
if exist "%WORK%" rmdir /s /q "%WORK%"
mkdir "%PKG%"
python -m PyInstaller --noconfirm --clean --log-level WARN ^
  --workpath "%WORK%\work" --distpath "%WORK%\dist" --specpath "%WORK%" ^
  --windowed --name Zoe --icon "%SRC%zoe.ico" ^
  --add-data "%SRC%commands.csv;." ^
  --collect-submodules sklearn ^
  --hidden-import pystray._win32 ^
  "%SRC%app.py"
if errorlevel 1 goto failed
copy /y "%SRC%zoe.ico" "%WORK%\dist\Zoe\zoe.ico" >nul

rem ---- 5. Pack it into one installer: Zoe-Setup-VERSION.exe ----
echo  [4/6] Packing the installer...
python -c "import re,sys;t=open(sys.argv[1],encoding='utf-8').read();open(sys.argv[2],'w').write(re.search('APP_VERSION = .([0-9.]+).',t).group(1))" "%SRC%app.py" "%PKG%\version.txt"
if errorlevel 1 goto failed
set /p VER=<"%PKG%\version.txt"
python -c "import shutil,sys;shutil.make_archive(sys.argv[1],'zip',sys.argv[2])" "%PKG%\zoe_app" "%WORK%\dist\Zoe"
if errorlevel 1 goto failed

rem The online hub address goes inside the installer, so everyone who installs joins it by themselves.
if exist "%DATADIR%\hub.json" (
  copy /y "%DATADIR%\hub.json" "%PKG%\hub.json" >nul
  echo        Online hub: found - everyone who installs will join it.
) else (
  echo.
  echo        Paste your Zoe Hub address - the Web app URL ending with /exec.
  echo        Right-click to paste. No hub yet? Just press Enter.
  set "HUBURL="
  set /p "HUBURL=       Hub URL: "
)
if not exist "%PKG%\hub.json" (
  python -c "import json,os,sys;u=os.environ.get('HUBURL','').strip().strip(chr(34));json.dump({'url':u} if u.endswith('/exec') else {},open(sys.argv[1],'w'));os.makedirs(sys.argv[2],exist_ok=True);u.endswith('/exec') and json.dump({'url':u},open(sys.argv[2]+'/hub.json','w'))" "%PKG%\hub.json" "%DATADIR%"
)

python -m PyInstaller --noconfirm --log-level WARN --onefile --windowed ^
  --workpath "%WORK%\swork" --distpath "%WORK%\out" --specpath "%WORK%" ^
  --name "Zoe-Setup-%VER%" --icon "%SRC%zoe.ico" ^
  --add-data "%PKG%\zoe_app.zip;." --add-data "%PKG%\hub.json;." --add-data "%PKG%\version.txt;." ^
  --add-data "%SRC%zoe.ico;." %LOGO% ^
  "%SRC%zoe_setup.py"
if errorlevel 1 goto failed
set "SETUP=%WORK%\out\Zoe-Setup-%VER%.exe"

rem ---- 6. Put the installer in Google Drive: My Drive\Zoe Hub\installer ----
echo  [5/6] Publishing the installer...
set "MYDRIVE="
for %%D in (G H I J K L M N O P Q R S T U V W X Y Z D E F) do if not defined MYDRIVE if exist "%%D:\My Drive\" set "MYDRIVE=%%D:\My Drive"
rem The Zoe Hub folder can be anywhere in My Drive, for example My Drive\Zoe AI\Zoe Hub.
set "HUBDIR="
if defined MYDRIVE if exist "%MYDRIVE%\Zoe Hub\" set "HUBDIR=%MYDRIVE%\Zoe Hub"
if defined MYDRIVE if not defined HUBDIR for /d %%P in ("%MYDRIVE%\*") do if not defined HUBDIR if exist "%%P\Zoe Hub\" set "HUBDIR=%%P\Zoe Hub"
if defined MYDRIVE if not defined HUBDIR for /d %%P in ("%MYDRIVE%\*") do for /d %%Q in ("%%P\*") do if not defined HUBDIR if exist "%%Q\Zoe Hub\" set "HUBDIR=%%Q\Zoe Hub"
if defined MYDRIVE if not defined HUBDIR set "HUBDIR=%MYDRIVE%\Zoe Hub"
set "OUTDIR=%USERPROFILE%\Desktop"
if defined HUBDIR set "OUTDIR=%HUBDIR%\installer"
if not exist "%OUTDIR%" mkdir "%OUTDIR%"
del /q "%OUTDIR%\Zoe-Setup-*.exe" >nul 2>&1
copy /y "%SETUP%" "%OUTDIR%\" >nul
if errorlevel 1 goto failed
echo        Saved: %OUTDIR%\Zoe-Setup-%VER%.exe

rem Your old data next to this script moves into Zoe once - only if Zoe has no data yet.
if not exist "%DATADIR%" mkdir "%DATADIR%"
if exist "%SRC%Zoe\commands.csv" (
  if not exist "%DATADIR%\data_location.txt" powershell -NoProfile -Command "[IO.File]::WriteAllText((Join-Path $env:DATADIR 'data_location.txt'), (Join-Path $env:SRC 'Zoe'))"
) else (
  for %%F in (commands.csv commands_backup.csv gemini_key.txt settings.json custom_skills.json routines.json habits.json conversations.jsonl notes.txt reminders.json notifications.json gemini_models.json unknown.txt) do (
    if exist "%SRC%%%F" if not exist "%DATADIR%\%%F" copy /y "%SRC%%%F" "%DATADIR%\%%F" >nul
  )
  if exist "%SRC%chats" if not exist "%DATADIR%\chats" xcopy "%SRC%chats" "%DATADIR%\chats\" /E /I /Q /Y >nul
)

rem ---- 7. Install it on this PC, the same way everyone else will ----
echo  [6/6] Installing Zoe on this PC...
start "" "%SETUP%"

echo.
echo  ==========================================
echo    Done! Zoe-Setup-%VER%.exe is ready.
echo    It is in: %OUTDIR%
echo    Others get it from the invite link in Zoe:
echo    Settings - Shared learning - Invite others.
echo  ==========================================
echo.
pause
exit /b 0

:failed
echo.
echo  [X] The build failed. Send a screenshot of the messages above.
pause
exit /b 1
