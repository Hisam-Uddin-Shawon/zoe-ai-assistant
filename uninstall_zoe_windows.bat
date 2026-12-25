@echo off
setlocal EnableExtensions
title Uninstall Zoe

echo.
echo  This removes the Zoe app and its shortcuts.
echo.
choice /c YN /m " Continue"
if errorlevel 2 exit /b 0

taskkill /im Zoe.exe /f >nul 2>&1
rmdir /s /q "%ProgramData%\Zoe" 2>nul
rmdir /s /q "%LOCALAPPDATA%\Programs\Zoe" 2>nul
del /q "%APPDATA%\Microsoft\Windows\Start Menu\Programs\Zoe.lnk" 2>nul
del /q "%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Zoe.lnk" 2>nul
powershell -NoProfile -Command "Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path ([Environment]::GetFolderPath('Desktop')) 'Zoe.lnk')"
echo  Zoe app removed.

echo.
echo  Your data (chats, learning, Gemini key, notes) is in:
echo    %APPDATA%\Zoe
echo  (If you moved it to Google Drive or another drive in Settings, that copy is not touched.)
choice /c YN /m " Delete your data too (cannot be undone)"
if errorlevel 2 goto done
rmdir /s /q "%APPDATA%\Zoe" 2>nul
echo  Data deleted.

:done
echo.
echo  Finished.
pause
