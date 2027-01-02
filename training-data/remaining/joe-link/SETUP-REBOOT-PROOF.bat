@echo off
setlocal EnableExtensions
title Joe Link -- Reboot-Proof Setup
mode con: cols=110 lines=50 >nul 2>&1

REM ================================================================
REM  SETUP-REBOOT-PROOF.bat
REM
REM  Makes this PC come back on its own after a reboot:
REM    PART 1: Windows signs Cory in automatically (no PIN
REM            prompt), using Microsoft's own Autologon tool.
REM    PART 2: Joe Link starts by itself at sign-in.
REM
REM  Cory approved the Joe Link autostart on Nov 29, 2026.
REM  That approval is his explicit say-so for THIS ONE
REM  autostart -- the sanctioned exception to the standing
REM  no-autostart rule. This script adds nothing else to
REM  startup, and it changes nothing else.
REM
REM  This script NEVER asks for, sees, sends, or stores a
REM  password. Cory types his Windows password into the
REM  Autologon window himself. Joe never sees it.
REM ================================================================

set "JLDIR=D:\Dropbox\Dropbox\joe-link"
set "TOOLSDIR=%JLDIR%\tools"
set "AUTOLOGON=%TOOLSDIR%\Autologon64.exe"
set "DLURL=https://live.sysinternals.com/Autologon64.exe"
set "STARTUPDIR=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "SHORTCUT=%STARTUPDIR%\Joe Link.lnk"

REM ---------- Get administrator rights (one UAC prompt) ----------
net session >nul 2>&1
if not errorlevel 1 goto is_admin
if /i "%~1"=="elevated" goto elevate_failed
echo.
echo  ============================================================
echo   This setup needs administrator rights.
echo   Windows is about to show one prompt -- click YES on it.
echo   This window will close and reopen as administrator.
echo  ============================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -ArgumentList 'elevated' -Verb RunAs"
exit /b
:elevate_failed
echo.
echo  ERROR: still not running as administrator.
echo  Right-click this file and choose "Run as administrator".
echo.
pause
exit /b 1
:is_admin

REM ---------- Step 1: get and verify the Autologon tool ----------
cls
echo.
echo  ############################################################
echo  #                                                          #
echo  #   JOE LINK -- REBOOT-PROOF SETUP                         #
echo  #                                                          #
echo  #   After this setup, a reboot brings the PC back by       #
echo  #   itself: Windows signs you in (no PIN), then Joe        #
echo  #   Link starts on its own, so Joe can reach the PC        #
echo  #   again without you touching anything.                   #
echo  #                                                          #
echo  ############################################################
echo.
echo  STEP 1 of 3: Getting Microsoft's Autologon tool...
echo.
if not exist "%TOOLSDIR%" mkdir "%TOOLSDIR%"
if exist "%AUTOLOGON%" goto verify_tool
echo  Downloading from live.sysinternals.com (Microsoft)...
curl.exe -L --fail -o "%AUTOLOGON%" "%DLURL%"
if not errorlevel 1 goto verify_tool
echo  First download try failed -- trying the backup downloader...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%DLURL%' -OutFile '%AUTOLOGON%'"
if exist "%AUTOLOGON%" goto verify_tool
echo.
echo  ERROR: the download failed. Check the internet
echo  connection and run this setup again.
echo  Nothing was run, and no settings were changed.
echo.
pause
exit /b 1

:verify_tool
REM  Verify before trusting it: plausible size, and a valid
REM  Microsoft signature on the file. It is never run unverified.
set "FKB=0"
for %%F in ("%AUTOLOGON%") do set /a FKB=%%~zF / 1024
if %FKB% LSS 50 goto bad_tool
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s = Get-AuthenticodeSignature '%AUTOLOGON%'; if ($s.Status -eq 'Valid' -and $s.SignerCertificate.Subject -match 'Microsoft') { Set-Content -Path '%TEMP%\jl-sig.txt' -Value 'OK' } else { Set-Content -Path '%TEMP%\jl-sig.txt' -Value 'BAD' }"
set "SIGRESULT="
if exist "%TEMP%\jl-sig.txt" set /p SIGRESULT=<"%TEMP%\jl-sig.txt"
if exist "%TEMP%\jl-sig.txt" del "%TEMP%\jl-sig.txt" >nul 2>&1
if /i not "%SIGRESULT%"=="OK" goto bad_tool
echo  Tool OK: Autologon64.exe, %FKB% KB.
echo  Verified: downloaded from Microsoft's Sysinternals site,
echo  and its digital signature checks out as Microsoft's.
echo.
goto step2
:bad_tool
echo.
echo  ERROR: Autologon64.exe did not pass verification
echo  (size %FKB% KB, signature result: %SIGRESULT%).
echo  The file was NOT run. It was left sitting in:
echo    %TOOLSDIR%
echo  Tell Joe -- do not run it by hand.
echo.
pause
exit /b 1

REM ---------- Step 2: Joe Link startup shortcut ----------
:step2
echo  STEP 2 of 3: Putting Joe Link in your Startup folder...
echo.
if not exist "%STARTUPDIR%" mkdir "%STARTUPDIR%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$w = New-Object -ComObject WScript.Shell; $l = $w.CreateShortcut('%SHORTCUT%'); $l.TargetPath = '%JLDIR%\RUN-JOE-LINK.bat'; $l.WorkingDirectory = '%JLDIR%'; $l.Description = 'Joe Link -- starts at sign-in (approved by Cory, Nov 29 2026)'; $l.Save()"
if exist "%SHORTCUT%" goto shortcut_ok
echo.
echo  ERROR: the Startup shortcut could not be created,
echo  so Joe Link would not start by itself. Tell Joe.
echo.
pause
exit /b 1
:shortcut_ok
echo  Done: the "Joe Link" shortcut is in your Startup folder.
echo  (Running this setup again will not duplicate it.)
echo.

REM ---------- Step 3: Autologon, Cory's hands only ----------
echo  STEP 3 of 3: Turning on automatic sign-in.
echo.
echo  ============================================================
echo   READ THIS -- IT IS THE ONLY PART NEEDING YOUR HANDS
echo  ============================================================
echo.
echo   The Microsoft Autologon window is about to open.
echo   (If a license window pops up first, click AGREE.)
echo.
echo   In the Autologon window:
echo     - Username should say:  coryo
echo     - Domain should say:    MAINPC
echo       (If they are blank, type them in exactly like that.)
echo     - Password: type YOUR WINDOWS ACCOUNT PASSWORD.
echo       That is the password -- NOT the PIN.
echo       You type it into Microsoft's window yourself.
echo       This script never sees it. Joe never sees it.
echo.
echo   Then click ENABLE.
echo   When it says "Autologon successfully configured",
echo   the setup is done -- close that window and come
echo   back here for the wrap-up.
echo.
echo  ============================================================
echo.
echo  Press any key to open the Autologon window...
pause >nul
start "" "%AUTOLOGON%"
echo.
echo  Autologon is open now. Finish in that window, then
echo  come back here and press any key for the wrap-up.
echo.
pause

REM ---------- Wrap-up and how to undo ----------
cls
echo.
echo  ############################################################
echo  #   SETUP DONE                                             #
echo  ############################################################
echo.
echo   From now on, when this PC reboots:
echo     1. Windows signs you in by itself -- no PIN prompt.
echo     2. Joe Link starts by itself a few seconds later.
echo.
echo   TEST IT WHEN YOU ARE READY: restart the PC and do not
echo   touch anything. You should land on your desktop, and
echo   Joe Link should be running.
echo.
echo  ------------------------------------------------------------
echo   HOW TO UNDO (either part, any time)
echo  ------------------------------------------------------------
echo   Automatic sign-in OFF:
echo     Run Autologon64.exe and click DISABLE:
echo       %AUTOLOGON%
echo   Joe Link autostart OFF:
echo     Delete the "Joe Link" shortcut in this folder:
echo       %STARTUPDIR%
echo  ------------------------------------------------------------
echo.
echo   If sign-in ever fails after a reboot, nothing is
echo   broken: just sign in with your PIN like today, then
echo   turn Autologon off with the DISABLE step above.
echo.
pause
exit /b 0
