@echo off
rem ################################################################################################
rem                                     Install MRSuite.bat
rem ################################################################################################
rem
rem  Authors: J. P. Merkofer (j.p.merkofer@tue.nl)
rem
rem  Created: 2026-12-18
rem
rem  Purpose: MRSuite on Windows by a double-click: an environment of its own under
rem           %USERPROFILE%\.mrsuite (%SystemDrive%\MRSuite\<user>, where the user name has a
rem           space) with Python and R (environment.yml), Octave's own Windows build beside it,
rem           MRSuite from this folder, and the GUI as a Start-menu and desktop shortcut. Nothing
rem           else on the PC is touched, and no administrator is asked. Run again, it installs
rem           anew.
rem
rem ################################################################################################
setlocal
cd /d "%~dp0"
if not defined MRSUITE_HOME set "MRSUITE_HOME=%USERPROFILE%\.mrsuite"
rem a user name with a space: a folder without one, as MSYS2 and Rtools take theirs, since
rem pip's programs, and Octave as MRSuite starts it, take no path with a space
if not "%MRSUITE_HOME%"=="%MRSUITE_HOME: =%" set "MRSUITE_HOME=%SystemDrive%\MRSuite\%USERNAME: =%"
set "MAMBA=%MRSUITE_HOME%\bin\micromamba.exe"
set "ENVIRONMENT=%MRSUITE_HOME%\env"
set "OCTAVE=octave-9.4.0-w64"
set "RUN="%MAMBA%" run --root-prefix "%MRSUITE_HOME%\micromamba" --prefix "%ENVIRONMENT%""
if not exist "%MRSUITE_HOME%\bin" mkdir "%MRSUITE_HOME%\bin"

echo 1/6  micromamba, which fetches the environment
curl.exe -fL --progress-bar -o "%MAMBA%" ^
    https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64.exe
if %errorlevel% neq 0 goto :stopped

echo 2/6  Python and R, into %ENVIRONMENT%
"%MAMBA%" create --yes --root-prefix "%MRSUITE_HOME%\micromamba" --prefix "%ENVIRONMENT%" ^
    --file environment.yml
if %errorlevel% neq 0 goto :stopped

echo 3/6  Octave 9.4, which conda does not have for Windows (765 MB)
curl.exe -fL --progress-bar -o "%MRSUITE_HOME%\%OCTAVE%.zip" ^
    https://ftp.gnu.org/gnu/octave/windows/%OCTAVE%.zip
if %errorlevel% neq 0 goto :stopped
tar.exe -xf "%MRSUITE_HOME%\%OCTAVE%.zip" -C "%MRSUITE_HOME%"
if %errorlevel% neq 0 goto :stopped
del "%MRSUITE_HOME%\%OCTAVE%.zip"
rem on the environment's PATH whenever it is active, after its own programs
mkdir "%ENVIRONMENT%\etc\conda\activate.d" 2> nul
> "%ENVIRONMENT%\etc\conda\activate.d\octave.bat" ^
    echo @set "PATH=%%PATH%%;%MRSUITE_HOME%\%OCTAVE%\mingw64\bin"

echo 4/6  spant, built by R
rem the version mrsuite/r/dockerfile pins; R warns where a build fails, the check stops
%RUN% Rscript -e "remotes::install_version('spant', version = '4.4.0', upgrade = 'never', repos = 'https://cloud.r-project.org'); stopifnot(packageVersion('spant') == '4.4.0')"
if %errorlevel% neq 0 goto :stopped

echo 5/6  MRSuite and its Python toolboxes
rem MRSValidate's repository holds file names longer than Windows' 260 characters
set "GIT_CONFIG_COUNT=1"
set "GIT_CONFIG_KEY_0=core.longpaths"
set "GIT_CONFIG_VALUE_0=true"
%RUN% pip install . git+https://github.com/JohnLaMaster/MRSValidate.git
if %errorlevel% neq 0 goto :stopped

echo 6/6  the app
%RUN% mrsuite-gui --install
if %errorlevel% neq 0 goto :stopped
%RUN% mrsuite-gui --check

echo.
echo MRSuite is installed: open it from the Start menu or the desktop.
pause
exit /b 0

:stopped
echo.
echo The installation stopped; the lines above say where. Open this file again to retry.
pause
exit /b 1
