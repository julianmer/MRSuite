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
rem           %USERPROFILE%\.mrsuite (by its short name, where the user name has a space) with
rem           Python and R (environment.yml), Octave's own Windows build beside it, MRSuite from
rem           this folder, and the GUI as a Start-menu and desktop shortcut. Nothing else on the
rem           PC is touched, and no administrator is asked. Run again, it installs anew.
rem
rem ################################################################################################
setlocal
cd /d "%~dp0"
if not defined MRSUITE_HOME set "MRSUITE_HOME=%USERPROFILE%\.mrsuite"
if not exist "%MRSUITE_HOME%\bin" mkdir "%MRSUITE_HOME%\bin"
rem a user name with a space: the folder by its short name, as Octave's own launcher takes its
rem folder, since Octave, as MRSuite starts it, takes no path with a space
if not "%MRSUITE_HOME%"=="%MRSUITE_HOME: =%" for %%I in ("%MRSUITE_HOME%") do set "MRSUITE_HOME=%%~sI"
if not "%MRSUITE_HOME%"=="%MRSUITE_HOME: =%" goto :spaced
set "MAMBA=%MRSUITE_HOME%\bin\micromamba.exe"
set "ENVIRONMENT=%MRSUITE_HOME%\env"
set "OCTAVE=octave-9.4.0-w64"
set "RUN="%MAMBA%" run --root-prefix "%MRSUITE_HOME%\micromamba" --prefix "%ENVIRONMENT%""

echo 1/6  micromamba, which fetches the environment
curl.exe -fL --progress-bar -o "%MAMBA%" ^
    https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64.exe
if errorlevel 1 goto :stopped

echo 2/6  Python and R, into %ENVIRONMENT%
"%MAMBA%" create --yes --root-prefix "%MRSUITE_HOME%\micromamba" --prefix "%ENVIRONMENT%" ^
    --file environment.yml
if errorlevel 1 goto :stopped

echo 3/6  Octave 9.4, which conda does not have for Windows (765 MB)
curl.exe -fL --progress-bar -o "%MRSUITE_HOME%\%OCTAVE%.zip" ^
    https://ftp.gnu.org/gnu/octave/windows/%OCTAVE%.zip
if errorlevel 1 goto :stopped
tar.exe -xf "%MRSUITE_HOME%\%OCTAVE%.zip" -C "%MRSUITE_HOME%"
if errorlevel 1 goto :stopped
del "%MRSUITE_HOME%\%OCTAVE%.zip"
rem on the environment's PATH whenever it is active, after its own programs
mkdir "%ENVIRONMENT%\etc\conda\activate.d" 2> nul
> "%ENVIRONMENT%\etc\conda\activate.d\octave.bat" ^
    echo @set "PATH=%%PATH%%;%MRSUITE_HOME%\%OCTAVE%\mingw64\bin"

echo 4/6  spant, built by R
rem the version mrsuite/r/dockerfile pins; R warns where a build fails, the check stops
%RUN% Rscript -e "remotes::install_version('spant', version = '4.4.0', upgrade = 'never', repos = 'https://cloud.r-project.org'); stopifnot(packageVersion('spant') == '4.4.0')"
if errorlevel 1 goto :stopped

echo 5/6  MRSuite and its Python toolboxes
rem MRSValidate's repository holds file names longer than Windows' 260 characters
set "GIT_CONFIG_COUNT=1"
set "GIT_CONFIG_KEY_0=core.longpaths"
set "GIT_CONFIG_VALUE_0=true"
%RUN% pip install . git+https://github.com/JohnLaMaster/MRSValidate.git
if errorlevel 1 goto :stopped

echo 6/6  the app
%RUN% mrsuite-gui --install
if errorlevel 1 goto :stopped
%RUN% mrsuite-gui --check

echo.
echo MRSuite is installed: open it from the Start menu or the desktop.
pause
exit /b 0

:spaced
echo MRSuite's folder has a space in its name, and this PC gives it no short name: set
echo MRSUITE_HOME to a folder without a space, and open this file again.

:stopped
echo.
echo The installation stopped; the lines above say where. Open this file again to retry.
pause
exit /b 1
