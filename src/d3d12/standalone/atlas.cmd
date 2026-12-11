@echo off
REM Build and run the atlas probe for the Direct3D 12 texture path.
REM
REM   atlas.cmd
REM
REM The library is the d3d12 librw build: lib\win-amd64-d3d12\ReleaseStatic\rw.lib.
setlocal enableextensions
cd /d "%~dp0"

set CONFIG=ReleaseStatic
set LIBDIR=%~dp0..\..\..\lib\win-amd64-d3d12\%CONFIG%

set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
if not exist "%VSWHERE%" (
    echo No Visual Studio Installer found: is a C++ workload installed?
    exit /b 2
)
set VSPATH=
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VSPATH=%%i
if not defined VSPATH (
    echo No Visual Studio with the C++ toolset found.
    exit /b 2
)
call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo Could not initialise the Visual Studio environment.
    exit /b 2
)

if not exist "%LIBDIR%\rw.lib" (
    echo rw.lib is missing in "%LIBDIR%"
    echo Build the d3d12 platform first.
    exit /b 2
)

set OUT=%~dp0..\..\..\..\bin\atlas-d3d12
if not exist "%OUT%" mkdir "%OUT%"

echo Building the d3d12 atlas probe against "%LIBDIR%"
pushd "%OUT%"
cl /nologo /EHsc /std:c++17 /W3 /MD /DRW_D3D12 "%~dp0atlas.cpp" ^
   /Fe:atlas.exe /link /LIBPATH:"%LIBDIR%" rw.lib user32.lib gdi32.lib
set CLFAILED=%errorlevel%
popd
if not "%CLFAILED%"=="0" exit /b 1

echo Running.
pushd "%~dp0..\..\..\..\.."
"%OUT%\atlas.exe"
set RUNFAILED=%errorlevel%
popd
exit /b %RUNFAILED%
