@echo off
REM Build the phase 0 acceptance check for the Direct3D 12 platform.
REM
REM   build.cmd [Release^|Debug] [directory holding rw.lib]
REM
REM The library is the d3d12 librw build, which the librw premake workspace
REM writes to lib\win-amd64-d3d12\<config>\rw.lib. Pass a different directory
REM as the second argument when the library comes from somewhere else, such as
REM a CMake build. Nothing here names an install path: Visual Studio is found
REM through vswhere, and the output goes to bin\ next to this script.
setlocal enableextensions
cd /d "%~dp0"

set CONFIG=%~1
if "%CONFIG%"=="" set CONFIG=Release
set LIBDIR=%~2
if "%LIBDIR%"=="" set LIBDIR=%~dp0..\..\..\lib\win-amd64-d3d12\%CONFIG%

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
    echo Build the d3d12 platform first: premake5 vs2022 in vendor/librw,
    echo then msbuild build\librw.sln /p:Platform=win-amd64-d3d12.
    exit /b 2
)

set OUT=%~dp0..\..\..\..\bin\selfcheck-d3d12
if not exist "%OUT%" mkdir "%OUT%"

echo Building the d3d12 self check against "%LIBDIR%"
pushd "%OUT%"
REM /MD, not the compiler default /MT: librw is built against the DLL runtime by
REM both of its build systems, and a probe linked against the static one fails
REM with __imp_* unresolved from every object it pulls out of rw.lib.
cl /nologo /EHsc /std:c++17 /W3 /MD /DRW_D3D12 "%~dp0selfcheck.cpp" ^
   /Fe:selfcheck.exe /link /LIBPATH:"%LIBDIR%" rw.lib
set CLFAILED=%errorlevel%
popd
if not "%CLFAILED%"=="0" exit /b 1

echo Running.
"%OUT%\selfcheck.exe"
exit /b %errorlevel%
