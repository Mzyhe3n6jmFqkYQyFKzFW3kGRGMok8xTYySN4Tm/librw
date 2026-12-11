@echo off
REM Build and run the phase 0 Vulkan probe: instance, device, one cleared frame.
REM
REM   build.cmd
REM
REM Needs VULKAN_SDK in the environment, which the SDK installer sets. Nothing
REM here names an install path: Visual Studio is found through vswhere, the
REM Vulkan SDK through the variable, and the output goes to bin\ next to this
REM script.
setlocal enableextensions
cd /d "%~dp0"

if not defined VULKAN_SDK (
    echo VULKAN_SDK is not set: install the Vulkan SDK, or set it to the SDK root.
    exit /b 2
)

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

set OUT=%~dp0..\..\..\..\bin\vulkan-probe
if not exist "%OUT%" mkdir "%OUT%"

echo Building the vulkan probe against "%VULKAN_SDK%"
pushd "%OUT%"
cl /nologo /EHsc /std:c++17 /W3 /MD /I"%VULKAN_SDK%\Include" "%~dp0vktest.cpp" ^
   /Fe:vktest.exe /link /LIBPATH:"%VULKAN_SDK%\Lib" vulkan-1.lib
set CLFAILED=%errorlevel%
popd
if not "%CLFAILED%"=="0" exit /b 1

echo Running.
"%OUT%\vktest.exe"
exit /b %errorlevel%
