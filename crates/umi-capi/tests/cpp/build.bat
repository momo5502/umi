@echo off
rem Builds and runs the C++ smoke test against target\release\umi.dll. Run from the repo root
rem after `cargo build -p umi-capi --release`.
if not defined VCINSTALLDIR call "%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
if not defined VCINSTALLDIR for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath`) do call "%%i\VC\Auxiliary\Build\vcvars64.bat" >nul
if not exist target\cpp mkdir target\cpp
cl /nologo /EHsc /std:c++20 /W4 /WX /Icrates\umi-capi\include crates\umi-capi\tests\cpp\smoke.cpp /Fotarget\cpp\ /Fetarget\cpp\smoke.exe /link target\release\umi.dll.lib || exit /b 1
copy /y target\release\umi.dll target\cpp\ >nul
target\cpp\smoke.exe
