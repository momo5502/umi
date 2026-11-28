@echo off
rem Builds bench.exe against an extracted QBDI SDK. Usage: set QBDI_DIR=<sdk> & build.bat
if "%QBDI_DIR%"=="" (echo set QBDI_DIR to the QBDI SDK root & exit /b 1)
if not defined VCINSTALLDIR call "%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if not exist out mkdir out
ml64 /nologo /c /Foout\kernels.obj kernels.asm || exit /b 1
cl /nologo /O2 /EHsc /MD /std:c++17 /I"%QBDI_DIR%\include" bench.cpp out\kernels.obj /Foout\ /Feout\bench.exe /link "%QBDI_DIR%\lib\QBDI.lib" || exit /b 1
copy /y "%QBDI_DIR%\lib\QBDI.dll" out\ >nul
