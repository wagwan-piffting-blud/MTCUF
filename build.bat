@echo off
rem Build mtcuf\mtcuf.dll from src\ (CUDA evidence kernel + OpenMP decoder), x64.
rem CUDA 12.9 because driver 576.x supports CUDA <= 12.9; sm_89 = RTX 40xx (Ada). Override with CUDA_PATH_MTCUF / MTCUF_ARCH.
setlocal
if not defined CUDA_PATH_MTCUF set "CUDA_PATH_MTCUF=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
if not defined MTCUF_ARCH set "MTCUF_ARCH=sm_89"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul || (
    echo build: vcvars64 failed
    exit /b 1
)
cd /d "%~dp0"
if not exist obj mkdir obj
cl /nologo /c /O2 /arch:AVX2 /W4 /MT /openmp src\mtcuf_core.c /Foobj\mtcuf_core.obj || exit /b 1
cl /nologo /c /O2 /arch:AVX2 /W4 /MT /openmp src\mtcuf_frame.c /Foobj\mtcuf_frame.obj || exit /b 1
"%CUDA_PATH_MTCUF%\bin\nvcc.exe" -c -O3 -arch=%MTCUF_ARCH% -Xcompiler "/MT /W3 /nologo" -o obj\mtcuf_gpu.obj ^
    src\mtcuf_gpu.cu || exit /b 1
link /nologo /DLL /OUT:mtcuf\mtcuf.dll /IMPLIB:obj\mtcuf.lib obj\mtcuf_core.obj obj\mtcuf_frame.obj obj\mtcuf_gpu.obj ^
    /LIBPATH:"%CUDA_PATH_MTCUF%\lib\x64" cudart_static.lib || exit /b 1
echo built %~dp0mtcuf\mtcuf.dll
endlocal
exit /b 0
