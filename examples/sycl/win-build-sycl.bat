
::  MIT license
::  Copyright (C) 2024 Intel Corporation
::  SPDX-License-Identifier: MIT

SET "SSL=ON"
SET "OPENSSL_OPTION="
SET "AOT_OPTION="
SET "AOT_VALUE="
SET "SYCL_SUPPORT_XMX=ON"
SET "BUILD_MODE=test"

:PARSE_ARGS
IF "%~1"=="" GOTO ARGS_DONE
IF /I "%~1"=="--help" GOTO HELP
IF /I "%~1"=="ssl" GOTO ARG_SSL
IF /I "%~1"=="no-ssl" GOTO ARG_NO_SSL
IF /I "%~1"=="no-xmx" GOTO ARG_NO_XMX
IF /I "%~1"=="--aot" GOTO ARG_AOT
IF /I "%~1"=="--all" GOTO ARG_ALL
IF /I "%~1"=="--test" GOTO ARG_TEST
IF /I "%~1"=="--publish" GOTO ARG_PUBLISH
GOTO INVALID_ARG

:ARG_SSL
SET "SSL=ON"
SET "OPENSSL_OPTION="
GOTO NEXT_ARG

:ARG_NO_SSL
SET "SSL=OFF"
SET "OPENSSL_OPTION=-DLLAMA_OPENSSL=OFF"
GOTO NEXT_ARG

:ARG_NO_XMX
SET "SYCL_SUPPORT_XMX=OFF"
GOTO NEXT_ARG

:ARG_PUBLISH
SET "BUILD_MODE=publish"
GOTO NEXT_ARG

:ARG_ALL
SET "BUILD_MODE=all"
GOTO NEXT_ARG

:ARG_TEST
SET "BUILD_MODE=test"
GOTO NEXT_ARG

:ARG_AOT
IF "%~2"=="" GOTO MISSING_AOT
SET "AOT_VALUE=%~2"
IF "%AOT_VALUE:~0,2%"=="--" GOTO MISSING_AOT
SET "AOT_OPTION=-DGGML_SYCL_DEVICE_ARCH=%~2"
SHIFT
GOTO NEXT_ARG

:NEXT_ARG
SHIFT
GOTO PARSE_ARGS

:HELP
SET "ARG_ERROR=0"
GOTO PRINT_USAGE

:INVALID_ARG
SET "ARG_ERROR=1"
echo Error: unknown option '%~1'
GOTO PRINT_USAGE

:MISSING_AOT
SET "ARG_ERROR=1"
echo Error: --aot requires aot_flags

:PRINT_USAGE
echo Usage: win-build-sycl.bat [ssl^|no-ssl] [no-xmx] [--aot aot_flags] [--all^|--test^|--publish] [--help]
echo.
echo Options:
echo   ssl       Build with BoringSSL ^(default^)
echo   no-ssl    Build without BoringSSL
echo   no-xmx    Disable XMX ^(DPAS^) support
echo   --aot     Set SYCL AOT device architecture, e.g. arl-h,acm-g10,bmg-g21 or bmg-g21
echo   --all     Build the default configuration, then publish
echo   --test    Build only the default non-publish configuration ^(default^)
echo   --publish Build only publish\bin\llama.exe with static llama.cpp libraries
echo   --help    Print this help message
IF "%ARG_ERROR%"=="1" exit /B 1
exit /B 0

:ARGS_DONE

IF "%BUILD_MODE%"=="publish" GOTO PUBLISH

IF not exist build (mkdir build)
cd build
if %errorlevel% neq 0 goto ERROR

@call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 --force
if %errorlevel% neq 0 goto ERROR

cmake -G "Ninja" .. -DLLAMA_BUILD_BORINGSSL=%SSL% %OPENSSL_OPTION% -DLLAMA_OPENSSL=%SSL% ^
    -DGGML_SYCL=ON -DGGML_SYCL_SUPPORT_XMX=%SYCL_SUPPORT_XMX% ^
    "-DGGML_SYCL_DEVICE_ARCH=%AOT_VALUE%" -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx ^
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release ^
    "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=%CD%\bin" -DCMAKE_C_FLAGS= ^
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_COMMON=ON ^
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=ON
if %errorlevel% neq 0 goto ERROR

::  build all binary
cmake --build . -j
if %errorlevel% neq 0 goto ERROR

cd ..
IF "%BUILD_MODE%"=="all" GOTO PUBLISH
exit /B 0

:PUBLISH
IF not exist publish (mkdir publish)
cd publish
if %errorlevel% neq 0 goto ERROR

@call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 --force
if %errorlevel% neq 0 goto ERROR

SET "PUBLISH_XMX=ON"
IF "%SYCL_SUPPORT_XMX%"=="OFF" SET "PUBLISH_XMX=OFF"
if not exist "bin\oneapi_lib" mkdir "bin\oneapi_lib"
if errorlevel 1 goto ERROR

cmake -G "Ninja" .. -DCMAKE_BUILD_TYPE=Release "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=%CD%\bin" -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx ^
    "-DCMAKE_C_FLAGS=/Dfrexpf=ggml_sycl_frexpf" ^
    -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF ^
    -DGGML_NATIVE=OFF -DGGML_SYCL=ON ^
    -DGGML_SYCL_SUPPORT_XMX=%PUBLISH_XMX% "-DGGML_SYCL_DEVICE_ARCH=%AOT_VALUE%" ^
    -DMKL_LINK=dynamic -DMKL_SYCL_LINK=dynamic -DLLAMA_BUILD_BORINGSSL=%SSL% -DLLAMA_OPENSSL=%SSL% ^
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_COMMON=ON ^
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=ON
if %errorlevel% neq 0 goto ERROR

setlocal
set "CMAKE_TLS_VERIFY=0"
cmake --build . --config Release --target llama-app -j
if errorlevel 1 (
    endlocal
    echo Error: publish build failed.
    exit /B 1
)
endlocal

IF NOT DEFINED ONEAPI_ROOT SET "ONEAPI_ROOT=C:\Program Files (x86)\Intel\oneAPI"
for %%F in (
    "mkl\latest\bin\mkl_sycl_blas.6.dll"
    "mkl\latest\bin\mkl_core.3.dll"
    "mkl\latest\bin\mkl_def.3.dll"
    "mkl\latest\bin\mkl_avx2.3.dll"
    "mkl\latest\bin\mkl_tbb_thread.3.dll"
    "mkl\latest\bin\mkl_intel_thread.3.dll"
    "mkl\latest\bin\libimalloc.dll"
    "compiler\latest\bin\ur_adapter_level_zero.dll"
    "compiler\latest\bin\ur_adapter_level_zero_v2.dll"
    "compiler\latest\bin\ur_loader_shared.dll"
    "compiler\latest\bin\ur_win_proxy_loader.dll"
    "compiler\latest\bin\sycl9.dll"
    "compiler\latest\bin\svml_dispmd.dll"
    "compiler\latest\bin\libmmd.dll"
    "compiler\latest\bin\libiomp5md.dll"
    "dnnl\latest\bin\dnnl.dll"
    "tbb\latest\bin\tbb12.dll"
    "tcm\latest\bin\tcm.dll"
    "tcm\latest\bin\libhwloc-15.dll"
    "umf\latest\bin\umf.dll"
) do (
    call :COPY_DLL "%ONEAPI_ROOT%\%%~F"
    if errorlevel 1 exit /B 1
)
for %%F in ("%ONEAPI_ROOT%\compiler\latest\bin\sycl-jit*.dll" "%ONEAPI_ROOT%\tbb\latest\bin\tbbmalloc*.dll") do (
    if exist "%%~F" call :COPY_DLL "%%~F"
    if errorlevel 1 exit /B 1
)

SET "ZE_LOADER="
for /f "delims=" %%F in ('where ze_loader.dll 2^>nul') do if not defined ZE_LOADER SET "ZE_LOADER=%%F"
if not defined ZE_LOADER if defined LEVEL_ZERO_V1_SDK_PATH for /f "delims=" %%F in ('where /R "%LEVEL_ZERO_V1_SDK_PATH%" ze_loader.dll 2^>nul') do if not defined ZE_LOADER SET "ZE_LOADER=%%F"
if not defined ZE_LOADER for /f "delims=" %%F in ('where /R "%ONEAPI_ROOT%" ze_loader.dll 2^>nul') do if not defined ZE_LOADER SET "ZE_LOADER=%%F"
if not defined ZE_LOADER (
    echo Error: ze_loader.dll not found in PATH, the Level Zero SDK, or oneAPI.
    exit /B 1
)
call :COPY_DLL "%ZE_LOADER%"
if errorlevel 1 exit /B 1

where dumpbin.exe >nul 2>&1
if errorlevel 1 (
    echo Error: dumpbin.exe not found. Use a Visual Studio developer prompt.
    exit /B 1
)
dumpbin /dependents "bin\llama.exe" >nul
if errorlevel 1 (
    echo Error: failed to inspect llama.exe dependencies.
    exit /B 1
)
dumpbin /dependents "bin\llama.exe" | findstr /I /R /C:"llama.*\.dll" /C:"ggml.*\.dll" /C:"mtmd.*\.dll" /C:"server-context.*\.dll" >nul
if not errorlevel 1 (
    echo Error: published llama.exe depends on a llama.cpp DLL.
    exit /B 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "..\examples\sycl\win-check-dlls.ps1" -BinDir "bin" -IncludeExecutables
if errorlevel 1 exit /B 1

echo Published binary: publish\bin\llama.exe
echo Intel runtime libraries: publish\bin\oneapi_lib
cd ..
exit /B 0

:COPY_DLL
if exist "%~1" goto COPY_DLL_FOUND
echo Error: required runtime DLL not found: "%~1"
exit /B 1
:COPY_DLL_FOUND
if exist "bin\%~nx1" (
    del /Q "bin\%~nx1" >nul
    if errorlevel 1 exit /B 1
)
copy /Y "%~1" "bin\oneapi_lib\" >nul
exit /B %errorlevel%

:ERROR
echo comomand error: %errorlevel%
exit /B %errorlevel%
