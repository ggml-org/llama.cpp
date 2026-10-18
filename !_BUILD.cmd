pushd C:\Users\wawer\Desktop\GIT_Projects\llama.cpp

cmake -B build -G "Visual Studio 18 2026" -A x64 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
ECHO sprawdz czy build PRZESZEDL
pause
cls
REM cmake --build build --config Release -j 12
cmake --build build --config Release -j 12 --target llama-server llama-cli
ECHO sprawdz czy build PRZESZEDL
pause
cls
cd build\bin\Release
llama-cli.exe --list-devices
ECHO tu powinny znaleźć sie moje karty graficzne.
pause
popd