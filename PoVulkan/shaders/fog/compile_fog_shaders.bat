@echo off
rem Compiles the fog pipeline's Slang shaders to SPIR-V (run automatically as a pre-build step).
rem Uses the same Slang release the engine links against, falling back to the Vulkan SDK's slangc.
setlocal
set "SLANGC=C:\GitPackages\slang-2026.19-windows-x86_64\bin\slangc.exe"
if not exist "%SLANGC%" set "SLANGC=%VULKAN_SDK%\Bin\slangc.exe"
if not exist "%SLANGC%" (
	echo [fog shaders] slangc not found
	exit /b 1
)
pushd "%~dp0"
set FLAGS=-target spirv -profile spirv_1_5 -O2 -matrix-layout-column-major

"%SLANGC%" shadow_depth.slang -entry vsMain -stage vertex %FLAGS% -o shadow_depth.vs.spv || goto :fail
"%SLANGC%" debug_view.slang -entry vsMain -stage vertex %FLAGS% -o debug_view.vs.spv || goto :fail
"%SLANGC%" debug_view.slang -entry fsMain -stage fragment %FLAGS% -o debug_view.fs.spv || goto :fail

popd
echo [fog shaders] compiled
exit /b 0

:fail
popd
echo [fog shaders] compile FAILED
exit /b 1
