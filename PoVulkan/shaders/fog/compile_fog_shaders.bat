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
"%SLANGC%" fog_raymarch.slang -entry csNoisy -stage compute %FLAGS% -o fog_raymarch_noisy.cs.spv || goto :fail
"%SLANGC%" fog_raymarch.slang -entry csReference -stage compute %FLAGS% -o fog_raymarch_reference.cs.spv || goto :fail
"%SLANGC%" sky_motion.slang -entry vsMain -stage vertex %FLAGS% -o sky_motion.vs.spv || goto :fail
"%SLANGC%" sky_motion.slang -entry fsMain -stage fragment %FLAGS% -o sky_motion.fs.spv || goto :fail
"%SLANGC%" fog_composite.slang -entry csComposite -stage compute %FLAGS% -o fog_composite.cs.spv || goto :fail
"%SLANGC%" fog_reproject.slang -entry csReproject -stage compute %FLAGS% -o fog_reproject.cs.spv || goto :fail
"%SLANGC%" fog_kpcn.slang -entry csKpcn -stage compute %FLAGS% -o fog_kpcn.cs.spv || goto :fail
rem froxel volumetric fog baseline (Wronski 2014 / Hillaire 2015)
"%SLANGC%" fog_froxel.slang -entry csInject -stage compute %FLAGS% -o fog_froxel_inject.cs.spv || goto :fail
"%SLANGC%" fog_froxel.slang -entry csIntegrate -stage compute %FLAGS% -o fog_froxel_integrate.cs.spv || goto :fail
"%SLANGC%" fog_froxel.slang -entry csApply -stage compute %FLAGS% -o fog_froxel_apply.cs.spv || goto :fail
rem cooperative-matrix variant (SPIR-V 1.6 + SPV_KHR_cooperative_matrix); validated with spirv-val even where the GPU lacks the extension
for %%C in (16 32 64) do (
	"%SLANGC%" fog_net_layer.slang -entry csLayer -stage compute %FLAGS% -DUSE_COOPMAT=0 -DMAXC=%%C -o fog_net_layer_scalar_c%%C.cs.spv || goto :fail
	"%SLANGC%" fog_net_layer.slang -entry csLayer -stage compute -target spirv -profile spirv_1_6 -O2 -matrix-layout-column-major -capability spvCooperativeMatrixKHR -DUSE_COOPMAT=1 -DMAXC=%%C -o fog_net_layer_coopmat_c%%C.cs.spv || goto :fail
	if exist "%VULKAN_SDK%\Bin\spirv-val.exe" "%VULKAN_SDK%\Bin\spirv-val.exe" --target-env vulkan1.3 fog_net_layer_coopmat_c%%C.cs.spv || goto :fail
)
rem fused tail: layer d1 + head + KPCN reconstruction in one dispatch
"%SLANGC%" fog_net_layer.slang -entry csLayer -stage compute %FLAGS% -DUSE_COOPMAT=0 -DMAXC=32 -DFUSE_TAIL=1 -o fog_net_tail_scalar.cs.spv || goto :fail
"%SLANGC%" fog_net_layer.slang -entry csLayer -stage compute -target spirv -profile spirv_1_6 -O2 -matrix-layout-column-major -capability spvCooperativeMatrixKHR -DUSE_COOPMAT=1 -DMAXC=32 -DFUSE_TAIL=1 -o fog_net_tail_coopmat.cs.spv || goto :fail
if exist "%VULKAN_SDK%\Bin\spirv-val.exe" "%VULKAN_SDK%\Bin\spirv-val.exe" --target-env vulkan1.3 fog_net_tail_coopmat.cs.spv || goto :fail


popd
echo [fog shaders] compiled
exit /b 0

:fail
popd
echo [fog shaders] compile FAILED
exit /b 1
