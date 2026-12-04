@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if not exist "runtime_exmr\python.exe" (
  echo Run install.cmd first.
  pause
  exit /b 1
)
echo Optional MoCapAnything V2 setup for animal and custom-rig capture. Close RGB MoCap before continuing.
echo The setup reuses the existing ExMR Python and CUDA runtime. Masks come from SAM 3.1 (Setup_SAM31.cmd).
echo Rig preprocessing uses Blender 4.5 from the character runtime or RGBMOCAP_BLENDER.
echo Review the MoCapAnything V2 code and weight terms (MIT), DINOv2 (Apache-2.0) and T5-base (Apache-2.0):
echo https://github.com/phongdaot/MocapAnything/blob/c99fb22c2f6001958c73c197065322b98ca0b93b/LICENSE
echo https://huggingface.co/kehong/MoCapAnythingV2-weights
echo https://huggingface.co/facebook/dinov2-large
echo https://huggingface.co/google-t5/t5-base
echo RMBG-1.4 is never downloaded or run. Truebones Zoo characters are not included; bring your own rigged FBX.
choice /c YN /n /m "I reviewed the upstream terms. Continue? [Y/N] "
if not "%errorlevel%"=="1" exit /b 1
"runtime_exmr\python.exe" -I -X utf8 -B tools\setup_mca2.py
set "mca2_result=%errorlevel%"
pause
exit /b %mca2_result%
