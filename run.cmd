@echo off
rem One-line entry points for Windows. Nothing to install.
rem
rem   run.cmd train      [data_dir] [epochs]
rem   run.cmd evaluate   [data_dir]
rem   run.cmd analyze    [data_dir]
rem   run.cmd gtsrb      [data_dir]
rem   run.cmd gtsrb-eval [data_dir]
rem
rem data_dir defaults to "data" (the folder the loaders download into).

setlocal
set "MODE=%~1"
set "DATA=%~2"
set "EPOCHS=%~3"
if "%DATA%"=="" set "DATA=data"
if "%EPOCHS%"=="" set "EPOCHS=20"

if /i "%MODE%"=="train" (
    python main.py --mode train --data-dir "%DATA%" --epochs %EPOCHS%
    goto end
)
if /i "%MODE%"=="evaluate" (
    python main.py --mode evaluate --data-dir "%DATA%"
    goto end
)
if /i "%MODE%"=="analyze" (
    python analyze.py --mode all --data-dir "%DATA%"
    goto end
)
if /i "%MODE%"=="selective" (
    python selective.py --dataset cifar10 --data-dir "%DATA%"
    goto end
)
if /i "%MODE%"=="gtsrb" (
    python main.py --mode train --dataset gtsrb --data-dir "%DATA%" --epochs 15 --output-dir outputs-gtsrb
    goto end
)
if /i "%MODE%"=="gtsrb-eval" (
    python main.py --mode evaluate --dataset gtsrb --data-dir "%DATA%" --checkpoint outputs-gtsrb/best.pt --output-dir outputs-gtsrb
    goto end
)

echo Usage:
echo   run.cmd train      [data_dir] [epochs]
echo   run.cmd evaluate   [data_dir]
echo   run.cmd analyze    [data_dir]
echo   run.cmd selective  [data_dir]
echo   run.cmd gtsrb      [data_dir]
echo   run.cmd gtsrb-eval [data_dir]
echo.
echo Example:
echo   run.cmd train D:/ai-data/cifar10 20

:end
endlocal
