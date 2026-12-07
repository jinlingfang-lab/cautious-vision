@echo off
rem One-line entry points for Windows.
rem
rem   run.cmd train            [data_dir] [epochs]
rem   run.cmd evaluate         [data_dir]
rem   run.cmd analyze          [data_dir]
rem   run.cmd selective        [data_dir]
rem   run.cmd gtsrb            [data_dir]
rem   run.cmd gtsrb-eval       [data_dir]
rem   run.cmd gtsrb-robustness [data_dir]
rem   run.cmd ensemble         [dataset] [data_dir] [epochs]
rem   run.cmd reliability      [dataset] [data_dir]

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
if /i "%MODE%"=="gtsrb-robustness" (
    python analyze.py --mode robustness --dataset gtsrb --data-dir "%DATA%" --checkpoint outputs-gtsrb/best.pt --output-dir outputs-gtsrb
    goto end
)
if /i "%MODE%"=="ensemble" (
    set "DS=%~2"
    set "ENS_DATA=%~3"
    set "ENS_EPOCHS=%~4"
    if "%DS%"=="" set "DS=cifar10"
    if "%ENS_DATA%"=="" set "ENS_DATA=data"
    if "%ENS_EPOCHS%"=="" set "ENS_EPOCHS=20"
    python train_ensemble.py --dataset "%DS%" --data-dir "%ENS_DATA%" --epochs %ENS_EPOCHS% --out-root "outputs-ens/%DS%"
    goto end
)
if /i "%MODE%"=="reliability" (
    set "DS=%~2"
    set "REL_DATA=%~3"
    if "%DS%"=="" set "DS=cifar10"
    if "%REL_DATA%"=="" set "REL_DATA=data"
    python reliability.py --dataset "%DS%" --data-dir "%REL_DATA%" --ens-dir "outputs-ens/%DS%" --output-dir "outputs-ens/%DS%"
    goto end
)

echo Usage:
echo   run.cmd train            [data_dir] [epochs]
echo   run.cmd evaluate         [data_dir]
echo   run.cmd analyze          [data_dir]
echo   run.cmd selective        [data_dir]
echo   run.cmd gtsrb            [data_dir]
echo   run.cmd gtsrb-eval       [data_dir]
echo   run.cmd gtsrb-robustness [data_dir]
echo   run.cmd ensemble         [dataset] [data_dir] [epochs]
echo   run.cmd reliability      [dataset] [data_dir]
echo.
echo Example:
echo   run.cmd train D:/ai-data/cifar10 20
echo   run.cmd ensemble cifar10 D:/ai-data/cifar10 20

:end
endlocal
