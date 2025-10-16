@echo off
echo ========================================
echo CLEAN TRAINING RUN - ALL 5 TRM VARIANTS
echo ========================================
echo.
echo Training all 5 models for 500 epochs each
echo Estimated time: ~12 hours total
echo Starting at %TIME%
echo.

echo [1/5] Training Conservative variant...
call train_conservative.bat
if errorlevel 1 (
    echo ERROR: Conservative training failed
    exit /b 1
)
echo.

echo [2/5] Training Deep variant...
call train_deep.bat
if errorlevel 1 (
    echo ERROR: Deep training failed
    exit /b 1
)
echo.

echo [3/5] Training Fast variant...
call train_fast.bat
if errorlevel 1 (
    echo ERROR: Fast training failed
    exit /b 1
)
echo.

echo [4/5] Training Exploratory variant...
call train_exploratory.bat
if errorlevel 1 (
    echo ERROR: Exploratory training failed
    exit /b 1
)
echo.

echo [5/5] Training Wide variant...
call train_wide.bat
if errorlevel 1 (
    echo ERROR: Wide training failed
    exit /b 1
)
echo.

echo ========================================
echo ALL TRAINING COMPLETE!
echo Finished at %TIME%
echo ========================================
echo.
echo All 5 models trained successfully:
echo   - trm_conservative_v2
echo   - trm_deep_v2
echo   - trm_fast_v2
echo   - trm_exploratory_v2
echo   - trm_wide_v2
echo.
echo Ready for Mixture of Weirdos evaluation!
