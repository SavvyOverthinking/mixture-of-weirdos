@echo off
REM Phase 3a Diagnostic Suite
REM Runs baseline analysis and inference-time sampling tests

echo ========================================
echo PHASE 3a: DIAGNOSTIC SUITE
echo ========================================
echo.
echo This will:
echo   1. Analyze baseline model behavior (what is 32.7%%?)
echo   2. Test inference-time sampling (can we get divergence?)
echo.
echo Estimated time: ~20 minutes
echo.

cd C:\Users\hamak\github\mixture_of_weirdos\TinyRecursiveModels

echo ========================================
echo STEP 1: Baseline Diagnostic
echo ========================================
echo.
echo Analyzing what the model actually learned...
echo.

python phase3a_diagnostic.py

if errorlevel 1 (
    echo.
    echo ERROR: Baseline diagnostic failed
    pause
    exit /b 1
)

echo.
echo ========================================
echo STEP 2: Inference-Time Sampling
echo ========================================
echo.
echo Testing if temperature/sampling creates divergence...
echo.

python phase3a_inference_sampling.py

if errorlevel 1 (
    echo.
    echo ERROR: Inference sampling failed
    pause
    exit /b 1
)

echo.
echo ========================================
echo PHASE 3a COMPLETE
echo ========================================
echo.
echo Results saved to: results\phase_3a_diagnostic\
echo.
echo Next steps depend on findings:
echo   - If baseline is stuck: Fix training first
echo   - If sampling shows divergence: Test weirdest-selection
echo   - If no divergence: Proceed to training-time diversity
echo.

pause
