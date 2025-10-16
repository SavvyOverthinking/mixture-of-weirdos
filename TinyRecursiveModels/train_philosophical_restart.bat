@echo off
set WANDB_MODE=disabled
set TORCH_COMPILE_DISABLE=1

echo ========================================
echo EXPERIMENT 2: PHILOSOPHICAL DIVERSITY
echo RESTARTING FROM DEEP ANALYZER
echo ========================================
echo.
echo Lateral Thinker: COMPLETE (skipping)
echo.

echo [2/5] Training Deep Analyzer (FIXED CONFIG)...
call train_deep_analyzer.bat
if errorlevel 1 (
    echo ERROR: Deep Analyzer training failed
    exit /b 1
)
echo.

echo [3/5] Training Assumption Challenger...
call train_challenger.bat
if errorlevel 1 (
    echo ERROR: Challenger training failed
    exit /b 1
)
echo.

echo [4/5] Training Systematic Decomposer...
call train_decomposer.bat
if errorlevel 1 (
    echo ERROR: Decomposer training failed
    exit /b 1
)
echo.

echo [5/5] Training Fast Pattern Matcher...
call train_fast_matcher.bat
if errorlevel 1 (
    echo ERROR: Fast Matcher training failed
    exit /b 1
)
echo.

echo ========================================
echo TRAINING COMPLETE!
echo Finished at %TIME%
echo ========================================
echo.
echo All 5 philosophical models ready:
echo   - lateral_thinker (DONE)
echo   - deep_analyzer (DONE)
echo   - assumption_challenger (DONE)
echo   - systematic_decomposer (DONE)
echo   - fast_matcher (DONE)
echo.
echo Run: python evaluate_philosophical.py
echo ========================================
