@echo off
set WANDB_MODE=disabled
set TORCH_COMPILE_DISABLE=1

echo ========================================
echo EXPERIMENT 2: PHILOSOPHICAL DIVERSITY
echo ========================================
echo Training 5 models with different problem-solving strategies
echo Estimated time: ~12 hours total
echo Starting at %TIME%
echo.

echo [1/5] Training Lateral Thinker...
call train_lateral.bat
if errorlevel 1 (
    echo ERROR: Lateral Thinker training failed
    exit /b 1
)
echo.

echo [2/5] Training Deep Analyzer...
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
echo ALL TRAINING COMPLETE!
echo Finished at %TIME%
echo ========================================
echo.
echo All 5 philosophical models trained successfully:
echo   - lateral_thinker
echo   - deep_analyzer
echo   - assumption_challenger
echo   - systematic_decomposer
echo   - fast_matcher
echo.
echo Ready for Mixture of Weirdos evaluation!
echo Run: python evaluate_philosophical.py
echo ========================================
