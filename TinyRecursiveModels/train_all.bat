@echo off
echo ========================================
echo TRAINING ALL 5 TRM VARIANTS SEQUENTIALLY
echo ========================================
echo.
echo This will take approximately 12-15 hours
echo Starting at %TIME%
echo.

echo [1/5] Training Conservative variant...
call train_conservative.bat
echo.

echo [2/5] Training Deep variant...
call train_deep.bat
echo.

echo [3/5] Training Fast variant...
call train_fast.bat
echo.

echo [4/5] Training Exploratory variant...
call train_exploratory.bat
echo.

echo [5/5] Training Wide variant...
call train_wide.bat
echo.

echo ========================================
echo ALL TRAINING COMPLETE!
echo Started: %TIME%
echo ========================================
