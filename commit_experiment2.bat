@echo off
REM Commit and push Experiment 2 results to GitHub

echo ========================================
echo COMMITTING EXPERIMENT 2 RESULTS
echo ========================================

cd C:\Users\hamak\github\mixture_of_weirdos

echo.
echo Adding all changes...
git add .

echo.
echo Committing...
git commit -m "Experiment 2: Philosophical diversity training - null result

- Trained 5 models with different problem-solving philosophies
- Lateral Thinker, Deep Analyzer, Challenger, Decomposer, Fast Matcher
- Result: 0.0 divergence across all 300 test cases (same as Exp 1)
- All models converged to identical 32.7%% accuracy
- Key finding: Philosophical constraints insufficient for behavioral diversity
- Need active diversity mechanisms (different data, diversity loss, etc.)
- Documentation: Full analysis in docs/EXPERIMENT_2.md
- Preparing for Experiment 3 with forced diversity"

echo.
echo Pushing to GitHub...
git push origin main

echo.
echo ========================================
echo EXPERIMENT 2 RESULTS PUSHED!
echo ========================================
echo.
echo View at: https://github.com/SavvyOverthinking/mixture-of-weirdos
echo.

pause
