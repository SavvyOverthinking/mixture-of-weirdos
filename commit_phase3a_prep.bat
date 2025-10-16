@echo off
REM Commit Phase 3a preparation to GitHub

echo ========================================
echo COMMITTING PHASE 3a PREPARATION
echo ========================================

cd C:\Users\hamak\github\mixture_of_weirdos

echo.
echo Adding all changes...
git add .

echo.
echo Committing...
git commit -m "Phase 3a: Diagnostic suite + Active diversity designs

READY TO RUN:
- Baseline diagnostic script (what is 32.7%?)
- Inference-time sampling test (can we get divergence?)
- Master diagnostic runner

DESIGN DOCUMENTS:
- Phase 3b: Information Asymmetry implementation
- Phase 3c: Representation Diversity implementation (RECOMMENDED)
- Phase 3 Master Roadmap with decision tree

KEY CHANGES:
- Learned from Exp 1 & 2: Passive diversity insufficient
- Testing active forcing mechanisms (different data/representations)
- Clear decision points based on diagnostic results
- Publication strategy: embrace null results as story

NEXT: Run diagnostics and choose path forward (3b or 3c)
Timeline: 2-4 weeks to paper-ready results"

echo.
echo Pushing to GitHub...
git push origin main

echo.
echo ========================================
echo PHASE 3a PREPARATION PUSHED!
echo ========================================
echo.
echo View at: https://github.com/SavvyOverthinking/mixture-of-weirdos
echo.
echo NEXT STEP: Run diagnostics
echo   cd TinyRecursiveModels
echo   .\run_phase3a_diagnostics.bat
echo.

pause
