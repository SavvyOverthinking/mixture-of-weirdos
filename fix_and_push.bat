@echo off
echo Fixing git repository...

REM Reset the bad commit
git reset HEAD~1

REM Update .gitignore
echo Scripts/ >> .gitignore
echo Lib/ >> .gitignore
echo pyvenv.cfg >> .gitignore
echo share/ >> .gitignore

REM Remove unwanted files from git
git rm -r --cached Scripts
git rm -r --cached share
git rm -r --cached Lib
git rm --cached pyvenv.cfg
git rm -r --cached TinyRecursiveModels

REM Re-add TinyRecursiveModels properly (without its .git)
git add TinyRecursiveModels/

REM Add everything else
git add .

REM Show what will be committed
echo.
echo ======================================
echo Files to be committed:
git status

echo.
echo ======================================
echo Ready to commit? Press Ctrl+C to cancel, or
pause

REM Commit
git commit -m "Experiment 1: Architectural diversity control - null result"

echo.
echo ======================================
echo Commit successful! Now you need to:
echo 1. Create repo on GitHub: https://github.com/new
echo 2. Run these commands:
echo.
echo    git remote add origin https://github.com/YOUR_USERNAME/mixture-of-weirdos.git
echo    git branch -M main
echo    git push -u origin main
echo.
pause
