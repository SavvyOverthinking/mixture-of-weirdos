@echo off
REM Train Exploratory TRM variant - Clean run
set WANDB_MODE=disabled
set DISABLE_COMPILE=1
python pretrain.py ^
  --config-name cfg_logic_puzzles ^
  arch=trm_exploratory ^
  seed=456 ^
  +run_name=trm_exploratory_v2
