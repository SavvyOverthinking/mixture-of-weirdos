@echo off
REM Train Wide TRM variant - Clean run
set WANDB_MODE=disabled
set DISABLE_COMPILE=1
python pretrain.py ^
  --config-name cfg_logic_puzzles ^
  arch=trm_wide ^
  seed=999 ^
  +run_name=trm_wide_v2
