@echo off
REM Train Fast TRM variant - Clean run
set WANDB_MODE=disabled
set DISABLE_COMPILE=1
python pretrain.py ^
  --config-name cfg_logic_puzzles ^
  arch=trm_fast ^
  seed=789 ^
  +run_name=trm_fast_v2
