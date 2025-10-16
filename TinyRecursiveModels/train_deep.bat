@echo off
REM Train Deep TRM variant - Clean run
set WANDB_MODE=disabled
set DISABLE_COMPILE=1
python pretrain.py ^
  --config-name cfg_logic_puzzles ^
  arch=trm_deep ^
  seed=123 ^
  +run_name=trm_deep_v2
