@echo off
REM Train Conservative TRM variant - Clean run
set WANDB_MODE=disabled
set DISABLE_COMPILE=1
python pretrain.py ^
  --config-name cfg_logic_puzzles ^
  arch=trm_conservative ^
  seed=42 ^
  +run_name=trm_conservative_v2
