@echo off
REM Quick test run to verify setup (no W&B, no torch compile)
echo Testing TRM setup with logic puzzles...
set WANDB_MODE=disabled
set DISABLE_COMPILE=1
python pretrain.py ^
  --config-name cfg_logic_puzzles ^
  arch=trm_conservative ^
  epochs=10 ^
  eval_interval=5 ^
  seed=42 ^
  +run_name=logic_test
