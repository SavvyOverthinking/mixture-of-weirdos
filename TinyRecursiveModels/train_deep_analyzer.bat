@echo off
REM Train Deep Analyzer - Follows chains deeply (5 Whys)
echo Training Deep Analyzer (deep recursive analysis)...
set WANDB_MODE=disabled
set TORCH_COMPILE_DISABLE=1
python pretrain.py arch=trm_deep_analyzer +run_name=deep_analyzer data_paths=[data/logic-puzzles] epochs=500 eval_interval=100
