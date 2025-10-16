@echo off
REM Train Assumption Challenger - Questions conclusions
echo Training Assumption Challenger (questions initial conclusions)...
set WANDB_MODE=disabled
set TORCH_COMPILE_DISABLE=1
python pretrain.py arch=trm_challenger +run_name=assumption_challenger data_paths=[data/logic-puzzles] epochs=500 eval_interval=100
