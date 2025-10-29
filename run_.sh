#!/bin/bash
# run_fwi.sh — 一键运行 FWI 流程脚本

# 设置环境
ENV_NAME="fwi_env"
echo "激活 conda 环境：$ENV_NAME"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate $ENV_NAME

# 切换到项目目录
PROJECT_DIR="$(dirname "$0")"
cd "$PROJECT_DIR"

# 打印时间
echo "开始时间：$(date)"

# 运行主脚本
python main.py 2>&1 | tee fwi_run_$(date +"%Y%m%d_%H%M%S").log

# 退出环境
echo "结束时间：$(date)"
conda deactivate