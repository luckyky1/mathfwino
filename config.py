# 1. 配置文件 (config.py)
# 这个文件包含了所有的模拟和反演参数

import numpy as np

# ---------------------------------
# GPU/CPU 设置
# ---------------------------------
# 尝试导入 cupy，如果失败则回退到 numpy
# cupy 用于 GPU 加速，numpy 用于 CPU
try:
    import cupy as xp
    GPU_ENABLED = True
    print("CuPy 导入成功，将使用 GPU 加速。")
except ImportError:
    import numpy as xp
    GPU_ENABLED = False
    print("CuPy 导入失败，将使用 CPU (NumPy)。")

# ---------------------------------
# Marmousi 模型和网格参数
# ---------------------------------
MODEL_PATH = 'marmousi_model.npy' # 你需要提供的Marmousi速度模型路径 (m/s)
SMOOTH_MODEL_PATH = 'initial_model.npy' # 平滑初始模型的保存路径

NZ = 250      # 网格点数 (z方向)
NX = 400      # 网格点数 (x方向)
DZ = 10.0     # 网格间距 (m)
DX = 10.0     # 网格间距 (m)

# ---------------------------------
# 时间步进参数
# ---------------------------------
NT = 2000     # 总时间步数
DT = 0.001    # 时间步长 (s)
NT_SNAPSHOT = 50 # 波场快照的保存间隔

# ---------------------------------
# 震源和检波器参数
# ---------------------------------
F0 = 10.0         # 震源主频 (Hz)
N_SOURCES = 40    # 震源总数
SOURCE_DEPTH_Z = 2   # 震源的z网格索引
SOURCE_INTERVAL_X = 10 # 震源的x网格间距
SOURCE_START_X = 5     # 第一个震源的x网格索引

N_RECEIVERS = 400   # 检波器数量 (全孔径)
RECEIVER_DEPTH_Z = 4 # 检波器的z网格索引
RECEIVER_START_X = 0   # 第一个检波器的x网格索引

# ---------------------------------
# FWI 反演参数
# ---------------------------------
N_ITERATIONS = 10   # FWI 迭代次数
LEARNING_RATE = 1e8 # 梯度下降学习率 (需要仔细调参)
N_SUPERSHOTS = 8    # 随机草图的 "超级震源" 数量 (!! 必须小于 N_SOURCES)

# ---------------------------------
# 波动方程边界
# ---------------------------------
N_PML = 20  # 吸收边界 (PML) 的层数
