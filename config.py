# config.py

import numpy as np

# ---------------------------------
# GPU/CPU 设置
# ---------------------------------
try:
    import cupy as xp
    GPU_ENABLED = True
    print("CuPy 导入成功，将使用 GPU 加速。")
except ImportError:
    import numpy as xp
    GPU_ENABLED = False
    print("CuPy 导入失败，将使用 CPU (NumPy)。")

# ---------------------------------
# 路径参数
# ---------------------------------
MODEL_PATH           = 'Marm2D-TrueVp.sgy'        # 真实速度模型路径
SMOOTH_MODEL_PATH    = 'Marm2D-StartVp.sgy'       # 初始模型路径
SYNTHETIC_DATA_PATH  = 'Marm2D-Synthetic.sgy'    # 合成地震记录路径
RUNFILE_KEY_PATH     = 'Marm2D-Runfile.key'      # 几何/参数控制文件路径

# ---------------------------------
# 网格与模型参数（基于 Marm2D 数据集）
# ---------------------------------
NX  = 384       # 水平采样点数
NY  = 1         # 第二方向采样点数（2D 模型）
NZ  = 136       # 垂直采样点数
DX  = 24.0      # 水平步长 (m)
DZ  = 24.0      # 垂直步长 (m)

# ---------------------------------
# 时间步进参数
# ---------------------------------
NT           = 2000         # 时间步数（你可调整）
DT           = 0.001        # 时间步长 (s)（你可调整）
NT_SNAPSHOT  = 50           # 波场快照保存间隔

# ---------------------------------
# 震源和检波器参数（基于 Runfile.key）
# ---------------------------------
N_SOURCES        = 15        # 炮数
N_RECEIVERS      = 371       # 每炮接收器数
SOURCE_DEPTH_Z   = 10        # 震源深度 (z 索引)
SOURCE_INTERVAL_X= 70        # 水平间距 (网格索引)（可调）
SOURCE_START_X   = 5         # 第一个震源 x 索引
RECEIVER_DEPTH_Z = 10        # 检波器深度 (z 索引)
RECEIVER_START_X = 0         # 第一个检波器 x 索引

# ---------------------------------
# 子波与反演控制参数
# ---------------------------------
F0_OBS         = 10.0   # 生成观测子波中心频率 (Hz)
F0_INV         = 8.0    # 反演使用子波中心频率 (Hz)

FREQ_BANDS     = [
    (3.0, 3.9),
    (4.5, 5.2),
    (6.0, 6.0)
]                       # 基于 Runfile.key 频率段（可扩展）

N_ITER_PER_BAND= 20      # 每个频段迭代次数

OBS_NOISE_LEVEL = 0.05   # 观测数据噪声水平（比例）

N_SUPERSHOTS    = 8      # 超源数（源压缩）

ADAM_LR         = 1.0e2  # Adam 学习率
ADAM_BETA1      = 0.9
ADAM_BETA2      = 0.999

REG_WEIGHT_TV   = 1e-4   # TV 正则化权重

# ---------------------------------
# 边界及吸收层参数
# ---------------------------------
N_PML = 20                # 吸收边界层数