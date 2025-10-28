# 增加了多尺度、正则化和 Adam 优化器参数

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
# 网格和模型参数（适配 Marmousi2 合成条件）
# ---------------------------------
MODEL_PATH = 'Marm2D-TrueVp.sgy'            # 真实速度模型路径 (m/s)
SMOOTH_MODEL_PATH = 'Marm2D-StartVp.sgy'     # 平滑初始模型路径
SYNTHETIC_DATA_PATH = "/path/to/Marm2D-Synthetic.sgy"
RUNFILE_KEY_PATH = "/path/to/Marm2D-Runfile.key"   # 若有就填，没有可不写

NZ = 875        # z 方向网格点数（≈ 3.5 km / 4 m）
NX = 4250       # x 方向网格点数（≈ 17 km / 4 m）
DZ = 4.0        # 垂直步长 (m)
DX = 4.0        # 水平步长 (m)

# ---------------------------------
# 时间步进参数
# ---------------------------------
NT = 2000          # 总时间步数
DT = 0.001         # 时间步长 (s)
NT_SNAPSHOT = 50   # 波场快照的保存间隔

# ---------------------------------
# 震源和检波器参数
# ---------------------------------
F0_OBS = 10.0        # 生成观测数据的中心频率 (Hz)
F0_INV = 8.0         # 用于反演的平滑子波中心频率 (Hz)

N_SOURCES = 60       # 震源总数
SOURCE_DEPTH_Z = 10   # 震源深度 (z 索引)
SOURCE_INTERVAL_X = 70 # 震源 x 方向间距（网格索引）
SOURCE_START_X = 5     # 第一个震源 x 索引

N_RECEIVERS = 600     # 检波器总数
RECEIVER_DEPTH_Z = 10 # 检波器深度 (z 索引)
RECEIVER_START_X = 0  # 第一个检波器 x 索引

# ---------------------------------
# FWI 反演参数
# ---------------------------------
FREQ_BANDS = [
    (2.0, 5.0),
    (4.0, 8.0),
    (7.0, 12.0),
    (10.0, 15.0)
]
N_ITER_PER_BAND = 15  # 每个频段迭代次数

OBS_NOISE_LEVEL = 0.05   # 观测数据噪声水平（相对最大振幅）

N_SUPERSHOTS = 8         # 超源数（源压缩 Sketching）

ADAM_LR = 1.0e2          # Adam 学习率
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999

REG_WEIGHT_TV = 1e-4     # TV 正则化权重

# ---------------------------------
# 波动方程边界
# ---------------------------------
N_PML = 20   # PML 吸收边界层数