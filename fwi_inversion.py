# (新) 增加了 TV 正则化梯度和 Adam 优化器

import config as cfg
import numpy as np
from config import xp # 动态导入 cupy 或 numpy

def calculate_objective(residuals_sketched):
    """
    计算草图空间中的目标函数 (L2 范数)
    residuals_sketched: (nt, n_receivers, n_supershots)
    """
    # 0.5 * ||d_pred - d_obs||^2
    obj = 0.5 * xp.linalg.norm(residuals_sketched)**2
    return obj

def _compute_tv_gradient(v_model, epsilon=1e-8):
    """
    (新) 计算 TV (Total Variation) 梯度的各项异性版本 (清单 4)
    g_tv = div( grad(v) / |grad(v)| )
    """
    nz, nx = v_model.shape
    grad_tv = xp.zeros_like(v_model)
    
    # 边界填充 (使用 'edge' 模式，即复制边缘)
    v_padded = xp.pad(v_model, 1, 'edge')
    
    # z-方向差分 (前向差分)
    diff_z = v_padded[1:-1, 1:-1] - v_padded[:-2, 1:-1] # (v_i - v_i-1)
    norm_z = diff_z / (xp.sqrt(diff_z**2 + epsilon) * cfg.DZ)
    
    # x-方向差分 (前向差分)
    diff_x = v_padded[1:-1, 1:-1] - v_padded[1:-1, :-2] # (v_j - v_j-1)
    norm_x = diff_x / (xp.sqrt(diff_x**2 + epsilon) * cfg.DX)

    # 计算散度 (Divergence) - (后向差分)
    # 填充归一化梯度
    norm_z_padded = xp.pad(norm_z, ((1, 0), (0, 0)), 'constant') # 在 z-顶部 补0
    norm_x_padded = xp.pad(norm_x, ((0, 0), (1, 0)), 'constant') # 在 x-左侧 补0

    # 散度
    div_z = (norm_z_padded[1:, :] - norm_z_padded[:-1, :]) / cfg.DZ
    div_x = (norm_x_padded[:, 1:] - norm_x_padded[:, :-1]) / cfg.DX
    
    # TV 梯度是负散度
    grad_tv = -(div_z + div_x)
    
    return grad_tv


def calculate_gradient(forward_snapshots, adjoint_snapshots, v_model, reg_weight_tv):
    """
    (新) 计算 FWI 梯度 (互相关) + TV 正则化项
    v_model: 当前速度模型 (用于计算 TV 梯度)
    reg_weight_tv: TV 正则化权重
    """
    n_snaps, nz, nx, n_supershots = forward_snapshots.shape
    
    # --- 1. 计算 L2 数据项梯度 (慢度) ---
    grad_s = xp.zeros((nz, nx), dtype=xp.float32)
    
    if n_snaps < 3:
        print("错误: 快照数量太少，无法计算时间导数。")
        return grad_s

    # 互相关成像条件
    grad_s_per_shot = xp.zeros((nz, nx, n_supershots), dtype=xp.float32)
    
    # u_tt (波场二阶时间导数) 的近似
    dt_snap = cfg.DT * cfg.NT_SNAPSHOT
    dt_snap_sq_inv = 1.0 / (dt_snap**2)
    
    u_tt = (forward_snapshots[2:, ...] - 
            2 * forward_snapshots[1:-1, ...] + 
            forward_snapshots[:-2, ...]) * dt_snap_sq_inv
            
    # v (伴随波场)
    v = adjoint_snapshots[1:-1, ...] # 匹配 u_tt 的时间
    
    # 互相关: sum_t (u_tt * v)
    # 在时间维度 (axis=0) 上求和
    grad_s_per_shot = xp.sum(u_tt * v, axis=0)

    # 累加所有超级震源的梯度
    grad_s = xp.sum(grad_s_per_shot, axis=2)
    
    # --- 2. (新) 梯度转换和正则化 ---
    
    # 2a. 转换 L2 梯度：从 慢度 (s) 到 速度 (v) (清单 2)
    # grad_v = grad_s * (-2 / v^3)
    grad_v_l2 = grad_s * (-2.0 / (v_model**3))
    
    # 2b. 计算 TV 正则化梯度 (清单 3, 4)
    grad_v_tv = _compute_tv_gradient(v_model)
    
    # 2c. 组合梯度
    # 总梯度 = 数据梯度 + 正则化梯度
    total_grad_v = grad_v_l2 + reg_weight_tv * grad_v_tv
    
    return total_grad_v

def adam_step(grad_v, v_model, optim_state, learning_rate, beta1, beta2, epsilon=1e-8):
    """
    (新) 执行一步 Adam 优化 (清单 4)
    grad_v: 组合后的总梯度
    v_model: 当前速度模型
    optim_state: 包含 {t, m, v} 的字典 (Adam 状态)
    """
    
    optim_state['t'] += 1
    t = optim_state['t']
    
    m = optim_state['m']
    v = optim_state['v']
    
    # 更新一阶和二阶矩估计
    m = beta1 * m + (1.0 - beta1) * grad_v
    v = beta2 * v + (1.0 - beta2) * (grad_v**2)
    
    # 偏差修正
    m_hat = m / (1.0 - beta1**t)
    v_hat = v / (1.0 - beta2**t)
    
    # 更新模型
    v_new = v_model - learning_rate * m_hat / (xp.sqrt(v_hat) + epsilon)
    
    # (新) 物理约束 (清单 4)
    v_new = xp.clip(v_new, 1500.0, 5500.0) # 速度上下限
    
    optim_state['m'] = m
    optim_state['v'] = v
    
    return v_new, optim_state


def create_sketching_matrix(n_sources, n_supershots):
    """
    创建随机草图矩阵 S (清单 3)
    使用 Rademacher (+1/-1)
    """
    S = xp.random.choice(xp.array([-1.0, 1.0], dtype=xp.float32), 
                        size=(n_sources, n_supershots))
    
    # (注: 如清单3所述，可在此处添加 L2 规范化，
    # 但 Rademacher 矩阵通常 E[SS^T] 约等于 I，故此处简化)
    # S_norm = xp.linalg.norm(S, axis=0, keepdims=True)
    # S = S / (S_norm + 1e-8)
    
    return S