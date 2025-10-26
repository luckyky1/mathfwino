# 4. FWI 反演逻辑 (fwi_inversion.py)
# 包含梯度计算和模型更新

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

def calculate_gradient(forward_snapshots, adjoint_snapshots):
    """
    计算 FWI 梯度 (互相关)
    这是反演的核心步骤。
    forward_snapshots: (n_snaps, nz, nx, n_supershots)
    adjoint_snapshots: (n_snaps, nz, nx, n_supershots)
    
    梯度公式: grad = - (2/v^3) * sum(u_tt * v)
    这里我们使用 u_tt (波场二阶时间导)
    
    简化：很多实现使用 grad = sum(u * v_tt) 或 sum(u_tt * v)
    最简单的互相关是: grad = sum(u * v)
    
    论文中 (Eq. 9) 使用波场的时间二阶导数。
    这里为了简化，我们使用 u_tt 和 v 的互相关。
    u_tt ≈ (u(t+dt) - 2u(t) + u(t-dt)) / dt^2
    
    由于我们只保存了快照，精确计算 u_tt 很困难。
    我们将使用一个近似：对快照进行时间上的二阶差分。
    
    或者，更简单（但不完全准确）的成像条件：
    grad = sum_t ( u(t) * v(t) )
    这对应于 "slowness" (慢度) 参数化的梯度。
    
    为了转换为 "velocity" (速度) 参数化：
    grad_v = - (2 / v^3) * grad_slowness
    
    这里我们先计算 grad_slowness
    """
    n_snaps, nz, nx, n_supershots = forward_snapshots.shape
    
    # 梯度 (慢度)
    grad_s = xp.zeros((nz, nx), dtype=xp.float32)
    
    if n_snaps < 3:
        print("错误: 快照数量太少，无法计算时间导数。")
        return grad_s

    # 遍历超级震源 (在 GPU 上并行)
    # (nz, nx, n_supershots)
    grad_s_per_shot = xp.zeros((nz, nx, n_supershots), dtype=xp.float32)
    
    # u_tt (波场二阶时间导数) 的近似
    # (n_snaps-2, nz, nx, n_supershots)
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
    
    return grad_s

def apply_gradient(v_current_xp, grad_s_xp, learning_rate):
    """
    应用梯度更新速度模型
    v_current_xp: 当前速度 (GPU array)
    grad_s_xp: 慢度梯度 (GPU array)
    """
    
    # 1. 转换梯度：从 慢度 (s) 到 速度 (v)
    # grad_v = grad_s * (-2 / v^3)
    grad_v = grad_s_xp * (-2.0 / (v_current_xp**3))
    
    # 2. 梯度预处理 (可选，但重要)
    # 例如：深度缩放、平滑
    # 这里我们只做一个简单的裁剪，防止梯度爆炸
    grad_norm = xp.linalg.norm(grad_v)
    if grad_norm > 1e10: # 裁剪阈值 (需要调参)
        grad_v = grad_v / grad_norm * 1e10
        
    # 3. 更新模型 (梯度下降)
    # v_new = v_old - lr * grad_v
    v_new = v_current_xp - learning_rate * grad_v
    
    # 4. 约束 (例如，最小/最大速度)
    v_new = xp.clip(v_new, 1500.0, 5500.0) # 假设Marmousi的速度范围
    
    return v_new

def create_sketching_matrix(n_sources, n_supershots):
    """
    创建随机草图矩阵 S
    论文中 (Eq. 3) 提到了多种方式:
    1. 随机 +1/-1 (Rademacher)
    2. 高斯分布
    3. 子采样 (Subsampling)
    
    这里我们使用最简单的 Rademacher (+1/-1)
    """
    # (n_sources, n_supershots)
    S = xp.random.choice(xp.array([-1.0, 1.0], dtype=xp.float32), 
                        size=(n_sources, n_supershots))
    return S
