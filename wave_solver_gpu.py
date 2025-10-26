# 3. 波动方程求解器 (wave_solver_gpu.py)
# 使用 CuPy (GPU) 或 NumPy (CPU) 进行 FDTD 模拟

import config as cfg
import numpy as np
from config import xp # 动态导入 cupy 或 numpy

class AcousticSolver:
    def __init__(self, v_model, source_wavelet, source_locs, receiver_locs):
        """
        初始化求解器
        v_model: 速度模型 (numpy array)
        """
        self.nz, self.nx = cfg.NZ, cfg.NX
        self.nt, self.dt = cfg.NT, cfg.DT
        self.dz, self.dx = cfg.DZ, cfg.DX

        # 将模型和几何信息传输到 GPU (如果启用)
        self.v = xp.asarray(v_model, dtype=xp.float32)
        self.v_sq = self.v**2
        self.source_wavelet = xp.asarray(source_wavelet, dtype=xp.float32)
        self.source_locs = xp.asarray(source_locs, dtype=xp.int32)
        self.receiver_locs = xp.asarray(receiver_locs, dtype=xp.int32)
        
        self.n_sources = source_locs.shape[0]
        self.n_receivers = receiver_locs.shape[0]

        # 有限差分系数 (二阶时间, 四阶空间)
        self.c0 = -2.5
        self.c1 = 4/3.
        self.c2 = -1/12.
        
        self.dt_sq = self.dt**2
        self.dx_sq_inv = 1.0 / self.dx**2
        self.dz_sq_inv = 1.0 / self.dz**2
        
        # PML 边界 (简单的阻尼边界)
        self.pml_width = cfg.N_PML
        self.damp = self._create_damping_boundary()

    def _create_damping_boundary(self):
        """创建简单的阻尼吸收边界"""
        damp = xp.ones((self.nz, self.nx), dtype=xp.float32)
        p = self.pml_width
        if p == 0:
            return damp

        # 阻尼系数
        damp_val = xp.linspace(0, 1, p)**2 * 0.1 # 阻尼强度
        damp_val = 1.0 / (1.0 + damp_val)

        # z-方向
        for i in range(p):
            damp[i, :] *= damp_val[p-1-i]
            damp[self.nz-1-i, :] *= damp_val[p-1-i]
        # x-方向
        for j in range(p):
            damp[:, j] *= damp_val[p-1-j]
            damp[:, self.nx-1-j] *= damp_val[p-1-j]
            
        return damp

    def _fd_step(self, p_prev, p_curr, lap):
        """
        执行一步FDTD时间步进 (四阶空间)
        """
        # 计算拉普拉斯算子 (空间四阶)
        xp.copyto(lap, self.c0 * p_curr)
        
        # z-direction
        lap[1:-1, :] += self.c1 * (p_curr[2:, :] + p_curr[:-2, :]) * self.dz_sq_inv
        lap[2:-2, :] += self.c2 * (p_curr[4:, :] + p_curr[:-4, :]) * self.dz_sq_inv
        
        # x-direction
        lap[:, 1:-1] += self.c1 * (p_curr[:, 2:] + p_curr[:, :-2]) * self.dx_sq_inv
        lap[:, 2:-2] += self.c2 * (p_curr[:, 4:] + p_curr[:, :-4]) * self.dx_sq_inv
        
        # 时间二阶
        p_next = 2.0 * p_curr - p_prev + self.v_sq * self.dt_sq * lap
        
        # 应用阻尼边界
        p_next *= self.damp
        
        return p_next

    def forward_modeling(self, sources_sketched=None, save_wavefield=False):
        """
        正向模拟
        sources_sketched: (nt, n_supershots) 的草图震源 (GPU array)
                          如果为 None, 则使用常规的单震源
        save_wavefield: 是否保存整个时间历史的波场 (用于反演)
        """
        
        # 确定是在做常规模拟还是草图模拟
        if sources_sketched is not None:
            n_shots = sources_sketched.shape[1]
            is_sketched = True
        else:
            n_shots = self.n_sources
            is_sketched = False

        # 初始化波场
        p_prev = xp.zeros((self.nz, self.nx, n_shots), dtype=xp.float32)
        p_curr = xp.zeros((self.nz, self.nx, n_shots), dtype=xp.float32)
        lap = xp.zeros((self.nz, self.nx, n_shots), dtype=xp.float32)
        
        # 检波器数据
        receiver_data = xp.zeros((self.nt, self.n_receivers, n_shots), dtype=xp.float32)
        
        # 波场快照 (用于反演)
        wavefield_snapshots = None
        if save_wavefield:
            # (nt, nz, nx, n_shots) - 内存占用巨大!
            # 论文中会使用 checkpointing，这里简化为保存快照
            n_snaps = self.nt // cfg.NT_SNAPSHOT
            wavefield_snapshots = xp.zeros((n_snaps, self.nz, self.nx, n_shots), dtype=xp.float32)
            snap_idx = 0

        # 时间循环
        for it in range(self.nt):
            
            p_next = self._fd_step(p_prev, p_curr, lap)

            # 注入震源
            if is_sketched:
                # 注入 "超级震源" (草图震源)
                # sources_sketched[it, :] 是 (n_supershots,) 向量
                # 我们需要将其广播到所有震源位置
                # 假设所有震源共享相同的草图权重 (论文中的做法)
                p_next[self.source_locs[:, 0], self.source_locs[:, 1], :] += \
                    self.v_sq[self.source_locs[:, 0], self.source_locs[:, 1], xp.newaxis] * \
                    self.dt_sq * sources_sketched[it, :]
            else:
                # 常规单震源模拟 (n_shots == n_sources)
                # p_next[z, x, ishot]
                p_next[self.source_locs[:, 0], self.source_locs[:, 1], xp.arange(n_shots)] += \
                    self.v_sq[self.source_locs[:, 0], self.source_locs[:, 1]] * \
                    self.dt_sq * self.source_wavelet[it]

            # 记录检波器数据
            receiver_data[it, :, :] = p_curr[self.receiver_locs[:, 0], self.receiver_locs[:, 1], :]
            
            # 保存波场快照
            if save_wavefield and (it % cfg.NT_SNAPSHOT == 0) and (snap_idx < n_snaps):
                wavefield_snapshots[snap_idx, ...] = p_curr
                snap_idx += 1

            # 更新波场
            p_prev, p_curr = p_curr, p_next

        if save_wavefield:
            return receiver_data, wavefield_snapshots
        
        return receiver_data, None

    def adjoint_modeling(self, residuals_sketched):
        """
        伴随模拟 (时间反向)
        residuals_sketched: (nt, n_receivers, n_supershots) 的草图残差 (GPU array)
        """
        n_shots = residuals_sketched.shape[2] # n_supershots

        # 初始化波场
        q_prev = xp.zeros((self.nz, self.nx, n_shots), dtype=xp.float32)
        q_curr = xp.zeros((self.nz, self.nx, n_shots), dtype=xp.float32)
        lap = xp.zeros((self.nz, self.nx, n_shots), dtype=xp.float32)
        
        # 伴随波场 (用于计算梯度)
        # (nt, nz, nx, n_shots) - 内存占用巨大!
        # 同样，这里简化为保存快照
        n_snaps = self.nt // cfg.NT_SNAPSHOT
        adjoint_wavefield = xp.zeros((n_snaps, self.nz, self.nx, n_shots), dtype=xp.float32)
        snap_idx = n_snaps - 1 # 从最后一个快照开始

        # 时间反向循环
        for it in range(self.nt - 1, -1, -1):
            
            # FDTD 步进 (注意: 伴随方程与正向方程相同)
            q_next = self._fd_step(q_prev, q_curr, lap)

            # 注入伴随源 (残差)
            # q_next[z, x, ishot]
            q_next[self.receiver_locs[:, 0], self.receiver_locs[:, 1], :] += \
                self.v_sq[self.receiver_locs[:, 0], self.receiver_locs[:, 1], xp.newaxis] * \
                self.dt_sq * residuals_sketched[it, :, :]
            
            # 保存伴随波场快照
            if (it % cfg.NT_SNAPSHOT == 0) and (snap_idx >= 0):
                adjoint_wavefield[snap_idx, ...] = q_curr
                snap_idx -= 1

            # 更新波场
            q_prev, q_curr = q_curr, q_next
            
        return adjoint_wavefield
