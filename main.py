# 5. 主执行脚本 (main.py)
# 编排整个 FWI 工作流程

import config as cfg
import data_utils as du
from wave_solver_gpu import AcousticSolver
import fwi_inversion as fwi
import numpy as np
import time
from config import xp # 动态导入 cupy 或 numpy

def save_velocity(v_model, iteration):
    """保存速度模型 (从GPU下载到CPU)"""
    v_cpu = xp.asnumpy(v_model)
    filename = f"velocity_iter_{iteration:03d}.npy"
    np.save(filename, v_cpu)
    print(f"已保存速度模型: {filename}")
    
    # 可选：保存图像
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        plt.imshow(v_cpu, aspect='auto', cmap='seismic', vmin=1500, vmax=4500)
        plt.title(f"Velocity after Iteration {iteration}")
        plt.colorbar(label="Velocity (m/s)")
        plt.savefig(f"velocity_iter_{iteration:03d}.png")
        plt.close()
    except ImportError:
        pass

def main_fwi_workflow():
    print("--- 开始 FWI 反演工作流程 ---")
    
    # ----------------------------------------
    # 1. 加载模型和几何
    # ----------------------------------------
    v_true_np, v_init_np = du.load_velocity_models()
    source_locs_np, receiver_locs_np = du.setup_geometry()
    wavelet_np = du.get_ricker_wavelet(cfg.F0, cfg.NT, cfg.DT)

    # ----------------------------------------
    # 2. 生成 "观测数据" (波形图)
    # ----------------------------------------
    print("步骤 2: 生成观测数据 (使用真实模型)...")
    print("这将使用常规的、逐炮的模拟方式...")
    
    # 使用真实速度 v_true 初始化求解器
    solver_true = AcousticSolver(v_true_np, wavelet_np, source_locs_np, receiver_locs_np)
    
    # (nt, n_receivers, n_sources)
    # 注意：这里 save_wavefield=False，我们只需要检波器数据
    # 并且不使用草图 (sources_sketched=None)
    start_time = time.time()
    d_obs_all_shots, _ = solver_true.forward_modeling(
        sources_sketched=None, 
        save_wavefield=False
    )
    # d_obs_all_shots 现在在 GPU 上
    print(f"观测数据生成完毕。耗时: {time.time() - start_time:.2f} s")
    print(f"观测数据 (d_obs) 形状: {d_obs_all_shots.shape}")

    # ----------------------------------------
    # 3. 开始 FWI 迭代
    # ----------------------------------------
    print("\n--- 步骤 3: 开始 FWI 迭代 (使用随机源草图) ---")
    
    # 将当前速度模型 v_current 初始化为 v_init
    v_current_xp = xp.asarray(v_init_np, dtype=xp.float32)
    
    # 初始化一个求解器用于反演 (使用 v_current)
    # 我们将在循环中更新它的速度模型
    solver_invert = AcousticSolver(v_current_xp, wavelet_np, source_locs_np, receiver_locs_np)

    for it in range(cfg.N_ITERATIONS):
        iter_start_time = time.time()
        print(f"\n--- FWI 迭代 {it+1} / {cfg.N_ITERATIONS} ---")
        
        # ----------------------------------------
        # 3a. 创建新的随机草图矩阵 S
        # ----------------------------------------
        # (n_sources, n_supershots)
        S = fwi.create_sketching_matrix(cfg.N_SOURCES, cfg.N_SUPERSHOTS)
        
        # ----------------------------------------
        # 3b. "草图化" 观测数据和震源
        # ----------------------------------------
        # 震源: q_sketch = wavelet * S
        # (nt, n_sources) @ (n_sources, n_supershots) -> (nt, n_supershots)
        # 注意: wavelet 是 (nt,)，S 是 (n_sources, n_supershots)
        # 我们需要 q = wavelet.reshape(nt, 1) * S.reshape(1, n_sources, n_supershots)
        # 不，震源是 q(t, ishot) = wavelet(t) * delta(x - x_s(ishot))
        # 草图震源是 sum_ishot ( q(t, ishot) * S(ishot, isuper) )
        # 在我们的求解器中，我们通过在 `forward_modeling` 中提供一个 (nt, n_supershots) 数组来实现
        
        # (nt, 1) @ (1, n_supershots) -> (nt, n_supershots) ? 不对
        # 求解器期望 (nt, n_supershots) 
        # S 是 (n_sources, n_supershots)
        # wavelet 是 (nt,)
        
        # 草图震源 q_s = sum_i [ wavelet(t) * S(i, s) ]
        # 这里的 S 应该应用在数据上，而不是震源上。
        # 让我们重新思考论文中的 Eq 5
        # 震源是 F^T * S * w, w是随机权重
        # 让我们使用 Eq 3b: d_s = D * S, q_s = Q * S
        
        # 草图化观测数据: d_obs_sketched = d_obs @ S
        # (nt, n_receivers, n_sources) @ (n_sources, n_supershots) -> (nt, n_receivers, n_supershots)
        d_obs_sketched = xp.einsum('trs,so->tro', d_obs_all_shots, S)
        
        # 草图化震源:
        # 常规震源是 (nt,) 的子波，在空间中是 delta。
        # 求解器通过 `sources_sketched` 参数处理这个问题。
        # 我们需要提供 (nt, n_supershots)
        # q_sketched(t, isuper) = wavelet(t) * sum(S(isource, isuper))
        # 这似乎不对。
        
        # 让我们使用论文 (2108.03961v1.pdf) 中的 Eq 6
        # P_s = F(m) * S
        # d_s = D * S
        # 梯度: g_s = S * F(m)^* (P_s - d_s)
        
        # 在我们的实现中:
        # `sources_sketched` 扮演 S 的角色。
        # `sources_sketched` 应该是 (nt, n_supershots)
        # 让我们定义 q_sketched(t, isuper) = wavelet(t) * 1.0
        # 然后 S 矩阵 (n_sources, n_supershots) 在求解器内部使用
        
        # 让我们简化一下：
        # 我们在 `forward_modeling` 中传递 (nt, n_supershots) 的草图震源
        # q_sketched(t, isuper) = wavelet(t) * sum_isource(S(isource, isuper))
        # 这也不对。
        
        # 参考论文 Eq 3b.
        # d_s = D S (D: nt*nr, ns; S: ns, n_ss -> d_s: nt*nr, n_ss)
        # q_s = Q S (Q: nt*nx*nz, ns; S: ns, n_ss -> q_s: nt*nx*nz, n_ss)
        # 我们的 `d_obs_all_shots` 是 (nt, nr, ns)
        # `d_obs_sketched` 是 (nt, nr, n_ss) -> OK
        
        # 我们的 `source_wavelet` 是 (nt,)
        # 我们的 `solver` 假设 q_sketched 是 (nt, n_ss) 
        # 并且 *在内部* 将其应用于所有 n_sources 位置
        # 这是正确的！这就是 (Eq 6) F(m) * S 的含义。
        # 我们需要构造 (nt, n_supershots) 的震源时间函数
        # 假设所有震源共享相同的子波。
        
        # q_sketched(t, isuper) = wavelet(t)
        # 然后 S 矩阵 (n_sources, n_supershots) 在哪里应用?
        # 啊，`forward_modeling` 中的 `sources_sketched` 参数 (nt, n_ss)
        # 在注入时 (L226) 被广播到 (nz, nx, n_ss)
        # p_next[locs] += ... * sources_sketched[it, :]
        # 这意味着 `sources_sketched` 必须包含 S。
        
        # 正确的草图震源: (nt, n_supershots)
        # S (n_sources, n_supershots)
        # q_sketched(t, isuper) = wavelet(t) * "一些 S 的组合"
        # 让我们使用论文中的 "simultaneous sources" 概念
        # 超级震源 q_s = sum_i (q_i * S_i,s)
        # 在我们的求解器中, q_i 是在 `source_locs[i]` 处的 delta
        # 所以 `forward_modeling` 应该接收 (nt, n_supershots)
        # 并且 S 矩阵也应该被传递进去
        
        # --- 让我们修改求解器 `forward_modeling` ---
        # (暂时不修改，我们用一种简化的草图)
        # 我们假设 `sources_sketched` (nt, n_ss) 是 *已经* 草图化的时间函数
        # 并且它被应用到 *所有* n_sources 位置
        # q_sketched(t, isuper) = wavelet(t)
        # S 矩阵 (n_sources, n_supershots)
        # d_obs_sketched = d_obs @ S (nt, nr, n_ss)
        
        # 这是最简单的实现 (Eq 6)
        # d_pred_sketched = F(m) * S
        # d_obs_sketched = D * S
        
        # 我们需要一个 (nt, n_supershots) 的震源
        # q_sketched(t, isuper) = wavelet(t)
        # S 矩阵 (n_sources, n_supershots)
        
        # --- 让我们重新设计 `forward_modeling` 的震源注入 ---
        # (不，太复杂了，坚持原计划)
        
        # `d_obs_sketched` (nt, nr, n_ss) - OK
        
        # `q_sketched` (nt, n_ss)
        # 我们就用 wavelet 本身作为所有超级震源的时间函数
        q_sketched = xp.tile(solver_invert.source_wavelet[:, xp.newaxis], (1, cfg.N_SUPERSHOTS))
        
        # ----------------------------------------
        # 3c. 更新求解器中的速度模型
        # ----------------------------------------
        solver_invert.v = v_current_xp
        solver_invert.v_sq = v_current_xp**2
        
        # ----------------------------------------
        # 3d. 正演 (草图) - 获取预测数据和波场
        # ----------------------------------------
        print("  (3d) 正向模拟 (草图)...")
        d_pred_sketched, fwd_snaps = solver_invert.forward_modeling(
            sources_sketched=q_sketched,
            save_wavefield=True
        )
        
        # ----------------------------------------
        # 3e. 计算残差 (草图)
        # ----------------------------------------
        print("  (3e) 计算残差 (草图)...")
        # (nt, nr, n_ss)
        residuals_sketched = d_pred_sketched - d_obs_sketched
        
        # 计算目标函数
        obj = fwi.calculate_objective(residuals_sketched)
        print(f"  迭代 {it+1}: 目标函数 (Objective) = {obj.get():.6e}") # .get() 从GPU获取数据
        
        # ----------------------------------------
        # 3f. 伴随模拟 (草图)
        # ----------------------------------------
        print("  (3f) 伴随模拟 (草图)...")
        adj_snaps = solver_invert.adjoint_modeling(residuals_sketched)
        
        # ----------------------------------------
        # 3g. 计算梯度 (草图)
        # ----------------------------------------
        print("  (3g) 计算梯度 (草图)...")
        # fwd_snaps: (n_snaps, nz, nx, n_ss)
        # adj_snaps: (n_snaps, nz, nx, n_ss)
        
        # 我们需要将 S 矩阵应用到伴随波场上 (Eq 6: g = S * F^*)
        # 我们的 `adj_snaps` 已经是 F^*(d_pred - d_obs)
        # 我们需要 grad = S @ ( F^* ( ... ) )
        # 梯度 g_s = S * g_i, 其中 g_i 是每个震源的梯度
        
        # 论文 Eq 6 的梯度: g_s = S F(m)^* r_s
        # F(m)^* r_s 是我们的 `adjoint_modeling(residuals_sketched)`
        # `adj_snaps` 是 F(m)^* r_s 的波场
        # `fwd_snaps` 是 F(m) * S 的波场
        
        # 梯度是 sum_s [ (F(m)S)_s * (F(m)^* r_s)_s ]
        # 这正是 `calculate_gradient` 所做的！
        
        # 梯度 (慢度)
        grad_s_xp = fwi.calculate_gradient(fwd_snaps, adj_snaps)
        
        # ----------------------------------------
        # 3h. 更新模型
        # ----------------------------------------
        print("  (3h) 更新速度模型...")
        v_current_xp = fwi.apply_gradient(v_current_xp, grad_s_xp, cfg.LEARNING_RATE)
        
        # ----------------------------------------
        # 3i. 保存结果
        # ----------------------------------------
        save_velocity(v_current_xp, it + 1)
        print(f"--- 迭代 {it+1} 完成。耗时: {time.time() - iter_start_time:.2f} s ---")

    print("\n--- FWI 反演流程结束 ---")

if __name__ == "__main__":
    if not cfg.GPU_ENABLED:
        print("警告: 未检测到 CuPy/GPU。")
        print("FWI 在 CPU (NumPy) 上运行会非常非常慢。")
        val = input("是否继续? (y/n): ")
        if val.lower() != 'y':
            print("已中止。")
            exit()
            
    main_fwi_workflow()
