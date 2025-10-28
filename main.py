# (新) 架构重大更新：
# 1. 增加 "避罪" (噪声, 不同子波)
# 2. 增加 多尺度外循环
# 3. 使用 Adam 优化器

import os
import segyio
import config as cfg
import data_utils as du
from wave_solver_gpu import AcousticSolver
import fwi_inversion as fwi
import numpy as np
import time
from config import xp # 动态导入 cupy 或 numpy

def save_velocity(v_model, name_suffix):
    """保存速度模型 (从GPU下载到CPU)"""
    v_cpu = xp.asnumpy(v_model)
    filename = f"velocity_{name_suffix}.npy"
    np.save(filename, v_cpu)
    print(f"已保存速度模型: {filename}")
    
    # 可选：保存图像 (清单 7)
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        # 使用 vmin/vmax 保持色标一致
        plt.imshow(v_cpu, aspect='auto', cmap='seismic', vmin=1500, vmax=4500)
        plt.title(f"Velocity {name_suffix}")
        plt.colorbar(label="Velocity (m/s)")
        plt.savefig(f"velocity_{name_suffix}.png")
        plt.close()
    except ImportError:
        pass

def main_fwi_workflow():
    print("--- 开始 FWI 反演工作流程 ---")
    
    # (新) 如果配置中有 RUNFILE_KEY_PATH 并且文件存在，读取并覆盖参数
    if hasattr(cfg, "RUNFILE_KEY_PATH") and os.path.isfile(cfg.RUNFILE_KEY_PATH):
        params = du.read_key(cfg.RUNFILE_KEY_PATH)
        for k, v in params.items():
            setattr(cfg, k, v)
        print(f"已从 {cfg.RUNFILE_KEY_PATH} 读取并覆盖参数: {list(params.keys())}")
    
    # ----------------------------------------
    # 1. 加载模型和几何
    # ----------------------------------------
    v_true_np, v_init_np = du.load_velocity_models()
    source_locs_np, receiver_locs_np = du.setup_geometry()
    
    # (新) 观测子波 (Ricker) (清单 1)
    wavelet_obs_np = du.get_ricker_wavelet(cfg.F0_OBS, cfg.NT, cfg.DT)

    # ----------------------------------------
    # 2. 生成 "观测数据" (波形图)
    # ----------------------------------------
    print("步骤 2: 生成观测数据 (使用真实模型)...")
    
    generated_obs = True
    if hasattr(cfg, "SYNTHETIC_DATA_PATH") and os.path.isfile(cfg.SYNTHETIC_DATA_PATH) and \
       (cfg.SYNTHETIC_DATA_PATH.endswith(".sgy") or cfg.SYNTHETIC_DATA_PATH.endswith(".segy")):
        print("从 SEG-Y 载入观测数据")
        with segyio.open(cfg.SYNTHETIC_DATA_PATH, "r") as segyfile:
            d_obs_all_shots_cpu = segyio.tools.cube(segyfile)  # shape: (nt, n_receivers, n_sources)
        generated_obs = False
    else:
        solver_true = AcousticSolver(v_true_np, wavelet_obs_np, source_locs_np, receiver_locs_np)
        start_time = time.time()
        d_obs_all_shots, _ = solver_true.forward_modeling(
            sources_sketched=None, 
            save_wavefield=False
        )
        print(f"观测数据生成完毕。耗时: {time.time() - start_time:.2f} s")

    # (新) "避罪" (清单 1): 添加高斯噪声
    if generated_obs:
        max_amp = xp.max(xp.abs(d_obs_all_shots))
        noise = xp.random.standard_normal(d_obs_all_shots.shape).astype(xp.float32)
        d_obs_all_shots += noise * max_amp * cfg.OBS_NOISE_LEVEL
        print(f"已添加 {cfg.OBS_NOISE_LEVEL*100}% 噪声到观测数据。")
    
    # (新) 将观测数据移至 CPU 以便进行滤波
    if generated_obs:
        d_obs_all_shots_cpu = xp.asnumpy(d_obs_all_shots)
        del d_obs_all_shots # 释放 GPU 内存
    else:
        d_obs_all_shots_cpu = np.asarray(d_obs_all_shots_cpu)

    # ----------------------------------------
    # 3. 开始 FWI 迭代
    # ----------------------------------------
    print("\n--- 步骤 3: 开始 FWI 迭代 (多尺度 + TV正则化 + Adam) ---")
    
    v_current_xp = xp.asarray(v_init_np, dtype=xp.float32)
    
    # (新) 初始化 Adam 优化器状态 (清单 4)
    optim_state = {
        't': 0,
        'm': xp.zeros_like(v_current_xp),
        'v': xp.zeros_like(v_current_xp)
    }
    
    # (新) "避罪" (清单 1): 
    # 为反演准备一个不同的 (平滑的) Ricker 子波，稍后将对其进行带通滤波
    wavelet_inv_base_np = du.get_ricker_wavelet(cfg.F0_INV, cfg.NT, cfg.DT)
    
    # 初始化反演求解器 (子波和速度将在循环中更新)
    solver_invert = AcousticSolver(v_current_xp, wavelet_inv_base_np, source_locs_np, receiver_locs_np)

    # ----------------------------------------
    # (新) 3a. 多尺度外循环 (清单 1, 5)
    # ----------------------------------------
    total_iter_count = 0
    for band_idx, (f_min, f_max) in enumerate(cfg.FREQ_BANDS):
        print(f"\n--- 处理频段 {band_idx+1}/{len(cfg.FREQ_BANDS)}: {f_min:.1f} - {f_max:.1f} Hz ---")
        
        # 1. 为反演创建带通子波
        wavelet_band_np = du.apply_bandpass_filter(wavelet_inv_base_np, f_min, f_max, cfg.DT)
        solver_invert.source_wavelet = xp.asarray(wavelet_band_np, dtype=xp.float32)
        
        # 2. 过滤观测数据到当前频段
        print("  正在过滤观测数据...")
        d_obs_filtered_cpu = du.apply_bandpass_filter(d_obs_all_shots_cpu, f_min, f_max, cfg.DT)
        d_obs_filtered_gpu = xp.asarray(d_obs_filtered_cpu, dtype=xp.float32)

        # (新) 3. 重置优化器状态 (可选，但通常推荐)
        optim_state = {
            't': 0,
            'm': xp.zeros_like(v_current_xp),
            'v': xp.zeros_like(v_current_xp)
        }
        print("  已重置 Adam 优化器状态。")

        # ----------------------------------------
        # 3b. 当前频段的 FWI 迭代
        # ----------------------------------------
        for it in range(cfg.N_ITER_PER_BAND):
            iter_start_time = time.time()
            total_iter_count += 1
            
            # (清单 3) 每次迭代都重采样 S (抑制交叉干扰)
            S = fwi.create_sketching_matrix(cfg.N_SOURCES, cfg.N_SUPERSHOTS)
            S = xp.asarray(S)
            
            # (清单 3) 草图化观测数据 d_s = D * S
            # (nt, n_receivers, n_sources) @ (n_sources, n_supershots) -> (nt, n_receivers, n_supershots)
            d_obs_sketched = xp.einsum('trs,so->tro', d_obs_filtered_gpu, S)
            
            # (清单 3) 草图化震源 q_s = Q * S
            # 我们的求解器假设 q_s 是 (nt, n_supershots) 
            # 并且被注入到 *所有* 原始震源位置
            # q_s(t, isuper) = sum_i [ q_i(t) * S(i, isuper) ]
            # 假设 q_i(t) = wavelet(t) for all i
            # q_s(t, isuper) = wavelet(t) * sum_i[ S(i, isuper) ]
            
            S_col_sum = xp.sum(S, axis=0) # (n_supershots,)
            # (nt, 1) * (1, n_supershots) -> (nt, n_supershots)
            q_sketched = solver_invert.source_wavelet[:, xp.newaxis] * S_col_sum[xp.newaxis, :]
            
            # 更新求解器中的速度模型
            solver_invert.v = v_current_xp
            solver_invert.v_sq = v_current_xp**2
            
            # 正演 (草图) d_pred = F(m) * S
            d_pred_sketched, fwd_snaps = solver_invert.forward_modeling(
                sources_sketched=q_sketched,
                save_wavefield=True
            )
            
            # 计算残差 (草图) r_s = d_pred_s - d_obs_s
            residuals_sketched = d_pred_sketched - d_obs_sketched
            
            obj = fwi.calculate_objective(residuals_sketched)
            try:
                obj_val = float(obj)
            except Exception:
                obj_val = float(obj.get()) if hasattr(obj, 'get') else float(np.array(obj))
            
            # 伴随模拟 (草图) v_s = F(m)^* * r_s
            adj_snaps = solver_invert.adjoint_modeling(residuals_sketched)
            
            # (新) 计算组合梯度 (L2 + TV) (清单 4)
            # g = g_L2 + w_tv * g_TV
            total_grad_v = fwi.calculate_gradient(
                fwd_snaps, adj_snaps, 
                v_current_xp, cfg.REG_WEIGHT_TV
            )
            
            # (新) 使用 Adam 更新模型 (清单 4)
            v_current_xp, optim_state = fwi.adam_step(
                total_grad_v, v_current_xp, optim_state,
                cfg.ADAM_LR, cfg.ADAM_BETA1, cfg.ADAM_BETA2
            )
            
            print(f"  频段 {band_idx+1} | 迭代 {it+1}/{cfg.N_ITER_PER_BAND} | "
                  f"总迭代 {total_iter_count} | 目标函数 = {obj_val:.6e} | 耗时: {time.time() - iter_start_time:.2f} s")

        # 每个频段结束时保存一次 (清单 6, 7)
        save_velocity(v_current_xp, f"band_{band_idx+1:02d}_{f_max:.0f}Hz")

    print("\n--- FWI 反演流程结束 ---")

if __name__ == "__main__":
    if not cfg.GPU_ENABLED:
        print("警告: 未检测到 CuPy/GPU。")
        val = input("FWI 在 CPU (NumPy) 上运行会非常非常慢。是否继续? (y/n): ")
        if val.lower() != 'y':
            print("已中止。")
            exit()
    main_fwi_workflow()