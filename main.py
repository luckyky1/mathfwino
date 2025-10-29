# main.py
import os
import segyio
import config as cfg
import data_utils as du
from wave_solver_gpu import AcousticSolver
import fwi_inversion as fwi
import numpy as np
import time
from config import xp  # xp = numpy or cupy

DATA_DIR = "../fwi_exercise_data"
paths = du.autodiscover_dataset(DATA_DIR)
print("发现数据：", paths)

cfg.MODEL_PATH          = paths["true_vp"]
cfg.SMOOTH_MODEL_PATH   = paths["start_vp"]
cfg.SYNTHETIC_DATA_PATH = paths["synthetic"]
cfg.RUNFILE_KEY_PATH    = paths["runfile"]


def save_velocity(v_model, name_suffix):
    v_cpu = xp.asnumpy(v_model)
    filename = f"velocity_{name_suffix}.npy"
    np.save(filename, v_cpu)
    print(f"已保存速度模型: {filename}")
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        plt.imshow(v_cpu, aspect='auto', cmap='seismic', vmin=1500, vmax=4500)
        plt.title(f"Velocity {name_suffix}")
        plt.colorbar(label="Velocity (m/s)")
        plt.savefig(f"velocity_{name_suffix}.png")
        plt.close()
    except ImportError:
        pass

def main_fwi_workflow():
    print("--- 开始 FWI 反演工作流程 ---")
    if hasattr(cfg, "RUNFILE_KEY_PATH") and os.path.isfile(cfg.RUNFILE_KEY_PATH):
        params = du.read_key(cfg.RUNFILE_KEY_PATH)
        for k, v in params.items():
            setattr(cfg, k, v)
        print(f"已从 {cfg.RUNFILE_KEY_PATH} 读取并覆盖参数: {list(params.keys())}")

    v_true_np  = du.load_velocity_sgy(cfg.MODEL_PATH)
    v_init_np  = du.load_velocity_sgy(cfg.SMOOTH_MODEL_PATH)
    print("True 模型 shape:", v_true_np.shape, " 初始模型 shape:", v_init_np.shape)

    source_locs_np, receiver_locs_np = du.setup_geometry()
    wavelet_obs_np = du.get_ricker_wavelet(cfg.F0_OBS, cfg.NT, cfg.DT)

    # 加载或生成观测数据
    generated_obs = True
    if hasattr(cfg, "SYNTHETIC_DATA_PATH") and os.path.isfile(cfg.SYNTHETIC_DATA_PATH) and \
       (cfg.SYNTHETIC_DATA_PATH.endswith(".sgy") or cfg.SYNTHETIC_DATA_PATH.endswith(".segy")):
        print("从 SEG-Y 载入观测数据")
        with segyio.open(cfg.SYNTHETIC_DATA_PATH, "r") as segyfile:
            d_obs_all_shots_cpu = segyio.tools.cube(segyfile)
        generated_obs = False
    else:
        solver_true = AcousticSolver(v_true_np, wavelet_obs_np, source_locs_np, receiver_locs_np)
        start_time = time.time()
        d_obs_all_shots, _ = solver_true.forward_modeling(sources_sketched=None, save_wavefield=False)
        print(f"观测数据生成完毕。耗时: {time.time()-start_time:.2f} s")
        d_obs_all_shots_cpu = xp.asnumpy(d_obs_all_shots)
        generated_obs = True

    print("观测数据 shape:", d_obs_all_shots_cpu.shape)
    if generated_obs:
        max_amp = np.max(np.abs(d_obs_all_shots_cpu))
        noise = np.random.standard_normal(d_obs_all_shots_cpu.shape).astype(np.float32)
        d_obs_all_shots_cpu += noise * max_amp * cfg.OBS_NOISE_LEVEL
        print(f"已添加 {cfg.OBS_NOISE_LEVEL*100:.1f}% 噪声到观测数据。")

    print("\n--- 3: 开始 FWI 迭代 (多尺度 + TV 正则 + Adam) ---")
    v_current_xp = xp.asarray(v_init_np, dtype=xp.float32)
    optim_state = {'t': 0, 'm': xp.zeros_like(v_current_xp), 'v': xp.zeros_like(v_current_xp)}
    wavelet_inv_base_np = du.get_ricker_wavelet(cfg.F0_INV, cfg.NT, cfg.DT)
    solver_invert = AcousticSolver(v_current_xp, wavelet_inv_base_np, source_locs_np, receiver_locs_np)

    total_iter_count = 0
    for band_idx, (f_min, f_max) in enumerate(cfg.FREQ_BANDS):
        print(f"\n--- 频段 {band_idx+1}/{len(cfg.FREQ_BANDS)}: {f_min:.1f}–{f_max:.1f} Hz ---")
        wavelet_band_np = du.apply_bandpass_filter(wavelet_inv_base_np, f_min, f_max, cfg.DT)
        solver_invert.source_wavelet = xp.asarray(wavelet_band_np, dtype=xp.float32)
        print("子波 shape:", wavelet_band_np.shape)

        print("过滤观测数据 ...")
        d_obs_filtered_cpu = du.apply_bandpass_filter(d_obs_all_shots_cpu, f_min, f_max, cfg.DT)
        print("过滤后观测数据 shape:", d_obs_filtered_cpu.shape)
        d_obs_filtered_gpu = xp.asarray(d_obs_filtered_cpu, dtype=xp.float32)

        optim_state = {'t': 0, 'm': xp.zeros_like(v_current_xp), 'v': xp.zeros_like(v_current_xp)}

        for it in range(cfg.N_ITER_PER_BAND):
            iter_start_time = time.time()
            total_iter_count += 1

            S = fwi.create_sketching_matrix(cfg.N_SOURCES, cfg.N_SUPERSHOTS)
            S = xp.asarray(S)
            print(f"Iteration {it+1}, Sketching matrix S shape: {S.shape}")

            d_obs_sketched = xp.einsum('trs,so->tro', d_obs_filtered_gpu, S)
            print("d_obs_sketched shape:", d_obs_sketched.shape)

            S_col_sum = xp.sum(S, axis=0)
            q_sketched = solver_invert.source_wavelet[:, xp.newaxis] * S_col_sum[xp.newaxis, :]

            solver_invert.v   = v_current_xp
            solver_invert.v_sq= v_current_xp**2

            d_pred_sketched, fwd_snaps = solver_invert.forward_modeling(
                sources_sketched=q_sketched,
                save_wavefield=True
            )
            print("d_pred_sketched shape:", d_pred_sketched.shape)

            residuals = d_pred_sketched - d_obs_sketched
            res_norm = xp.linalg.norm(residuals)
            print("残差范数 ||r|| =", float(res_norm))

            obj = fwi.calculate_objective(residuals)
            try:
                obj_val = float(obj)
            except Exception:
                obj_val = float(obj.get()) if hasattr(obj, 'get') else float(np.array(obj))
            print("目标函数值 =", obj_val)

            adj_snaps = solver_invert.adjoint_modeling(residuals)
            total_grad_v = fwi.calculate_gradient(
                fwd_snaps, adj_snaps, v_current_xp, cfg.REG_WEIGHT_TV
            )
            grad_norm = xp.linalg.norm(total_grad_v)
            print("梯度范数 ||g|| =", float(grad_norm))

            v_prev = v_current_xp.copy()
            v_current_xp, optim_state = fwi.adam_step(
                total_grad_v, v_current_xp, optim_state,
                cfg.ADAM_LR, cfg.ADAM_BETA1, cfg.ADAM_BETA2
            )
            update_norm = xp.linalg.norm(v_current_xp - v_prev)
            print("模型更新范数 ||Δv|| =", float(update_norm))

            print(f"频段 {band_idx+1}, 迭代 {it+1}/{cfg.N_ITER_PER_BAND}, 总迭代 {total_iter_count} — 耗时 {time.time()-iter_start_time:.2f} 秒\n")

        save_velocity(v_current_xp, f"band{band_idx+1}_{int(f_max)}Hz")
    print("\n--- FWI 反演流程结束 ---")

if __name__ == "__main__":
    if not cfg.GPU_ENABLED:
        print("警告: 未检测到 CuPy/GPU。")
        val = input("FWI 在 CPU (NumPy) 上运行会非常非常慢。是否继续? (y/n): ")
        if val.lower() != 'y':
            print("已中止。")
            exit()
    main_fwi_workflow()