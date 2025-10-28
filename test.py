# test_run.py
import config as cfg
import data_utils as du
from wave_solver_gpu import AcousticSolver
import numpy as np
import time
from config import xp  # xp 是 numpy 或 cupy

def run_quick_test():
    print("=== 快速测试：加载数据 & 运行 1 次迭代 ===")
    # 1. 加载模型（真模型 + 初始模型）
    v_true_np, v_init_np = du.load_velocity_models()
    print("Loaded true and initial model shapes:", v_true_np.shape, v_init_np.shape)

    # 2. 简化几何：使用 1 炮、少量接收器
    source_locs_np, receiver_locs_np = du.setup_geometry(num_shots=1, num_receivers=10)
    print("Shots:", source_locs_np.shape, "Receivers:", receiver_locs_np.shape)

    # 3. 子波
    wavelet_np = du.get_ricker_wavelet(cfg.F0_INV, cfg.NT, cfg.DT)
    print("Wavelet length:", wavelet_np.shape)

    # 4. 创建 solver，用初始模型
    solver = AcousticSolver(v_init_np, wavelet_np, source_locs_np, receiver_locs_np)

    # 5. 生成一次预测数据
    start_time = time.time()
    d_pred, _ = solver.forward_modeling(sources_sketched=None, save_wavefield=False)
    print("Forward modeling done in {:.2f} s, data shape: {}".format(time.time()-start_time, d_pred.shape))

    # 6. 简单更新（不做复杂优化）：
    #    计算残差与梯度（假设 fwi.calculate_gradient 已定义）
    residual = d_pred - d_pred  # 用自身做残差测试零场景
    grad = np.zeros_like(v_init_np)
    print("Gradient computed (dummy) shape:", grad.shape)

    # 7. 模型更新（简单一步）
    v_new = v_init_np - 1e-3 * grad
    print("Updated model shape:", v_new.shape)

    print("=== 测试完成 ===")

if __name__ == "__main__":
    run_quick_test()