# (新) 增加了带通滤波器功能

import numpy as np
import config as cfg
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, filtfilt
import segyio

def _load_sgy_file(path):
    """
    内部函数：加载 SEG-Y 文件并返回 numpy 数组
    """
    if path.lower().endswith('.sgy') or path.lower().endswith('.segy'):
        with segyio.open(path, "r", ignore_geometry=True) as segyfile:
            cube = segyio.tools.cube(segyfile)
            data = np.array(cube)
        return data
    else:
        raise ValueError(f"文件 {path} 不是 SEG-Y 格式")

def load_velocity_models():
    """
    加载真实速度模型和平滑初始模型。
    如果模型文件不存在，将创建并保存一个简单的占位符。
    支持加载 .npy 和 .sgy 格式的模型文件。
    """
    try:
        # 优先尝试加载真实模型（支持 .sgy 和 .npy）
        if cfg.MODEL_PATH.lower().endswith('.sgy') or cfg.MODEL_PATH.lower().endswith('.segy'):
            v_true = _load_sgy_file(cfg.MODEL_PATH)
            print(f"成功加载真实模型 (SEG-Y): {cfg.MODEL_PATH}")
        else:
            v_true = np.load(cfg.MODEL_PATH)
            print(f"成功加载真实模型 (npy): {cfg.MODEL_PATH}")

        # 确保尺寸匹配
        if v_true.shape != (cfg.NZ, cfg.NX):
            print(f"警告: 加载的模型尺寸 {v_true.shape} 与配置 { (cfg.NZ, cfg.NX)} 不符。")
            print("将调整模型尺寸...")
            # 简单的重采样/裁剪
            v_true_resized = np.zeros((cfg.NZ, cfg.NX))
            min_nz = min(cfg.NZ, v_true.shape[0])
            min_nx = min(cfg.NX, v_true.shape[1])
            v_true_resized[:min_nz, :min_nx] = v_true[:min_nz, :min_nx]
            # 填充剩余部分
            if cfg.NZ > v_true.shape[0]:
                v_true_resized[min_nz:, :] = v_true_resized[min_nz-1:min_nz, :]
            if cfg.NX > v_true.shape[1]:
                v_true_resized[:, min_nx:] = v_true_resized[:, min_nx-1:min_nx]
            v_true = v_true_resized

    except (FileNotFoundError, ValueError):
        print(f"未找到真实模型文件或格式错误: {cfg.MODEL_PATH}。")
        print("正在创建一个简单的层状模型作为占位符...")
        v_true = np.ones((cfg.NZ, cfg.NX)) * 2000.0  # 基础速度
        v_true[cfg.NZ // 2:, :] = 2500.0  # 一个简单的两层模型
        v_true[cfg.NZ * 3 // 4:, :] = 2800.0
        # 添加一些扰动
        v_true[cfg.NZ // 3, cfg.NX // 3:cfg.NX*2//3] = 2200.0
        np.save(cfg.MODEL_PATH, v_true)
        print(f"已保存占位符真实模型到: {cfg.MODEL_PATH}")

    try:
        # 优先尝试加载平滑初始模型（支持 .sgy 和 .npy）
        if cfg.SMOOTH_MODEL_PATH.lower().endswith('.sgy') or cfg.SMOOTH_MODEL_PATH.lower().endswith('.segy'):
            v_init = _load_sgy_file(cfg.SMOOTH_MODEL_PATH)
            print(f"成功加载初始模型 (SEG-Y): {cfg.SMOOTH_MODEL_PATH}")
            if v_init.shape != (cfg.NZ, cfg.NX):
                print(f"警告: 加载的初始模型尺寸 {v_init.shape} 与配置不符。将重新生成。")
                raise FileNotFoundError # 强制重新生成
        else:
            v_init = np.load(cfg.SMOOTH_MODEL_PATH)
            print(f"成功加载初始模型 (npy): {cfg.SMOOTH_MODEL_PATH}")
            if v_init.shape != (cfg.NZ, cfg.NX):
                 print(f"警告: 加载的初始模型尺寸 {v_init.shape} 与配置不符。将重新生成。")
                 raise FileNotFoundError # 强制重新生成

    except (FileNotFoundError, ValueError):
        print(f"未找到初始模型文件或格式错误: {cfg.SMOOTH_MODEL_PATH}。")
        print("正在通过平滑真实模型创建初始模型...")
        # 使用高斯滤波器创建平滑模型
        v_init = gaussian_filter(v_true, sigma=20)
        np.save(cfg.SMOOTH_MODEL_PATH, v_init)
        print(f"已保存初始模型到: {cfg.SMOOTH_MODEL_PATH}")

    return v_true, v_init

def get_ricker_wavelet(f0, nt, dt):
    """
    生成 Ricker 子波
    """
    t = np.arange(0, nt * dt, dt)
    t -= 1.0 / f0  # 时间偏移
    r = (1.0 - 2.0 * (np.pi * f0 * t) ** 2) * np.exp(-(np.pi * f0 * t) ** 2)
    return r

def _butter_bandpass(f_min, f_max, fs, order=5):
    """(新) 内部函数：设计巴特沃斯滤波器"""
    nyq = 0.5 * fs
    low = f_min / nyq
    high = f_max / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def get_bandpass_wavelet(f0, f_min, f_max, nt, dt):
    """
    (新) 生成带通滤波的子波 (用于 *反演*)
    我们首先生成一个平滑的 Ricker 子波，然后对其进行带通滤波。
    这有助于 "避罪"，因为反演子波与观测子波不同。
    """
    fs = 1.0 / dt
    # 使用 f0 生成基础 Ricker 子波
    ricker = get_ricker_wavelet(f0, nt, dt)
    
    b, a = _butter_bandpass(f_min, f_max, fs, order=4)
    # 使用 filtfilt 应用零相位滤波器
    wavelet_filtered = filtfilt(b, a, ricker)
    return wavelet_filtered.astype(np.float32)

def apply_bandpass_filter(data, f_min, f_max, dt):
    """
    (新) 将带通滤波器应用于数据 (CPU)
    data: (nt, n_receivers, n_shots) or (nt, n_receivers) or (nt,)
    """
    fs = 1.0 / dt
    b, a = _butter_bandpass(f_min, f_max, fs, order=4)
    
    # 确保数据是 float64 以获得数值稳定性
    data_filt = filtfilt(b, a, data, axis=0)
    return data_filt.astype(np.float32)

def setup_geometry():
    """
    设置震源和检波器的位置
    """
    # 1. 震源位置
    source_locs = np.zeros((cfg.N_SOURCES, 2), dtype=int)
    source_locs[:, 0] = cfg.SOURCE_DEPTH_Z
    source_locs[:, 1] = np.arange(cfg.SOURCE_START_X, 
                                  cfg.SOURCE_START_X + cfg.N_SOURCES * cfg.SOURCE_INTERVAL_X, 
                                  cfg.SOURCE_INTERVAL_X)

    # 2. 检波器位置
    receiver_locs = np.zeros((cfg.N_RECEIVERS, 2), dtype=int)
    receiver_locs[:, 0] = cfg.RECEIVER_DEPTH_Z
    receiver_locs[:, 1] = np.arange(cfg.RECEIVER_START_X, 
                                    cfg.RECEIVER_START_X + cfg.N_RECEIVERS, 
                                    1)
    
    # 确保位置在网格内
    source_locs[:, 1] = np.clip(source_locs[:, 1], 0, cfg.NX - 1)
    receiver_locs[:, 1] = np.clip(receiver_locs[:, 1], 0, cfg.NX - 1)

    print(f"设置完成: {cfg.N_SOURCES} 个震源, {cfg.N_RECEIVERS} 个检波器。")
    return source_locs, receiver_locs

if __name__ == "__main__":
    # 测试加载
    v_true, v_init = load_velocity_models()
    print(f"真实模型 v_true: min={v_true.min()}, max={v_true.max()}")
    print(f"初始模型 v_init: min={v_init.min()}, max={v_init.max()}")

    # 可视化 (需要 matplotlib)
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        im1 = axes[0].imshow(v_true, aspect='auto', cmap='seismic')
        axes[0].set_title("True Velocity (m/s)")
        plt.colorbar(im1, ax=axes[0])
        
        im2 = axes[1].imshow(v_init, aspect='auto', cmap='seismic')
        axes[1].set_title("Initial Velocity (m/s)")
        plt.colorbar(im2, ax=axes[1])
        
        plt.tight_layout()
        plt.savefig("velocity_models.png")
        print("已保存速度模型对比图 'velocity_models.png'")
    except ImportError:
        print("未安装 matplotlib，跳过可视化。")
