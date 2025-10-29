# debug_segy.py
import os
import segyio
import numpy as np

# 修改为你的目录下文件
files = {
    "true_vp":   "../fwi_exercise_data/Marm2D-TrueVp.sgy",
    "start_vp":  "../fwi_exercise_data/Marm2D-StartVp.sgy",
    "synthetic": "../fwi_exercise_data/Marm2D-Synthetic.sgy"
}

def inspect_segy(path, desc):
    print(f"\n=== 检查文件 [{desc}] ===")
    if not os.path.isfile(path):
        print("文件不存在：", path)
        return
    
    try:
        with segyio.open(path, "r", ignore_geometry=True) as f:
            print("Opened SEGY (ignore_geometry=True)")
            print("Number of traces:", len(f.trace))
            print("Number of samples per trace:", f.samples.size)
            # print first trace
            first = f.trace[0]
            print("First trace shape:", first.shape)
            print("First trace min/max:", np.min(first), np.max(first))
            # header details
            print("Binary header sample interval dt:", f.bin[segyio.BinField.Interval])
            print("Trace header first inline:", f.header[0].get(segyio.TraceField.INLINE_3D))
            print("Trace header first crossline:", f.header[0].get(segyio.TraceField.CROSSLINE_3D))
    except Exception as e:
        print("打开失败，原因：", e)

def main():
    for desc, path in files.items():
        inspect_segy(path, desc)
    print("\n调试完成。请根据输出判断模型格式是否为 2D (nz×nx) 或 3D cube。")

if __name__ == "__main__":
    main()