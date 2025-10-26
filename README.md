随机源草图 FWI (Randomized Source Sketching FWI)

这个项目是基于论文 arXiv:2108.03961v1 (Randomized Source Sketching for Full Waveform Inversion) 中核心思想的一个简化 Python 实现。

它使用 cupy 库在 GPU 上加速波动方程求解，并使用随机草图（Source Sketching）技术来减少每次迭代所需的正演和伴随模拟次数，从而加速 FWI。

项目结构

config.py: 存储所有的配置参数（网格、时间、震源、反演参数等）。

data_utils.py: 负责加载 Marmousi 模型（或创建占位符）、生成初始模型、生成 Ricker 子波和设置几何。

wave_solver_gpu.py: 核心的 2D 声波方程 FDTD 求解器（正演和伴随）。它被设计为在 cupy (GPU) 或 numpy (CPU) 上运行。

fwi_inversion.py: 包含 FWI 的核心逻辑，包括创建草图矩阵、计算梯度（互相关）和更新速度模型。

main.py: 主执行脚本，用于编排整个工作流程：

生成观测数据（波形图）。

进入 FWI 迭代循环。

在每次迭代中，使用 草图化 的数据和震源执行正演、伴随、梯度计算和模型更新。

保存反演的速度模型（速度图）。

requirements.txt: 项目依赖。

README.md: 本说明文件。

如何运行

!!! 重要提示: Marmousi 数据 !!!

本项目需要一个速度模型文件。

准备你的模型: 获取 Marmousi 速度模型（或其他你选择的模型）。

转换为 .npy: 你需要将其转换为 NumPy 格式 (.npy)。

配置路径: 在 config.py 文件中，将 MODEL_PATH 变量设置为你保存的 .npy 文件的路径。

配置尺寸: 确保 config.py 中的 NZ (深度点数) 和 NX (水平点数) 与你的模型尺寸完全匹配。

如果找不到模型文件，data_utils.py 会自动创建一个非常简单的层状模型作为占位符，但这不足以进行有意义的反演。

步骤:

安装依赖:

pip install -r requirements.txt


注意: cupy 的安装依赖于你的 NVIDIA CUDA 版本。请参考 requirements.txt 中的注释来安装正确的 cupy 版本 (例如 pip install cupy-cuda11x)。

准备 Marmousi 模型:
如上所述，获取 marmousi_model.npy 并更新 config.py。

运行主脚本:

python main.py


工作流程（代码逻辑）

生成观测数据 (波形图):

main.py 首先调用 data_utils.py 加载 v_true (真实速度模型)。

使用 wave_solver_gpu.py 中的 AcousticSolver，在 v_true 上执行**常规的（逐炮）**正向模拟。

这将生成 d_obs_all_shots (GPU 阵列)，形状为 (nt, n_receivers, n_sources)。这就是我们的“真实”波形数据。

FWI 迭代循环:

main.py 加载 v_init (平滑初始模型) 作为 v_current。

循环 N_ITERATIONS 次：
a. 创建草图 (Sketching):
- 生成一个随机的 S 矩阵 (形状 (n_sources, n_supershots)), 其中 n_supershots 远小于 n_sources。
b. 草图化数据:
- 通过矩阵乘法 d_obs_sketched = d_obs_all_shots @ S 将观测数据投影到更小的草图空间。结果形状为 (nt, n_receivers, n_supershots)。
c. 正演 (草图空间):
- 使用 v_current (当前速度) 和 n_supershots 个“超级震源”执行正向模拟（forward_modeling）。
- 得到 d_pred_sketched (预测的草图数据) 和 fwd_snaps (正向波场快照)。
d. 计算残差:
- residuals_sketched = d_pred_sketched - d_obs_sketched。
e. 伴随 (草图空间):
- 以 residuals_sketched 作为伴随源，执行时间反向的伴随模拟（adjoint_modeling）。
- 得到 adj_snaps (伴随波场快照)。
f. 计算梯度:
- fwi_inversion.py 中的 calculate_gradient 通过互相关 fwd_snaps 和 adj_snaps 来计算梯度 grad_s（慢度梯度）。
g. 更新模型 (速度图):
- fwi_inversion.py 中的 apply_gradient 将慢度梯度转换为速度梯度，并使用梯度下降法更新 v_current。
h. 保存:
- 保存当前迭代的速度模型（velocity_iter_XXX.npy 和 .png）。