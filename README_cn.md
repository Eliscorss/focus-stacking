# SG3 Focus Stacking

本项目将同一刀具视角下、在不同焦平面拍摄的一组图像融合为一幅景深更大的图像，用于完整呈现弯曲刀具的前刀面。图像由外部系统采集，本项目只处理已有的图像。

项目实现并比较了四种焦点堆叠方法。所有方法在相同的输入、配准和评价条件下运行，比较它们的清晰度、对源图信息的保留和运行时间。

## 方法

| 方法 | 原理 | 参考文献 |
| --- | --- | --- |
| `laplacian` | 计算各帧的局部 Laplacian 清晰度，逐像素选取最清晰的帧，经多数投票平滑后复制像素，作为基线 | Laplacian 清晰度与逐像素选择参见 Nayar、Nakagawa，1994，[*Shape from Focus*](https://doi.org/10.1109/34.308479)；多数投票一致性验证参见 Li 等，2001，[*Combination of images with diverse focuses using the spatial frequency*](https://doi.org/10.1016/S1566-2535(01)00038-0) |
| `guided_filter` | 由均值滤波得到粗清晰度图，经引导滤波细化后逐像素选帧并去除小区域，再用引导滤波生成平滑权重进行加权融合 | Qiu 等，2019，[*Guided filter-based multi-focus image fusion through focus region detection*](https://doi.org/10.1016/j.image.2018.12.004)；[作者代码](https://github.com/bitname/Multi-focus-image-fusion-GFDF) `40c2f25` |
| `laplacian_pyramid` | 将图像分解为 Laplacian 金字塔，细节层选取局部能量最大的系数，顶层按局部方差和熵选择，再逐层重建 | Wang、Chang，2011，[*A Multi-focus Image Fusion Method Based on Laplacian Pyramid*](https://www.jcomputers.us/vol6/jcp0612-07.pdf) |
| `ifcnn` | 用预训练卷积网络提取各帧特征，逐元素取最大值融合后重建图像；使用作者发布的权重，不重新训练 | Zhang 等，2020，[*IFCNN: A general image fusion framework based on convolutional neural network*](https://doi.org/10.1016/j.inffus.2019.07.011)；[作者代码](https://github.com/uzeful/IFCNN) `7dd4a2a` |

## 处理流程

每个视角的一组图像按以下步骤处理，四种方法共用同一流程，只在第 4 步不同：

1. 按文件名的自然顺序读取该视角的全部图像。
2. 以中间帧为参考，用 SIFT 特征匹配估计每帧的缩放和平移；直接匹配失败时，改为经相邻帧间接对齐。
3. 将所有帧变换到参考帧位置，裁剪到各帧共同的有效区域，并生成归一化到 [0, 1] 的灰度副本。
4. 用所选方法融合配准后的图像。
5. 在评价区域内计算五项评价指标，保存融合图和结果文件。

统一设定：

- 几何模型为缩放加平移（对焦会改变放大率），不考虑旋转和剪切。
- 配准在长边不超过 1600 像素的缩小图上进行，结果换算回原图分辨率后再变换和融合。
- 所有方法使用同一组配准结果、灰度副本和评价区域。
- 没有全清晰的真值图像，因此不使用以真值为参照的指标，只使用融合图自身的清晰度指标和以源帧为参照的融合质量指标（见[评价指标](#评价指标)）。

## 环境安装

本地测试环境为 Python 3.11（最低 3.10）。

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

基础依赖不含 PyTorch，只有 IFCNN 需要。IFCNN 只在 NVIDIA CUDA GPU 上运行，GPU 不可用时报错，不会改用 CPU。按本机驱动选择 CUDA 版本（见 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)），例如：

```powershell
pip install "torch>=2.4" --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.cuda.is_available())"
```

IFCNN 权重需手动下载，程序运行时不联网。下载 [IFCNN-MAX.pth](https://github.com/uzeful/IFCNN/raw/1d281720468bb0c317957b6bd26929ae45a9dfb5/Code/snapshots/IFCNN-MAX.pth)，保存为 `methods/weights/IFCNN-MAX.pth`。加载时会校验 SHA-256：

```text
6022b44c88a2f0367ba9b08fcdf0d663745d9a966fca0ee1f41867797b6ff53f
```

## 数据准备

```
data/raw/
  <刀具名>/
    view<N>/
      *.png
```

- 每个 `view<N>` 文件夹是一个独立的焦点序列，融合为一幅图像。视角名为小写 `view` 加无前导零的正整数，如 `view1`、`view10`。
- 支持 PNG、JPEG、TIFF、BMP 格式的三通道 `uint8` / `uint16` 彩色图像；同一序列内的尺寸和位深须一致。
- `data/raw/` 是只读输入，程序不会修改其中的文件。

## 运行

```powershell
# 某把刀具的全部视角、全部方法
python run_benchmark.py --input data\raw\<刀具名>

# 指定视角和方法（方法可选 laplacian、guided_filter、laplacian_pyramid、ifcnn、all）
python run_benchmark.py --input data\raw\<刀具名>\view1 data\raw\<刀具名>\view2 --method laplacian

# 只在 ROI 矩形内评分：X Y 宽 高，坐标基于裁剪后的融合图
python run_benchmark.py --input data\raw\<刀具名> --roi 600 200 1100 1200

# 查看全部命令参数
python run_benchmark.py --help
```

本项目数据所用的命令（ROI 按各刀具分别设定）：

```powershell
python run_benchmark.py --input data\raw\Alu_WSP_12x80 --roi 600 200 1100 1300
python run_benchmark.py --input data\raw\Garant_202244_D10 --roi 600 200 1100 1100
python run_benchmark.py --input data\raw\GoMill-D6-L100 --roi 600 200 1100 1200
python run_benchmark.py --input data\raw\Kro_DEMO_10 --roi 600 200 1100 1200
python run_benchmark.py --input data\raw\Kro_FM16_8mm_6 --roi 600 200 900 1200
python run_benchmark.py --input data\raw\Krue_PIN_MAPAL_d12 --roi 600 200 1100 1200
python run_benchmark.py --input data\raw\Krue_Stahl_10mm_Plan --roi 600 200 1100 1200
```

## 输出与结果解读

每个视角的结果保存在 `results/<刀具名>/<视角>/`：

| 文件 | 内容 |
| --- | --- |
| `<方法>.png` | 该方法的融合结果（裁剪后的原图分辨率） |
| `benchmark.csv` | 每个方法一行：评价指标、融合耗时、状态和错误原因 |
| `run_info.json` | 输入文件顺序、各方法实际生效的参数、配准结果和软件版本 |
| `metrics_comparison.png` | 五项评价指标的柱状图，每项一个子图 |
| `roi_preview.png` | 指定 `--roi` 时生成，在参考帧上用红框标出评价区域 |


`benchmark.csv` 中的评价指标和耗时：

| 列 | 指标 | 含义 |
| --- | --- | --- |
| `tenengrad` | Tenengrad | 3×3 Sobel 梯度平方的平均值，强边缘权重更大。越高越清晰 |
| `average_gradient` | 平均梯度 AG | 相邻像素前向差分幅值的平均值（Kumar 2013，根号内不除以 2）。越高越清晰 |
| `q_abf` | Q^AB/F | 源帧的 Sobel 边缘强度和方向在融合图中的保留程度，按源帧边缘强度加权。[0, 1]，越高越好 |
| `q_y` | Q_Y | 局部窗口内融合图与源帧的 SSIM：源帧彼此相似时按局部方差加权平均，否则取最大值。[−1, 1]，实际一般在 [0, 1]，越高越好 |
| `q_ncie` | Q_NCIE | 源帧与融合图之间基于秩的非线性相关矩阵的特征值熵。[0, 1]，越高越好 |
| `fusion_seconds` | 融合耗时 | 只计方法本身的融合时间（秒），不含读取、配准、评价和保存；IFCNN 的模型加载与预热另记在 `run_info.json`。IFCNN 在 GPU 上运行，其耗时不能与 CPU 方法直接比较 |

## 评价指标

没有全清晰的真值图像，指标分两类：

- **融合图自身的清晰度（辅助）**：Tenengrad 和 AG，只看融合图本身。噪声、振铃和接缝同样会提高分数，所以只作为辅助量。
- **以源帧为参照的融合质量**：Q^AB/F、Q_Y、Q_NCIE，分别对应 Liu 等 2012 年分类（[*Objective Assessment of Multiresolution Image Fusion Algorithms for Context Enhancement in Night Vision*](https://doi.org/10.1109/TPAMI.2011.109)）中的图像特征类、结构相似类和信息论类。它们只把同一视角的源帧当作参照，不需要真值。

各指标之间不合成总分。所有指标都使用同一次配准得到的 float32 [0, 1] 灰度源帧，融合图按相同方式转为灰度，在同一 ROI 内统计并去掉图像 1 px 边界。局部滤波的结果与在整幅图上计算相同（Q_Y 在 ROI 外扩半个窗口的裁剪区上滤波，结果逐位一致）。Q_NCIE 的直方图只统计 ROI 内的像素。实际生效的参数记录在 `run_info.json` 的 `q_abf`、`q_y`、`q_ncie` 下，默认值位于各指标文件顶部的 `DEFAULT_PARAMETERS`。

Q_Y 计算的是融合图与**源帧**之间的局部 SSIM，不是与真值之间的 SSIM，因此与“不把真值 SSIM 作为主要指标”的约定不冲突。

原文核对时参考了 Zheng Liu 的 MATLAB 实现 [imageFusionMetrics](https://github.com/zhengliu6699/imageFusionMetrics)，提交 `d6f7f1a`（`metricXydeas.m`、`metricYang.m`、`metricWang.m`）。该代码未声明许可证，本项目没有复制它，用 Python 独立实现。它与原文不一致的地方已在下文注明。

### Q^AB/F（`evaluations/edge_transfer.py`）

依据：Xydeas、Petrović，2000，[*Objective image fusion performance measure*](https://doi.org/10.1049/el:20000267)，Electronics Letters 36(4)，308–309。

原文规则：
- 3×3 Sobel 得到边缘强度 g = √(sx² + sy²) 和方向 α = arctan(sy / sx)。
- 相对强度 G^AF = g_F / g_A（g_A > g_F 时），否则为 g_A / g_F；相对方向 A^AF = ||α_A − α_F| − π/2| / (π/2)（式 4，反相对比度也算作保留）。
- Q_g = Γg / (1 + e^{κg(G − σg)})，Q_α = Γα / (1 + e^{κα(A − σα)})，Q^AF = Q_g · Q_α。
- Q^AB/F = ΣΣ (Q^AF·w^A + Q^BF·w^B) / ΣΣ (w^A + w^B)，w = g^L，为全局比值。
- 常数 Γg = 0.9994，κg = −15，σg = 0.5，Γα = 0.9879，κα = −22，σα = 0.8。

说明与工程适配：
- 原文图注把 κ 印成正值；按式 (5)、(6) 和 SPIE 会议版图 3 中递增的 sigmoid，取负值。
- L：原文实验用 1.5；本项目按用户选择采用后续文献常用的 L = 1。
- 按原文常数，融合图与源帧完全相同时，单像素上限约为 0.975，而不是 1。
- sx = 0 时取 α = π/2；源帧和融合图梯度都为 0 时 G = 1；源帧梯度为 0 的像素在 L > 0 时权重为 0。
- Wang 2008 章节和 Liu 2012 正文把方向公式简化成 1 − |α_A − α_F| / (π/2)；Liu 代码改用 Γ = 1、κ = −10/−20、σα = 0.75，并对逐像素比值求平均。本项目都没有采用。

N 帧扩展：Q = Σ_n ΣΣ Q^{nF}·w^n / Σ_n ΣΣ w^n，是原式的直接推广，原文也写明该方法可以推广到两幅以上输入。离焦帧边缘弱，权重小。

### Q_Y（`evaluations/structural_similarity.py`）

依据：Yang、Zhang、Wang、Liu，2008，[*A novel similarity based quality metric for image fusion*](https://doi.org/10.1016/j.inffus.2006.09.001)，Information Fusion 9(2)，156–160。

原文规则：
- 在 7×7 滑动窗口 w 内逐像素计算 SSIM(A, B | w)、SSIM(A, F | w)、SSIM(B, F | w)，C1 = C2 = 2×10⁻¹⁶。
- SSIM(A, B | w) ≥ 0.75 时，Q(w) = λ(w)·SSIM(A, F | w) + (1 − λ(w))·SSIM(B, F | w)，λ(w) = s(A | w) / (s(A | w) + s(B | w))，s 为局部方差；否则 Q(w) = max(SSIM(A, F | w), SSIM(B, F | w))。
- Q_Y 为所有窗口的平均值。

说明与工程适配：
- 原文没有说明窗口形状，本项目按 Liu 代码采用 σ = 1.5 的 7×7 高斯窗。
- 常数直接用于 [0, 1] 灰度（原文为 8 位尺度）。两种尺度下常数都远小于实际局部方差，差别可以忽略。计算使用 float64。
- 常数接近 0，因此在平坦且带噪声的窗口中，SSIM 只反映噪声之间的相关性，接近随机值。ROI 中平坦区域较多时应注意。
- 所有源帧在某窗口的局部方差都为 0 时，各帧等权。

N 帧扩展：在每个窗口中，所有源帧两两 SSIM 的最小值 ≥ 0.75 时，按 λ_n = s_n / Σ_m s_m 对 SSIM(I_n, F) 加权平均；否则取 max_n SSIM(I_n, F)。只有一帧时即为 SSIM(I_1, F) 的平均。原文写明多源图像“可以类似地得到”，但没有给出具体规则；这里用“全部源帧彼此相似”保留原文区分冗余区域和互补区域的思路。焦点序列中远端帧通常互不相似，所以纹理区域基本走取最大值的分支。

### Q_NCIE（`evaluations/information.py`）

依据：Wang、Shen、Zhang，2005，[*A nonlinear correlation measure for multivariable data set*](https://doi.org/10.1016/j.physd.2004.11.001)，Physica D 200，287–295；Wang、Shen、Jin，2008，*Performance evaluation of image fusion techniques*，收录于 Stathaki（编）*Image Fusion: Algorithms and Applications*，Academic Press，第 19 章，469–492。

原文规则：
- 每个变量按大小排序，依次分成 b 个等样本数的秩区间，样本对落入 b×b 网格。NCC(X, Y) = H(X) + H(Y) − H(X, Y)，熵以 b 为底，范围 [0, 1]（Physica D 式 4–7）。
- K 个变量构成 NCC 矩阵 R（对角线为 1），λ_i 为其特征值，H_R = −Σ (λ_i / K)·log_K(λ_i / K)，NCIE = 1 − H_R，范围 [0, 1]（式 9–10）。

说明与工程适配：
- b = 256。原文在图像实验中没有给出 b，这里取 8 位灰度级数，与 Liu 2012 相同。
- 并列值保持像素顺序（稳定排序），使每个区间严格等样本数；这样一幅图像与自身的 NCC 等于 1，与原文的“前 N/b 个样本进入第一个区间”一致。
- R 不一定半正定。负特征值置 0 后重新缩放，使 Σλ = K。
- 2008 年章节式 19.35 把对数底写成 b，这与它自己给出的性质（变量互不相关时 NCIE = 0）及实验数值都不符，因此按 Physica D 以 K 为底。
- Liu 2012 和 Liu 代码改用灰度联合直方图并以 256 为底。文献中常见的约 0.8 的 Q_NCIE 来自那个版本，与本项目的数值不可比。
- 存在有限样本偏差：完全独立的变量 NCC 也略大于 0，ROI 像素越少，偏差越大。

N 帧扩展：原定义就支持 K 个变量，直接取 K = N + 1（N 帧源帧加融合图）。

### 已放弃的指标

梯度过冲比例（`gradient_overshoot_ratio`）已被用户放弃，不得自行加回。原因：
- 它只能检测“融合梯度超过所有源帧”这一类伪影，看不到细节损失和重影。
- GFDF 的输出是各源帧的非负归一化加权平均，结构上几乎不会产生过冲，70 个视角中有 64 个为 0。
- Laplacian 与 IFCNN 的排序会随容差参数反转，而这些参数没有文献依据。

Laplacian 方差和越界比例在此之前已被用户放弃。


## 项目结构

```
run_benchmark.py          唯一入口：读取、配准、调用各方法融合、评价、计时并写出结果
methods/
  laplacian.py            局部 Laplacian（Baseline）
  guided_filter.py        GFDF 引导滤波融合
  laplacian_pyramid.py    Laplacian 金字塔融合
  ifcnn.py                IFCNN-MAX（需 CUDA GPU）
  weights/                IFCNN 权重
evaluations/
  sharpness.py            Tenengrad、平均梯度 AG，以及各指标共用的灰度与 ROI 准备
  edge_transfer.py        Q^AB/F
  structural_similarity.py  Q_Y
  information.py          Q_NCIE
data/raw/                 原始焦点序列（只读）
results/                  运行结果
requirements.txt          依赖
```
