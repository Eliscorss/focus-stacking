# SG3 Focus Stacking

本项目将同一刀具视角下、在不同焦平面拍摄的一组图像融合为一幅景深更大的图像，用于完整呈现弯曲刀具的前刀面。图像由外部系统采集，本项目只处理已有的图像。

项目实现并比较了四种焦点堆叠方法。所有方法在相同的输入、配准和评价条件下运行，比较它们的清晰度、融合伪影和运行时间。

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
5. 在评价区域内计算三项评价指标，保存融合图和结果文件。

统一设定：

- 几何模型为缩放加平移（对焦会改变放大率），不考虑旋转和剪切。
- 配准在长边不超过 1600 像素的缩小图上进行，结果换算回原图分辨率后再变换和融合。
- 所有方法使用同一组配准结果、灰度副本和评价区域。
- 没有全清晰的真值图像，因此只使用无参考评价指标。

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
| `metrics_comparison.png` | 三项评价指标的柱状图，每项一个子图 |
| `roi_preview.png` | 指定 `--roi` 时生成，在参考帧上用红框标出评价区域 |


`benchmark.csv` 中的评价指标和耗时：

| 列 | 指标 | 含义 |
| --- | --- | --- |
| `tenengrad` | Tenengrad | 3×3 Sobel 梯度平方的平均值，强边缘权重更大。越高越清晰 |
| `average_gradient` | 平均梯度 AG | 相邻像素前向差分幅值的平均值（Kumar 2013，根号内不除以 2）。越高越清晰 |
| `gradient_overshoot_ratio` | 梯度过冲比例 | 融合图边缘强度超过所有源帧（加容差）的像素比例，对应接缝、光晕、振铃或被放大的噪声。越低越好 |
| `fusion_seconds` | 融合耗时 | 只计方法本身的融合时间（秒），不含读取、配准、评价和保存；IFCNN 的模型加载与预热另记在 `run_info.json`。IFCNN 在 GPU 上运行，其耗时不能与 CPU 方法直接比较 |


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
  sharpness.py            Tenengrad、平均梯度 AG
  artifacts.py            梯度过冲比例
data/raw/                 原始焦点序列（只读）
results/                  运行结果
requirements.txt          依赖
```
