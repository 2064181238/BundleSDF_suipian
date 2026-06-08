# BundleSDF - 3D 物体重建与追踪系统

## 项目概述

BundleSDF 是 NVIDIA 开发的 3D 物体追踪与点云重建系统，支持实时的物体 6DoF 姿态估计、3D 网格重建和精细的点云配准评估。该系统结合了 NERF、捆绑调整和深度学习等多种技术。

**核心功能：**
- 🎯 实时物体 6DoF 姿态追踪
- 🧊 神经辐射场 (NeRF) 3D 重建
- 🔍 高精度点云评估与配准
- 🛠️ 网格优化与转换工具
- 📊 详细的重建质量评估

---

## 项目结构

```
BundleSDF/
├── README.md                          # 项目总说明
├── LICENSE.txt                        # 许可证
├── config.yml                         # 主配置文件
│
├── 核心脚本 (根目录)
│   ├── bundlesdf.py                  # 主程序入口（点云重建、追踪）
│   ├── nerf_runner.py                # NeRF 模型训练与推理
│   ├── gui.py                        # 可视化交互界面
│   ├── run.sh                        # 主运行脚本
│   ├── run_ho3d.py                   # HO3D 数据集测试脚本
│   ├── benchmark_ho3d.py             # HO3D 基准测试
│   └── config.yml                    # 配置文件
│
├── 点云评估工具 (evaluation/)
│   ├── evaluate_point_cloud.py       # 核心评估工具
│   │   └── 支持多种配准方法与评估指标
│   ├── plot_metrics.py               # 论文质量的指标可视化
│   ├── compare_schemes.py            # 方案对比分析
│   ├── refine_and_evaluate.py        # 点云细化与评估
│   ├── evaluation_examples.py        # 使用示例
│   ├── diagnose_clouds.py            # 点云诊断工具
│   └── simple_scheme_comparison.py   # 简单方案对比
│
├── 工具与实用脚本 (tools_utilities/)
│   ├── mesh_to_pointcloud.py         # 网格转点云采样
│   ├── generate_pose_from_csv.py     # 姿态数据处理
│   ├── segment_images.py             # 图像分割工具
│   ├── segmentation_utils.py         # 分割工具库
│   ├── deep_diagnose.py              # 深度点云诊断
│   └── scheme_*.py                   # 各类优化方案实现
│
├── 依赖库 (已集成)
│   ├── BundleTrack/                  # 物体追踪模块
│   ├── kaolin/                       # NVIDIA 3D 深度学习库
│   ├── pytorch3d/                    # Meta PyTorch3D 库
│   ├── opencv/                       # OpenCV 计算机视觉库
│   └── pcl/                          # 点云处理库
│
├── 数据目录
│   ├── data/                         # 输入数据（视频、点云等）
│   ├── results/                      # 重建结果输出
│   ├── gt/                           # 真值数据
│   ├── pred/                         # 预测结果
│   ├── out/                          # 中间输出
│   └── media/                        # 媒体文件
│
└── 其他
    ├── docker/                       # Docker 容器配置
    ├── mycuda/                       # 自定义 CUDA 扩展
    ├── __pycache__/                  # Python 缓存
    └── .venv/                        # Python 虚拟环境
```

---

## 快速开始

### 环境配置

```bash
# 创建或激活 conda 环境
conda activate bundlesdf

# 或首次创建环境（参考 setup 说明）
conda create -n bundlesdf python=3.9
```

### 核心功能使用

#### 1. 点云重建与追踪

```bash
# 基础用法（使用默认配置）
python bundlesdf.py --video_path data/video.mp4 --output results/

# 自定义配置
python bundlesdf.py --config config.yml --output results/ --visualize
```

#### 2. 点云质量评估

评估文件夹包含多个评估工具，核心是 `evaluate_point_cloud.py`：

```bash
# 基础评估（自动配准 + 评估）
python evaluation/evaluate_point_cloud.py \
    --pred results/mesh_cleaned.obj \
    --gt data/gt.ply \
    --out evaluation_output

# 高级用法（指定配准方法）
python evaluation/evaluate_point_cloud.py \
    --pred results/mesh_cleaned.obj \
    --gt data/gt.ply \
    --out evaluation_output \
    --coarse fpfh_ransac \
    --fine icp_p2plane \
    --voxel_size 0.005

# 可视化评估结果
python evaluation/plot_metrics.py \
    --metrics evaluation_output/metrics.json \
    --output evaluation_output/figures/
```

#### 3. 网格和点云转换

```bash
# 单个文件转换
python tools_utilities/mesh_to_pointcloud.py \
    --input mesh.obj \
    --output pointcloud.ply \
    --num_points 1000000

# 批量转换目录
python tools_utilities/mesh_to_pointcloud.py \
    --input_dir meshes/ \
    --output_dir pointclouds/ \
    --num_points 1000000
```

#### 4. 数据集基准测试

```bash
# HO3D 数据集评估
python run_ho3d.py --config config_ho3d.yml --output results/

# 基准测试
python benchmark_ho3d.py --video_dir data/ho3d/ --out_dir results/
```

---

## 关键工具说明

### evaluation/ 文件夹

**用途**：点云评估、配准与比较

| 脚本 | 功能 | 使用场景 |
|------|------|---------|
| `evaluate_point_cloud.py` | 核心评估工具，支持多种配准和评估指标 | 评估重建质量 |
| `plot_metrics.py` | 生成论文质量的曲线和直方图 | 论文图表生成 |
| `compare_schemes.py` | 对比不同重建方案 | 方案选择与优化 |
| `refine_and_evaluate.py` | 点云细化后评估 | 迭代优化 |
| `diagnose_clouds.py` | 诊断两个点云是否同一物体 | 质量诊断 |

### tools_utilities/ 文件夹

**用途**：通用工具和辅助脚本

| 脚本 | 功能 | 使用场景 |
|------|------|---------|
| `mesh_to_pointcloud.py` | 网格转点云采样 | 预处理网格数据 |
| `segment_images.py` | 图像分割和掩膜提取 | 数据预处理 |
| `generate_pose_from_csv.py` | 从 CSV 生成姿态数据 | 数据格式转换 |
| `deep_diagnose.py` | 深度点云诊断与分析 | 调试与诊断 |
| `scheme_*.py` | 各类优化方案实现 | 算法研究与开发 |

---

## 重要文件说明

### 配置文件

- **config.yml**：主配置文件
  - NERF 训练参数
  - 点云处理参数
  - 数据路径配置

### 核心依赖

| 库 | 用途 |
|----|------|
| PyTorch + CUDA | 深度学习计算加速 |
| Open3D | 点云处理和配准 |
| BundleTrack | 物体追踪与捆绑调整 |
| Kaolin | 3D 深度学习操作 |
| PyTorch3D | 3D 数据和操作 |
| OpenCV | 图像处理 |
| PCL | 点云库 |

---

## 评估指标详解

系统使用以下指标评估重建质量：

### 1. 倒角距离 (Chamfer Distance)
- **含义**：两点云的双向平均距离
- **范围**：0 ~ ∞（越小越好）
- **评价**：< 5mm 优秀，5-10mm 良好，> 20mm 差

### 2. 精确率 (Precision)
- **含义**：预测点中距真值 < 阈值的比例
- **范围**：0 ~ 1（越高越好）
- **评价**：> 0.95 优秀，0.9-0.95 良好，< 0.8 差

### 3. 召回率 (Recall)
- **含义**：真值点中距预测 < 阈值的比例
- **范围**：0 ~ 1（越高越好）
- **评价**：> 0.95 优秀，0.9-0.95 良好，< 0.8 差

### 4. F1 分数
- **含义**：精确率和召回率的调和平均
- **范围**：0 ~ 1（越高越好）
- **评价**：> 0.95 优秀，0.9-0.95 良好，< 0.8 差

---

## 输出说明

### 重建结果 (results/)

```
results/
├── [scene_name]/
│   ├── mesh_raw.obj                 # 原始网格
│   ├── mesh_cleaned.obj             # 清理后的网格
│   ├── pointcloud.ply               # 点云
│   ├── ob_in_cam/*.txt              # 逐帧姿态文件
│   └── visualization/               # 可视化结果
```

### 评估输出 (evaluation_output/)

```
evaluation_output/
├── metrics.json                     # 所有评估指标（JSON格式）
├── evaluation_report.txt            # 详细评估报告
├── metrics_curves.png               # 评估曲线图
├── error_heatmap.ply                # 误差热力图点云
├── overlay_red_green.ply            # 预测+真值叠加可视化
└── precision_recall.png             # P-R 曲线
```

---

## 常见工作流

### 工作流 1：完整的重建与评估

```bash
# 1. 运行重建
python bundlesdf.py --video_path data/scene.mp4 --output results/

# 2. 网格转点云（如需要）
python tools_utilities/mesh_to_pointcloud.py \
    --input results/mesh_cleaned.obj \
    --output results/pointcloud.ply

# 3. 评估质量
python evaluation/evaluate_point_cloud.py \
    --pred results/pointcloud.ply \
    --gt data/gt.ply \
    --out eval_results

# 4. 生成论文图表
python evaluation/plot_metrics.py \
    --metrics eval_results/metrics.json \
    --output eval_results/figures
```

### 工作流 2：方案对比与优化

```bash
# 对比不同的重建方案
python evaluation/compare_schemes.py \
    --pred_dir results/ \
    --gt data/gt.ply \
    --output comparison_report.txt
```

### 工作流 3：问题诊断

```bash
# 诊断重建质量问题
python evaluation/diagnose_clouds.py \
    --pred results/pointcloud.ply \
    --gt data/gt.ply
```

---

## 文件改组说明

为了提高项目可维护性，已进行以下整理：

✅ **删除的文件**
- 所有说明文档（.md）已删除，统一为本 README
- 重复的文档和临时文件已清理

✅ **新建的文件夹**
- `evaluation/`：集中所有点云评估和对比脚本
- `tools_utilities/`：集中所有工具和辅助脚本

✅ **保留的核心脚本**
- 主程序和配置文件保留在根目录，便于快速访问

---

## 许可证

Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

详见 [LICENSE.txt](LICENSE.txt)

---

## 技术栈

- **深度学习框架**：PyTorch + CUDA
- **3D 处理**：Open3D, Kaolin, PyTorch3D, PCL
- **计算机视觉**：OpenCV, LoFTR
- **物体追踪**：BundleTrack

---

## 修改日志

- **2026-05-20**：完成项目文件整理
  - 创建 `evaluation/` 文件夹，集中点云评估脚本
  - 创建 `tools_utilities/` 文件夹，集中工具脚本
  - 删除冗余说明文档
  - 编写统一 README

---

## 联系与支持

如有问题或建议，请参考各脚本中的详细注释和使用说明。

---

**最后更新**：2026-05-20
