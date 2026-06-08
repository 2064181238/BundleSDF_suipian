#!/usr/bin/env python3
"""
快速测试脚本 - 展示如何使用改进后的点云评估脚本
"""

import subprocess
import sys

def test_evaluation():
    """
    运行点云评估的示例命令
    """
    
    print("=" * 70)
    print("点云评估脚本使用指南")
    print("=" * 70)
    print()
    
    # 示例 1: 基础评估
    print("📝 示例 1: 基础评估（只用 ICP）")
    print("-" * 70)
    cmd1 = """
python tools/evaluate_point_cloud.py \\
    --pred results/box/mesh_cleaned.obj \\
    --gt data/box/gt.ply \\
    --out evaluation_output_box
"""
    print(cmd1)
    print()
    
    # 示例 2: 完整管道
    print("📝 示例 2: 完整管道（FPFH+RANSAC 粗配准 + ICP 微调）")
    print("-" * 70)
    cmd2 = """
python tools/evaluate_point_cloud.py \\
    --pred results/weixing/mesh_cleaned.obj \\
    --gt data/weixing/gt.ply \\
    --coarse fpfh_ransac \\
    --fine icp_p2plane \\
    --voxel_size 0.005 \\
    --out evaluation_output_weixing
"""
    print(cmd2)
    print()
    
    # 示例 3: 带缩放和平移
    print("📝 示例 3: 处理归一化网格（需要缩放和平移）")
    print("-" * 70)
    cmd3 = """
python tools/evaluate_point_cloud.py \\
    --pred results/suipian/mesh_normalized.obj \\
    --gt data/suipian/gt.ply \\
    --sc_factor 0.5 \\
    --translation "0.1,0.2,0.3" \\
    --coarse fpfh_ransac \\
    --fine icp_p2plane \\
    --out evaluation_output_suipian
"""
    print(cmd3)
    print()
    
    # 示例 4: 自定义 F-score 阈值
    print("📝 示例 4: 自定义 F-score 评估阈值")
    print("-" * 70)
    cmd4 = """
python tools/evaluate_point_cloud.py \\
    --pred results/box/mesh_cleaned.obj \\
    --gt data/box/gt.ply \\
    --coarse fpfh_ransac \\
    --fine icp_p2plane \\
    --fscore_thresholds 0.001 0.002 0.005 0.01 0.02 0.05 0.1 \\
    --out evaluation_output_detailed
"""
    print(cmd4)
    print()
    
    print("=" * 70)
    print("📊 输出文件说明")
    print("=" * 70)
    print("""
evaluation_output_xxx/ 目录包含：

1. metrics.json
   - 所有定量指标的 JSON 格式存储
   - 可用于后续数据处理和绘图

2. evaluation_report.txt
   - 详细的人类可读报告
   - 包含所有指标的解释和建议

3. error_heatmap.ply
   - 错误热力图点云
   - 颜色表示每个点的误差大小
   - 蓝色 = 误差小，红色 = 误差大

4. overlay_red_green.ply
   - 预测（红）+ 真值（绿）的叠加点云
   - 用于定性检查对齐质量

5. source_aligned.ply
   - 配准后的预测点云
   
6. target.ply
   - 真值点云

7. transform.txt
   - 配准变换矩阵 (4x4)
""")
    
    print("\n" + "=" * 70)
    print("✅ 关键指标说明")
    print("=" * 70)
    print("""
【距离指标】(越小越好)
  • Chamfer Distance (CD): 平均双向最近邻距离
  • Hausdorff Distance: 最坏情况下的最大距离
  • RMSE: 均方根误差
  • Mean/Median/Std: 误差的统计特征

【精度指标】(越高越好，范围 0-1)
  • Precision @threshold
    定义: 预测点中有多少%到真值距离 < threshold
    含义: 低 = 预测有多余点（假阳性）
    
  • Recall @threshold
    定义: 真值点中有多少%到预测距离 < threshold
    含义: 低 = 预测缺少点（假阴性）
    
  • F-score @threshold
    定义: Precision 和 Recall 的调和平均
    含义: 综合精度指标，0-1，越接近1越好

例如: Precision=0.95 表示 95% 的预测点都在真值附近
     Recall=0.92 表示 92% 的真值点都被预测覆盖
     F-score=0.935 表示综合精度很高
""")
    
    print("\n" + "=" * 70)
    print("🎯 选择合适的评估参数")
    print("=" * 70)
    print("""
1. 体素大小 (--voxel_size)
   - 关键参数，影响速度和精度
   - 值越小，越精确但越慢
   - 推荐: 0.001 ~ 0.01 m (1 ~ 10 mm)
   - 选择: 取决于你关心的最小细节

2. 粗配准方法 (--coarse)
   - fpfh_ransac: 最常用，鲁棒性好
   - fgr: Fast Global Registration，更快
   - teaserpp: 超强鲁棒性但需要额外安装
   - none: 跳过粗配准（适合已基本对齐的情况）

3. 微调方法 (--fine)
   - icp_p2plane: 推荐，考虑表面法线
   - icp_p2p: 简单的点到点
   - pytorch3d_icp: GPU 加速，大规模点云

4. F-score 阈值 (--fscore_thresholds)
   - 根据应用需求选择
   - 对象识别: 0.01~0.05 m (1-5 cm)
   - 精密制造: 0.001~0.005 m (1-5 mm)
   - 医学成像: 0.0001~0.001 m (0.1-1 mm)
""")
    
    print("\n" + "=" * 70)
    print("💡 论文中使用的最佳实践")
    print("=" * 70)
    print("""
1. 定性对比
   • 展示 3 个视角（俯视、侧视、前视）
   • 用不同颜色区分 GT 和预测（绿=GT, 红=预测）
   • 使用 overlay_red_green.ply

2. 定量指标表
   • 必须有: CD, Hausdorff, Precision@threshold, Recall@threshold, F-score
   • 与至少 2 个基准方法对比
   • 报告 Mean ± Std

3. 误差热力图
   • 用 error_heatmap.ply 多角度展示
   • 配置色条范围（例: 0-20mm）
   • 展示 2-3 个不同视角

4. 曲线对比
   • 绘制累积误差分布曲线（CDF）
   • 绘制 Precision-Recall 曲线
   • 对比拟议方法 vs 基准方法

见 PAPER_VISUALIZATION_GUIDE.md 获得详细的论文插图指南
""")

if __name__ == "__main__":
    test_evaluation()
