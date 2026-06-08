#!/usr/bin/env python3
"""
论文质量的点云评估可视化生成工具

用途: 从 evaluation_output 中的 metrics.json 生成高质量的论文图表
- 累积误差分布曲线 (CDF)
- Precision-Recall 曲线
- F-score 随阈值变化的曲线
- 误差分布直方图
"""

import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib import rcParams
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available. Install with: pip install matplotlib")


def setup_plotting_style():
    """设置论文质量的绘图风格"""
    if not HAS_MATPLOTLIB:
        return
    
    # 使用 Times New Roman 以符合论文要求
    rcParams['font.size'] = 11
    rcParams['font.family'] = 'sans-serif'
    rcParams['axes.labelsize'] = 12
    rcParams['axes.titlesize'] = 13
    rcParams['xtick.labelsize'] = 10
    rcParams['ytick.labelsize'] = 10
    rcParams['legend.fontsize'] = 10
    rcParams['figure.titlesize'] = 14
    
    # 网格设置
    rcParams['axes.grid'] = True
    rcParams['grid.alpha'] = 0.3
    rcParams['grid.linestyle'] = '--'
    
    # 线条设置
    rcParams['lines.linewidth'] = 2
    rcParams['lines.markersize'] = 6


def load_metrics(json_path: str) -> Dict:
    """从 metrics.json 加载指标"""
    with open(json_path, 'r') as f:
        return json.load(f)


def extract_fscore_metrics(metrics: Dict) -> tuple:
    """
    从 metrics 中提取 F-score、Precision、Recall 数据
    返回: (thresholds, precisions, recalls, fscores)
    """
    thresholds = []
    precisions = []
    recalls = []
    fscores = []
    
    for key in sorted(metrics.keys()):
        if key.startswith('precision@'):
            th = float(key.replace('precision@', ''))
            thresholds.append(th)
            precisions.append(metrics[key])
            recalls.append(metrics[f'recall@{th}'])
            fscores.append(metrics[f'fscore@{th}'])
    
    return np.array(thresholds), np.array(precisions), np.array(recalls), np.array(fscores)


def plot_fscore_curves(metrics: Dict, output_path: str, methods_data: List = None):
    """
    绘制 F-score、Precision、Recall 随阈值变化的曲线
    
    Args:
        metrics: 单个方法的 metrics dict 或多个方法的列表
        output_path: 输出图片路径
        methods_data: 若为 None，则 metrics 必须是单个方法的 dict
                     若不为 None，则为 (name, metrics_dict) 元组列表
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 是否比较多个方法
    if methods_data is None:
        methods_data = [("Method", metrics)]
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # 绘制 Precision/Recall/F-score
    for idx, (method_name, mets) in enumerate(methods_data):
        thresholds, precisions, recalls, fscores = extract_fscore_metrics(mets)
        
        color = colors[idx % len(colors)]
        
        ax1.plot(thresholds * 1000, fscores, 'o-', label=f'{method_name} (F-score)',
                color=color, linewidth=2, markersize=5, alpha=0.8)
        ax1.plot(thresholds * 1000, precisions, 's--', label=f'{method_name} (Precision)',
                color=color, linewidth=1.5, markersize=4, alpha=0.6)
        ax1.plot(thresholds * 1000, recalls, '^--', label=f'{method_name} (Recall)',
                color=color, linewidth=1.5, markersize=4, alpha=0.6)
    
    ax1.set_xlabel('Distance Threshold (mm)', fontsize=12)
    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_title('F-score, Precision, and Recall vs Threshold', fontsize=13)
    ax1.legend(loc='best', fontsize=9, ncol=1)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])
    
    # 绘制 Precision-Recall 曲线
    for idx, (method_name, mets) in enumerate(methods_data):
        thresholds, precisions, recalls, fscores = extract_fscore_metrics(mets)
        
        color = colors[idx % len(colors)]
        ax2.plot(recalls, precisions, 'o-', label=method_name,
                color=color, linewidth=2, markersize=6, alpha=0.8)
    
    ax2.set_xlabel('Recall', fontsize=12)
    ax2.set_ylabel('Precision', fontsize=12)
    ax2.set_title('Precision-Recall Curve', fontsize=13)
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 1.05])
    ax2.set_ylim([0, 1.05])
    ax2.set_aspect('equal')
    
    # 添加理想点
    ax2.plot([1], [1], 'r*', markersize=15, label='Ideal (1,1)', zorder=10)
    ax2.legend(loc='best', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to: {output_path}")
    plt.close()


def plot_error_distribution(error_values: np.ndarray, output_path: str, 
                            methods_data: List = None, bins: int = 50):
    """
    绘制误差分布直方图和 CDF
    
    Args:
        error_values: 单个方法的误差数组或多个方法的列表
        output_path: 输出图片路径
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # 绘制直方图
    if isinstance(error_values, np.ndarray):
        errors = [("Method", error_values)]
    else:
        errors = methods_data if methods_data else error_values
    
    for idx, (name, errs) in enumerate(errors):
        errs_mm = np.array(errs) * 1000 if np.max(errs) < 1 else np.array(errs)
        ax1.hist(errs_mm, bins=bins, alpha=0.6, label=name, 
                color=colors[idx % len(colors)], edgecolor='black', linewidth=0.5)
    
    ax1.set_xlabel('Point-to-Point Error (mm)', fontsize=12)
    ax1.set_ylabel('Number of Points', fontsize=12)
    ax1.set_title('Error Distribution Histogram', fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 绘制 CDF (累积分布函数)
    for idx, (name, errs) in enumerate(errors):
        errs_sorted = np.sort(np.array(errs))
        errs_mm = errs_sorted * 1000 if np.max(errs_sorted) < 1 else errs_sorted
        cdf = np.arange(1, len(errs_mm) + 1) / len(errs_mm)
        
        ax2.plot(errs_mm, cdf * 100, 'o-', label=name, linewidth=2,
                markersize=4, color=colors[idx % len(colors)], alpha=0.8)
    
    ax2.set_xlabel('Point-to-Point Error (mm)', fontsize=12)
    ax2.set_ylabel('Cumulative Accuracy (%)', fontsize=12)
    ax2.set_title('Cumulative Error Distribution Function (CDF)', fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to: {output_path}")
    plt.close()


def plot_distance_metrics(metrics: Dict, output_path: str, methods_data: List = None):
    """
    绘制距离指标对比柱状图 (Chamfer, Hausdorff, RMSE, etc.)
    """
    if not HAS_MATPLOTLIB:
        print("matplotlib not available")
        return
    
    if methods_data is None:
        methods_data = [("Method", metrics)]
    
    metric_names = ['cd_symmetric', 'hausdorff_symmetric', 'rmse', 'mean_error', 'median_error']
    display_names = ['Chamfer Dist.', 'Hausdorff Dist.', 'RMSE', 'Mean Error', 'Median Error']
    
    method_names = []
    metric_values = {name: [] for name in metric_names}
    
    for method_name, mets in methods_data:
        method_names.append(method_name)
        for metric in metric_names:
            val = mets.get(metric, np.nan)
            # 转换为 mm
            val_mm = val * 1000 if val < 1 else val
            metric_values[metric].append(val_mm)
    
    # 绘制
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(method_names))
    width = 0.15
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for idx, (metric, display) in enumerate(zip(metric_names, display_names)):
        offset = (idx - 2) * width
        values = metric_values[metric]
        ax.bar(x + offset, values, width, label=display, alpha=0.8, color=colors[idx])
    
    ax.set_xlabel('Method', fontsize=12)
    ax.set_ylabel('Distance (mm)', fontsize=12)
    ax.set_title('Distance Metrics Comparison', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(method_names, fontsize=11)
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to: {output_path}")
    plt.close()


def generate_all_plots(metrics_dir: str, output_dir: str = None):
    """
    从 evaluation_output 目录生成所有标准论文图表
    """
    metrics_path = Path(metrics_dir)
    if metrics_path.is_file():
        metrics_root = metrics_path.parent
    else:
        metrics_path = metrics_path / "metrics.json"
        metrics_root = metrics_path.parent

    if output_dir is None:
        output_dir = str(metrics_root)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if not metrics_path.exists():
        print(f"Error: metrics.json not found at {metrics_path}")
        return
    
    metrics = load_metrics(str(metrics_path))
    
    setup_plotting_style()
    
    print("\nGenerating paper-quality plots...")
    print("=" * 60)
    
    # 生成 F-score 曲线
    plot_fscore_curves(
        metrics,
        str(Path(output_dir) / "fscore_curves.pdf")
    )
    plot_fscore_curves(
        metrics,
        str(Path(output_dir) / "fscore_curves.png")
    )
    
    # 生成距离指标对比
    plot_distance_metrics(
        metrics,
        str(Path(output_dir) / "distance_metrics.pdf")
    )
    plot_distance_metrics(
        metrics,
        str(Path(output_dir) / "distance_metrics.png")
    )
    
    print("=" * 60)
    print("✓ All plots generated successfully!")
    print(f"\nOutput directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate paper-quality visualization plots from evaluation metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate all standard plots
  python tools/plot_metrics.py evaluation_output_box
  
  # Specify custom output directory
  python tools/plot_metrics.py evaluation_output_box --output plots/

  # Generate single plot type
  python tools/plot_metrics.py evaluation_output_box --plot fscore_only
        """
    )
    
    parser.add_argument("metrics_dir", type=str,
                       help="Directory containing metrics.json from evaluate_point_cloud.py")
    parser.add_argument("--output", type=str, default=None,
                       help="Output directory for plots (default: same as metrics_dir)")
    
    args = parser.parse_args()
    
    generate_all_plots(args.metrics_dir, args.output)


if __name__ == "__main__":
    main()
