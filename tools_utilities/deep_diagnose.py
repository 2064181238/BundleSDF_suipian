#!/usr/bin/env python3
"""
深度诊断两个点云是否真的是同一个物体
"""
import open3d as o3d
import numpy as np
from scipy.spatial import cKDTree

pred_path = "/home/ywl/3dcv/paper/xiaorong/del_sam/huojian/final/nerf/naive_fusion.ply"
gt_path = "/home/ywl/3dcv/paper/pointcloudcompare/gt/huojiangt.ply"

pcd_pred = o3d.io.read_point_cloud(pred_path)
pcd_gt = o3d.io.read_point_cloud(gt_path)

pts_pred = np.asarray(pcd_pred.points)
pts_gt = np.asarray(pcd_gt.points)

print("=" * 70)
print("深度诊断")
print("=" * 70)

print(f"\n📊 PRED 点云:")
print(f"  点数: {len(pts_pred)}")
print(f"  坐标范围 X: [{pts_pred[:, 0].min():.2f}, {pts_pred[:, 0].max():.2f}]")
print(f"  坐标范围 Y: [{pts_pred[:, 1].min():.2f}, {pts_pred[:, 1].max():.2f}]")
print(f"  坐标范围 Z: [{pts_pred[:, 2].min():.2f}, {pts_pred[:, 2].max():.2f}]")

print(f"\n📊 GT 点云:")
print(f"  点数: {len(pts_gt)}")
print(f"  坐标范围 X: [{pts_gt[:, 0].min():.2f}, {pts_gt[:, 0].max():.2f}]")
print(f"  坐标范围 Y: [{pts_gt[:, 1].min():.2f}, {pts_gt[:, 1].max():.2f}]")
print(f"  坐标范围 Z: [{pts_gt[:, 2].min():.2f}, {pts_gt[:, 2].max():.2f}]")

# 缩放 pred
scale_ratio = np.linalg.norm(pts_gt.max(axis=0) - pts_gt.min(axis=0)) / np.linalg.norm(pts_pred.max(axis=0) - pts_pred.min(axis=0))
pts_pred_scaled = pts_pred * scale_ratio

print(f"\n🔍 缩放后的 PRED (×{scale_ratio:.1f}):")
print(f"  坐标范围 X: [{pts_pred_scaled[:, 0].min():.2f}, {pts_pred_scaled[:, 0].max():.2f}]")
print(f"  坐标范围 Y: [{pts_pred_scaled[:, 1].min():.2f}, {pts_pred_scaled[:, 1].max():.2f}]")
print(f"  坐标范围 Z: [{pts_pred_scaled[:, 2].min():.2f}, {pts_pred_scaled[:, 2].max():.2f}]")

print(f"\n❓ 关键问题:")
print(f"  1. PRED 和 GT 的坐标轴是否对齐？")
print(f"     PRED 中心近似于原点 [0, 0, 0]")
print(f"     GT 的中心是 [{pts_gt.mean(axis=0)[0]:.1f}, {pts_gt.mean(axis=0)[1]:.1f}, {pts_gt.mean(axis=0)[2]:.1f}]")
print(f"     缩放后 PRED 中心仍然是原点，GT 中心未变")
print(f"\n  2. 两个点云是否真的是同一个物体？")
print(f"     检查方法：可视化对齐效果或检查物体几何特性")

print(f"\n🔧 可能的解决方案:")
print(f"  1. 检查 GT 数据是否包含需要从 world 坐标中提取的特定区域")
print(f"  2. 手动对齐：GT 可能需要先进行 crop 或 transform")
print(f"  3. 检查坐标系定义：PRED 是 object-centric，GT 可能是 world-centric")

# 尝试中心对齐后看距离
print(f"\n🧪 尝试：中心对齐后的距离")
pred_center = pts_pred_scaled.mean(axis=0)
gt_center = pts_gt.mean(axis=0)
pts_pred_centered = pts_pred_scaled - pred_center + gt_center

tree_gt = cKDTree(pts_gt)
dists, _ = tree_gt.query(pts_pred_centered)
print(f"  中心对齐后的距离: min={dists.min():.2f}, mean={dists.mean():.2f}, max={dists.max():.2f}")

print("\n" + "=" * 70)
