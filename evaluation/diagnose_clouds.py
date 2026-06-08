#!/usr/bin/env python3
"""
自动诊断点云评估问题的脚本
"""
import open3d as o3d
import numpy as np
from scipy.spatial import cKDTree
import sys

def diagnose_clouds(pred_path, gt_path):
    """诊断两个点云的问题"""
    
    print("=" * 70)
    print("点云诊断工具")
    print("=" * 70)
    
    # 加载点云
    try:
        pcd_pred = o3d.io.read_point_cloud(pred_path)
        pcd_gt = o3d.io.read_point_cloud(gt_path)
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return
    
    pts_pred = np.asarray(pcd_pred.points)
    pts_gt = np.asarray(pcd_gt.points)
    
    # 计算统计信息
    pred_min, pred_max = pts_pred.min(axis=0), pts_pred.max(axis=0)
    gt_min, gt_max = pts_gt.min(axis=0), pts_gt.max(axis=0)
    
    pred_scale = np.linalg.norm(pred_max - pred_min)
    gt_scale = np.linalg.norm(gt_max - gt_min)
    
    print(f"\n📊 预测点云 (PRED):")
    print(f"   点数: {len(pts_pred)}")
    print(f"   范围: {pred_min} → {pred_max}")
    print(f"   对角线: {pred_scale:.4f}")
    print(f"   中心: {pts_pred.mean(axis=0)}")
    
    print(f"\n📊 真值点云 (GT):")
    print(f"   点数: {len(pts_gt)}")
    print(f"   范围: {gt_min} → {gt_max}")
    print(f"   对角线: {gt_scale:.4f}")
    print(f"   中心: {pts_gt.mean(axis=0)}")
    
    # 最近邻分析（缩放前）
    tree_gt = cKDTree(pts_gt)
    dists_pred_to_gt, _ = tree_gt.query(pts_pred)
    
    tree_pred = cKDTree(pts_pred)
    dists_gt_to_pred, _ = tree_pred.query(pts_gt)
    
    print(f"\n📏 缩放前的距离分析:")
    print(f"   Pred → GT: min={dists_pred_to_gt.min():.2f}, mean={dists_pred_to_gt.mean():.2f}, max={dists_pred_to_gt.max():.2f}")
    print(f"   GT → Pred: min={dists_gt_to_pred.min():.2f}, mean={dists_gt_to_pred.mean():.2f}, max={dists_gt_to_pred.max():.2f}")
    
    # 尺度分析
    scale_ratio = gt_scale / pred_scale
    print(f"\n🔍 尺度分析:")
    print(f"   尺度比例 (GT/Pred): {scale_ratio:.2f}x")
    
    # 推荐的 SC_FACTOR
    print(f"\n✅ 推荐的缩放参数:")
    print(f"   SC_FACTOR = {scale_ratio:.4f}")
    print(f"   (这会将 Pred 放大约 {scale_ratio:.1f} 倍来匹配 GT 的尺度)")
    
    # 测试缩放后的效果
    print(f"\n🧪 测试缩放后的效果...")
    pts_pred_scaled = pts_pred * scale_ratio
    
    tree_gt = cKDTree(pts_gt)
    dists_scaled_to_gt, _ = tree_gt.query(pts_pred_scaled)
    
    print(f"   缩放后 Pred → GT: min={dists_scaled_to_gt.min():.2f}, mean={dists_scaled_to_gt.mean():.2f}, max={dists_scaled_to_gt.max():.2f}")
    
    # 位置分析
    center_offset = np.linalg.norm(pts_pred_scaled.mean(axis=0) - pts_gt.mean(axis=0))
    print(f"\n📍 位置分析:")
    print(f"   缩放后的中心偏移: {center_offset:.2f}")
    print(f"   (注册算法会尝试对齐这个偏移)")
    
    # 建议
    print(f"\n💡 建议:")
    print(f"   1. 在 evaluate_point_cloud.py 中设置:")
    print(f"      SC_FACTOR = {scale_ratio:.4f}")
    print(f"   2. 然后运行评估")
    print(f"   3. 检查结果中的 Chamfer Distance 是否在 mm 级别")
    
    print(f"\n" + "=" * 70)

if __name__ == "__main__":
    pred_path = "/home/ywl/3dcv/paper/xiaorong/del_sam/huojian/final/nerf/naive_fusion.ply"
    gt_path = "/home/ywl/3dcv/paper/pointcloudcompare/gt/huojiangt.ply"
    
    diagnose_clouds(pred_path, gt_path)
