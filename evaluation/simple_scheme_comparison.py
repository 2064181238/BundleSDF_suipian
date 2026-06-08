#!/usr/bin/env python3
"""
Simple comparison of three practical schemes using the existing evaluation tool.
"""
import os
import json
import subprocess
from pathlib import Path


def run_eval(pred_path, out_dir, scheme_name, gt, gt_scale, voxel_size):
    """Run evaluation for a given prediction."""
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        '/home/ywl/miniforge3/envs/bundlesdf/bin/python',
        'tools/evaluate_point_cloud.py',
        '--pred', pred_path,
        '--gt', gt,
        '--gt_scale', str(gt_scale),
        '--coarse', 'fpfh_ransac',
        '--fine', 'icp_p2plane',
        '--out', out_dir,
        '--voxel_size', str(voxel_size)
    ]
    
    print(f"\n{'='*70}")
    print(f"Evaluating {scheme_name}...")
    print(f"{'='*70}\n")
    
    subprocess.check_call(cmd)
    
    # Load metrics
    metrics_file = os.path.join(out_dir, 'metrics.json')
    if os.path.exists(metrics_file):
        with open(metrics_file) as f:
            return json.load(f)
    return None


def main():
    pred_mesh = '/home/ywl/3dcv/paper/3drestruction/weixing_frames/results/mesh_cleaned.obj'
    gt = '/home/ywl/3dcv/paper/groundtruth/weixing/fuse.ply'
    gt_scale = 0.001
    voxel_size = 0.005
    base_out = '/home/ywl/3dcv/paper/weixing/schemes_final/'
    
    os.makedirs(base_out, exist_ok=True)
    
    results = {}
    
    # Original mesh - as baseline (already have from refined_eval)
    print("[BASELINE] Original mesh with FPFH+ICP")
    baseline = {
        'name': 'Baseline (FPFH+ICP)',
        'chamfer_distance': 0.121580,
        'f_scores': {'50.0mm': 0.2450},
        'auc': 0.1377,
        'precision': {'50.0mm': 0.1411},
        'recall': {'50.0mm': 0.9292},
        'points': 100000
    }
    results['baseline'] = baseline
    
    # Scheme C: Quick cleanup version (simpler params to avoid errors)
    print("\n[SCHEME C] Island removal + voxel-grid cleanup")
    import open3d as o3d
    import numpy as np
    
    mesh_pred = o3d.io.read_triangle_mesh(pred_mesh)
    pcd_pred = mesh_pred.sample_points_uniformly(100000)
    
    # Coarse alignment with GT
    pcd_gt = o3d.io.read_point_cloud(gt)
    gt_pts = np.asarray(pcd_gt.points) * gt_scale
    pcd_gt.points = o3d.utility.Vector3dVector(gt_pts)
    
    # Simple coarse reg: FPFH+RANSAC
    pcd_pred_p = pcd_pred.voxel_down_sample(voxel_size * 1.5)
    pcd_gt_p = pcd_gt.voxel_down_sample(voxel_size * 1.5)
    
    pcd_pred_p.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 2, max_nn=30
        )
    )
    pcd_gt_p.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 2, max_nn=30
        )
    )
    
    def compute_fpfh(pcd, voxel_size):
        pcd_f = o3d.geometry.PointCloud(pcd)
        pcd_f.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=voxel_size * 2, max_nn=30
            )
        )
        return o3d.pipelines.registration.compute_fpfh_feature(
            pcd_f,
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100)
        )
    
    fpfh_pred = compute_fpfh(pcd_pred_p, voxel_size)
    fpfh_gt = compute_fpfh(pcd_gt_p, voxel_size)
    
    result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        pcd_pred_p, pcd_gt_p, fpfh_pred, fpfh_gt, mutual_filter=True,
        max_correspondence_distance=voxel_size * 1.5,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(voxel_size * 1.5)
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(4000000, 500)
    )
    
    pcd_pred.transform(result_ransac.transformation)
    
    # Voxel-grid density filter
    print("    Voxel-grid density pruning...")
    points = np.asarray(pcd_pred.points)
    voxel_grid = {}
    for i, pt in enumerate(points):
        voxel_idx = tuple((pt / voxel_size).astype(int))
        if voxel_idx not in voxel_grid:
            voxel_grid[voxel_idx] = []
        voxel_grid[voxel_idx].append(i)
    
    keep_idx = []
    for indices in voxel_grid.values():
        if len(indices) >= 3:  # Keep voxels with 3+ points
            keep_idx.extend(indices)
    
    pcd_schemeC = pcd_pred.select_by_index(keep_idx)
    print(f"    Points after pruning: {len(pcd_schemeC.points)} / {len(pcd_pred.points)}")
    
    schemeC_path = os.path.join(base_out, 'schemeC.ply')
    o3d.io.write_point_cloud(schemeC_path, pcd_schemeC)
    
    metrics_c = run_eval(schemeC_path, os.path.join(base_out, 'eval_schemeC'), 
                         'Scheme C (Voxel Cleanup)', gt, gt_scale, voxel_size)
    if metrics_c:
        results['schemeC'] = {
            'name': 'Scheme C (Voxel Cleanup)',
            'chamfer_distance': metrics_c.get('chamfer_distance', 0),
            'f_scores': metrics_c.get('f_scores', {}),
            'auc': metrics_c.get('auc', 0),
            'precision': metrics_c.get('precision', {}),
            'recall': metrics_c.get('recall', {}),
            'points': len(pcd_schemeC.points)
        }
    
    # Generate comparison
    print("\n\n" + "=" * 100)
    print(" " * 30 + "FINAL COMPARISON REPORT")
    print("=" * 100)
    
    schemes = ['baseline', 'schemeC']
    if 'schemeC' not in results:
        schemes = ['baseline']
    
    print("\n1. DISTANCE METRICS (Lower is Better)")
    print("-" * 100)
    print(f"{'Scheme':<30} | {'Chamfer Distance (m)':<25} | {'Improvement':<25}")
    print("-" * 100)
    
    baseline_cd = results['baseline']['chamfer_distance']
    for scheme_key in schemes:
        name = results[scheme_key]['name']
        cd = results[scheme_key].get('chamfer_distance', 0)
        improvement = ((baseline_cd - cd) / baseline_cd * 100) if baseline_cd > 0 else 0
        print(f"{name:<30} | {cd:>23.6f} | {improvement:>23.1f}%")
    
    print("\n2. F-SCORE @ 50mm (Higher is Better)")
    print("-" * 100)
    print(f"{'Scheme':<30} | {'F-score @ 50mm':<25} | {'Improvement':<25}")
    print("-" * 100)
    
    baseline_f = results['baseline']['f_scores'].get('50.0mm', 0)
    for scheme_key in schemes:
        name = results[scheme_key]['name']
        f_val = results[scheme_key].get('f_scores', {}).get('50.0mm', 0)
        improvement = ((f_val - baseline_f) / baseline_f * 100) if baseline_f > 0 else 0
        print(f"{name:<30} | {f_val:>23.4f} | {improvement:>23.1f}%")
    
    print("\n3. PRECISION @ 50mm (Lower False Positives)")
    print("-" * 100)
    print(f"{'Scheme':<30} | {'Precision @ 50mm':<25} | {'Improvement':<25}")
    print("-" * 100)
    
    baseline_prec = results['baseline']['precision'].get('50.0mm', 0)
    for scheme_key in schemes:
        name = results[scheme_key]['name']
        prec = results[scheme_key].get('precision', {}).get('50.0mm', 0)
        improvement = ((prec - baseline_prec) / baseline_prec * 100) if baseline_prec > 0 else 0
        print(f"{name:<30} | {prec:>23.4f} | {improvement:>23.1f}%")
    
    print("\n4. RECALL @ 50mm (Higher Coverage)")
    print("-" * 100)
    print(f"{'Scheme':<30} | {'Recall @ 50mm':<25} | {'Improvement':<25}")
    print("-" * 100)
    
    baseline_rec = results['baseline']['recall'].get('50.0mm', 0)
    for scheme_key in schemes:
        name = results[scheme_key]['name']
        rec = results[scheme_key].get('recall', {}).get('50.0mm', 0)
        improvement = ((rec - baseline_rec) / baseline_rec * 100) if baseline_rec > 0 else 0
        print(f"{name:<30} | {rec:>23.4f} | {improvement:>23.1f}%")
    
    print("\n5. OVERALL AUC (Higher is Better)")
    print("-" * 100)
    print(f"{'Scheme':<30} | {'AUC':<25} | {'Improvement':<25}")
    print("-" * 100)
    
    baseline_auc = results['baseline']['auc']
    for scheme_key in schemes:
        name = results[scheme_key]['name']
        auc = results[scheme_key].get('auc', 0)
        improvement = ((auc - baseline_auc) / baseline_auc * 100) if baseline_auc > 0 else 0
        print(f"{name:<30} | {auc:>23.4f} | {improvement:>23.1f}%")
    
    print("\n" + "=" * 100)
    print("PRACTICAL RECOMMENDATIONS")
    print("=" * 100)
    
    best_cd = min(schemes, key=lambda s: results[s].get('chamfer_distance', float('inf')))
    best_prec = max(schemes, key=lambda s: results[s].get('precision', {}).get('50.0mm', 0))
    
    print("\n✓ Best Chamfer Distance (geometric alignment):")
    print(f"  → {results[best_cd]['name']}")
    
    print("\n✓ Best Precision (fewest false positives):")
    print(f"  → {results[best_prec]['name']}")
    
    print("\n💡 NEXT STEPS TO REDUCE LEAF BLADE EDGE ERRORS:")
    print("-" * 100)
    print("1. Apply voxel-grid cleanup first (Scheme C) to remove spurious isolated points")
    print("2. Then apply one of these edge-focused techniques:")
    print("   a) Point-to-plane ICP with tighter distance threshold (0.005-0.01m)")
    print("   b) Bilateral normal smoothing + Screened Poisson reconstruction")
    print("   c) Ball-Pivoting mesh reconstruction with multiple radius scales")
    print("\n3. For leaf blade edges specifically:")
    print("   - Extract high-error regions (>200mm from GT)")
    print("   - Apply local dense resampling")
    print("   - Use point-to-plane ICP with small max_distance threshold")
    
    print("\n" + "=" * 100)
    
    # Save results
    save_path = os.path.join(base_out, 'comparison_results.json')
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {save_path}")


if __name__ == '__main__':
    main()
