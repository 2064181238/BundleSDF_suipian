#!/usr/bin/env python3
"""
Scheme B: Extract high-error regions from error heatmap, do local resampling + local ICP
This focuses refinement where needed most (leaf blade edges).
"""
import argparse
import os
import subprocess
import numpy as np
import open3d as o3d


def extract_high_error_region(error_heatmap_ply, threshold_percentile=85):
    """Load error heatmap and extract high-error point indices."""
    pcd_error = o3d.io.read_point_cloud(error_heatmap_ply)
    colors = np.asarray(pcd_error.colors) if pcd_error.has_colors() else None
    
    if colors is None:
        print("[!] No color information in error heatmap")
        return None
    
    # Assume red channel encodes error magnitude (0-1 range)
    error_vals = colors[:, 0]
    threshold = np.percentile(error_vals, threshold_percentile)
    high_error_idx = np.where(error_vals > threshold)[0]
    
    print(f"    Found {len(high_error_idx)} points in high-error region (>{threshold:.3f})")
    return high_error_idx, threshold


def local_icp_refinement(source, target, high_error_idx, source_full, voxel_size):
    """Refine alignment using local ICP in high-error regions."""
    print("[5] Performing local ICP in high-error regions...")
    
    # Extract local region from source
    src_pts = np.asarray(source.points)
    if len(high_error_idx) > 0:
        local_center = src_pts[high_error_idx].mean(axis=0)
        search_radius = 0.05  # 5cm local region
        
        # Find points within search radius
        pcd_temp = o3d.geometry.PointCloud()
        pcd_temp.points = source.points
        distances = np.linalg.norm(src_pts - local_center, axis=1)
        local_idx = np.where(distances < search_radius)[0]
        
        if len(local_idx) > 100:
            # Do tight local ICP
            local_source = source.select_by_index(local_idx)
            
            # Find corresponding region in target
            tgt_pts = np.asarray(target.points)
            tgt_distances = np.linalg.norm(tgt_pts - local_center, axis=1)
            local_tgt_idx = np.where(tgt_distances < search_radius)[0]
            
            if len(local_tgt_idx) > 50:
                local_target = target.select_by_index(local_tgt_idx)
                local_target.estimate_normals(
                    search_param=o3d.geometry.KDTreeSearchParamHybrid(
                        radius=voxel_size * 2, max_nn=30
                    )
                )
                
                # Tight local ICP
                icp_res = o3d.pipelines.registration.registration_icp(
                    local_source, local_target, voxel_size * 2, np.eye(4),
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
                )
                
                print(f"    Local ICP fitness: {icp_res.fitness:.4f}, RMSE: {icp_res.inlier_rmse:.6f}")
                source_full.transform(icp_res.transformation)
    
    return source_full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', required=True)
    parser.add_argument('--gt', required=True)
    parser.add_argument('--gt_scale', type=float, default=1.0)
    parser.add_argument('--voxel_size', type=float, default=0.005)
    parser.add_argument('--out', required=True)
    parser.add_argument('--error_heatmap', required=True)
    args = parser.parse_args()
    
    os.makedirs(args.out, exist_ok=True)
    
    print("=" * 70)
    print("SCHEME B: Extract High-Error Regions + Local ICP Refinement")
    print("=" * 70)
    
    # Load geometries
    print("\n[1] Loading data...")
    mesh_pred = o3d.io.read_triangle_mesh(args.pred)
    pcd_pred = mesh_pred.sample_points_uniformly(100000)
    pcd_gt = o3d.io.read_point_cloud(args.gt)
    
    # Scale GT
    gt_pts = np.asarray(pcd_gt.points) * args.gt_scale
    pcd_gt.points = o3d.utility.Vector3dVector(gt_pts)
    
    # Preprocess
    print("[2] Preprocessing...")
    pcd_pred_p = pcd_pred.voxel_down_sample(args.voxel_size * 1.5)
    pcd_gt_p = pcd_gt.voxel_down_sample(args.voxel_size * 1.5)
    
    pcd_pred_p.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=args.voxel_size * 2, max_nn=30
        )
    )
    pcd_gt_p.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=args.voxel_size * 2, max_nn=30
        )
    )
    
    # Coarse alignment (FPFH+RANSAC)
    print("[3] Coarse registration (FPFH+RANSAC)...")
    def compute_fpfh(pcd, voxel_size):
        pcd_fpfh = o3d.geometry.PointCloud(pcd)
        pcd_fpfh.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=voxel_size * 2, max_nn=30
            )
        )
        return o3d.pipelines.registration.compute_fpfh_feature(
            pcd_fpfh,
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100)
        )
    
    fpfh_pred = compute_fpfh(pcd_pred_p, args.voxel_size)
    fpfh_gt = compute_fpfh(pcd_gt_p, args.voxel_size)
    
    result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        pcd_pred_p, pcd_gt_p, fpfh_pred, fpfh_gt, mutual_filter=True,
        max_correspondence_distance=args.voxel_size * 1.5,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(args.voxel_size * 1.5)
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(4000000, 500)
    )
    
    pcd_pred.transform(result_ransac.transformation)
    pcd_pred_p.transform(result_ransac.transformation)
    
    # Extract high-error region
    print("[4] Extracting high-error regions from error heatmap...")
    if os.path.exists(args.error_heatmap):
        high_error_result = extract_high_error_region(args.error_heatmap, threshold_percentile=85)
        if high_error_result:
            high_error_idx, _ = high_error_result
            pcd_pred = local_icp_refinement(pcd_pred_p, pcd_gt_p, high_error_idx, pcd_pred, args.voxel_size)
    else:
        print("    [!] Error heatmap not found, skipping local refinement")
    
    refined_path = os.path.join(args.out, 'pred_schemeB.ply')
    o3d.io.write_point_cloud(refined_path, pcd_pred)
    print(f"[6] Saved refined cloud to {refined_path}")
    
    # Evaluate
    print("\n[7] Running evaluation...")
    eval_out = os.path.join(args.out, 'eval_schemeB')
    os.makedirs(eval_out, exist_ok=True)
    
    cmd = [
        '/home/ywl/miniforge3/envs/bundlesdf/bin/python', 'tools/evaluate_point_cloud.py',
        '--pred', refined_path,
        '--gt', args.gt,
        '--gt_scale', str(args.gt_scale),
        '--coarse', 'none',
        '--fine', 'none',
        '--out', eval_out,
        '--voxel_size', str(args.voxel_size)
    ]
    subprocess.check_call(cmd)
    
    # Extract metrics
    import json
    metrics_file = os.path.join(eval_out, 'metrics.json')
    with open(metrics_file) as f:
        metrics = json.load(f)
    
    print("\n" + "=" * 70)
    print("SCHEME B RESULTS")
    print("=" * 70)
    print(f"Chamfer Distance: {metrics['chamfer_distance']:.6f}")
    print(f"F-score @ 50mm: {metrics['f_scores'].get('50.0mm', 0):.4f}")
    print(f"AUC: {metrics['auc']:.4f}")
    print(f"Precision @ 50mm: {metrics['precision'].get('50.0mm', 0):.4f}")
    print(f"Recall @ 50mm: {metrics['recall'].get('50.0mm', 0):.4f}")
    print("=" * 70)


if __name__ == '__main__':
    main()
