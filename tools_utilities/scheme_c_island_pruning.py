#!/usr/bin/env python3
"""
Scheme C: Remove small islands and low-density points, then voxel-based pruning
This improves precision by eliminating false positive spurious points.
"""
import argparse
import os
import subprocess
import numpy as np
import open3d as o3d


def remove_small_clusters(pcd, radius=0.02, min_points=50):
    """Remove small isolated clusters (islands) from point cloud."""
    print(f"    Removing clusters with < {min_points} points within {radius}m...")
    
    labels = np.array(pcd.cluster_dbscan(eps=radius, min_points=min_points))
    
    # Count clusters
    unique_labels = set(labels)
    print(f"    Found {len(unique_labels)} clusters")
    
    # Keep only points in large clusters
    large_cluster_labels = [label for label in unique_labels if label != -1]
    
    if len(large_cluster_labels) == 0:
        return pcd
    
    mask = np.isin(labels, large_cluster_labels)
    pcd_filtered = pcd.select_by_index(np.where(mask)[0])
    
    print(f"    Kept {len(pcd_filtered.points)} / {len(pcd.points)} points")
    return pcd_filtered


def density_based_pruning(pcd, radius=0.01, min_neighbor_density=5):
    """Remove low-density points (potential noise)."""
    print(f"    Pruning points with < {min_neighbor_density} neighbors in {radius}m radius...")
    
    points = np.asarray(pcd.points)
    kdtree = o3d.geometry.KDTreeFlann(pcd)
    
    # For each point, count neighbors
    densities = []
    for i, point in enumerate(points):
        _, idx, _ = kdtree.search_radius_vector_3d(point, radius)
        densities.append(len(idx))
    
    densities = np.array(densities)
    mask = densities >= min_neighbor_density
    
    pcd_filtered = pcd.select_by_index(np.where(mask)[0])
    print(f"    Kept {len(pcd_filtered.points)} / {len(pcd.points)} points")
    return pcd_filtered


def voxel_grid_pruning(pcd, voxel_size=0.005, points_per_voxel=3):
    """Keep only voxels with sufficient point density."""
    print(f"    Voxel-based pruning: keep voxels with >= {points_per_voxel} points...")
    
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    
    # Create voxel grid
    voxel_grid = {}
    for i, pt in enumerate(points):
        voxel_idx = tuple((pt / voxel_size).astype(int))
        if voxel_idx not in voxel_grid:
            voxel_grid[voxel_idx] = []
        voxel_grid[voxel_idx].append(i)
    
    # Keep only voxels with enough points
    keep_idx = []
    for indices in voxel_grid.values():
        if len(indices) >= points_per_voxel:
            keep_idx.extend(indices)
    
    pcd_filtered = pcd.select_by_index(keep_idx)
    print(f"    Kept {len(pcd_filtered.points)} / {len(pcd.points)} points")
    return pcd_filtered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', required=True)
    parser.add_argument('--gt', required=True)
    parser.add_argument('--gt_scale', type=float, default=1.0)
    parser.add_argument('--voxel_size', type=float, default=0.005)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    
    os.makedirs(args.out, exist_ok=True)
    
    print("=" * 70)
    print("SCHEME C: Remove Islands + Density-based Pruning")
    print("=" * 70)
    
    # Load and initial alignment
    print("\n[1] Loading and aligning...")
    mesh_pred = o3d.io.read_triangle_mesh(args.pred)
    pcd_pred = mesh_pred.sample_points_uniformly(100000)
    pcd_gt = o3d.io.read_point_cloud(args.gt)
    
    # Scale GT
    gt_pts = np.asarray(pcd_gt.points) * args.gt_scale
    pcd_gt.points = o3d.utility.Vector3dVector(gt_pts)
    
    # Preprocess for coarse registration
    print("[2] Preprocessing for coarse registration...")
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
    
    # Coarse registration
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
    
    # Apply pruning operations
    print("[4] Removing small clusters...")
    pcd_pred = remove_small_clusters(pcd_pred, radius=0.02, min_points=100)
    
    print("[5] Density-based pruning...")
    pcd_pred = density_based_pruning(pcd_pred, radius=0.01, min_neighbor_density=5)
    
    print("[6] Voxel-grid pruning...")
    pcd_pred = voxel_grid_pruning(pcd_pred, voxel_size=args.voxel_size, points_per_voxel=3)
    
    refined_path = os.path.join(args.out, 'pred_schemeC.ply')
    o3d.io.write_point_cloud(refined_path, pcd_pred)
    print(f"\n[7] Saved pruned cloud to {refined_path}")
    
    # Evaluate
    print("\n[8] Running evaluation...")
    eval_out = os.path.join(args.out, 'eval_schemeC')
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
    if not os.path.exists(metrics_file):
        print(f"[!] Metrics file not found: {metrics_file}")
        return
    
    with open(metrics_file) as f:
        metrics = json.load(f)
    
    cd = metrics.get('chamfer_distance', 'N/A')
    f_scores = metrics.get('f_scores', {})
    auc = metrics.get('auc', 'N/A')
    precision = metrics.get('precision', {})
    recall = metrics.get('recall', {})
    
    print("\n" + "=" * 70)
    print("SCHEME C RESULTS")
    print("=" * 70)
    if isinstance(cd, (int, float)):
        print(f"Chamfer Distance: {cd:.6f}")
    f_val = f_scores.get('50.0mm', 0)
    print(f"F-score @ 50mm: {f_val:.4f}")
    if isinstance(auc, (int, float)):
        print(f"AUC: {auc:.4f}")
    prec_val = precision.get('50.0mm', 0)
    print(f"Precision @ 50mm: {prec_val:.4f}")
    rec_val = recall.get('50.0mm', 0)
    print(f"Recall @ 50mm: {rec_val:.4f}")
    print("=" * 70)


if __name__ == '__main__':
    main()
