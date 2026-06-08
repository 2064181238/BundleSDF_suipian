#!/usr/bin/env python3
"""
Scheme A: Bilateral normal smoothing + Screened Poisson reconstruction
This preserves sharp edges while reducing noise in the normal field.
"""
import argparse
import os
import subprocess
import numpy as np
import open3d as o3d


def bilateral_smooth_normals(pcd, radius=0.02, sigma_s=0.1, sigma_r=0.1, iterations=3):
    """Apply bilateral smoothing to point cloud normals to preserve edges."""
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    
    if len(normals) == 0:
        return pcd
    
    # Build KDTree
    kdtree = o3d.geometry.KDTreeFlann(pcd)
    smoothed_normals = normals.copy()
    
    for it in range(iterations):
        for i in range(len(points)):
            _, idx, _ = kdtree.search_radius_vector_3d(points[i], radius)
            if len(idx) < 2:
                continue
            
            neighbor_normals = normals[idx]
            neighbor_points = points[idx]
            
            # Bilateral filter weights
            spatial_dists = np.linalg.norm(neighbor_points - points[i], axis=1)
            normal_dists = np.arccos(np.clip(np.dot(neighbor_normals, normals[i]), -1, 1))
            
            spatial_weights = np.exp(-(spatial_dists ** 2) / (2 * sigma_s ** 2))
            normal_weights = np.exp(-(normal_dists ** 2) / (2 * sigma_r ** 2))
            weights = spatial_weights * normal_weights
            weights /= weights.sum()
            
            smoothed_normals[i] = (neighbor_normals * weights[:, None]).sum(axis=0)
            smoothed_normals[i] /= np.linalg.norm(smoothed_normals[i])
    
    pcd.normals = o3d.utility.Vector3dVector(smoothed_normals)
    return pcd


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
    print("SCHEME A: Bilateral Normal Smoothing + Screened Poisson")
    print("=" * 70)
    
    # Load and preprocess
    print("\n[1] Loading mesh...")
    mesh = o3d.io.read_triangle_mesh(args.pred)
    pcd = mesh.sample_points_uniformly(100000)
    print(f"    Sampled {len(pcd.points)} points")
    
    print("[2] Voxel downsampling...")
    pcd = pcd.voxel_down_sample(args.voxel_size * 1.5)
    print(f"    After downsampling: {len(pcd.points)} points")
    
    print("[3] Estimating normals...")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=args.voxel_size * 2, max_nn=30
        )
    )
    
    print("[4] Applying bilateral normal smoothing...")
    pcd = bilateral_smooth_normals(pcd, radius=0.02, sigma_s=0.1, sigma_r=0.15, iterations=2)
    
    print("[5] Reconstructing mesh with Screened Poisson (depth=10)...")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=args.voxel_size * 2, max_nn=30
        )
    )
    pcd.orient_normals_consistent_tangent_plane(100)
    
    mesh_recon, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=10, width=0, scale=1.1, linear_fit=False
    )
    
    # Remove low-density vertices
    vertices_to_keep = densities > np.percentile(densities, 5)
    mesh_recon.remove_vertices_by_mask(~vertices_to_keep)
    mesh_recon.remove_degenerate_triangles()
    mesh_recon.remove_duplicated_triangles()
    
    print("[6] Sampling refined point cloud from reconstructed mesh...")
    pcd_refined = mesh_recon.sample_points_uniformly(100000)
    
    refined_path = os.path.join(args.out, 'pred_schemeA.ply')
    o3d.io.write_point_cloud(refined_path, pcd_refined)
    print(f"    Saved to {refined_path}")
    
    # Evaluate
    print("\n[7] Running evaluation...")
    eval_out = os.path.join(args.out, 'eval_schemeA')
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
    print("SCHEME A RESULTS")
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
