#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Point Cloud Registration & Error Evaluation Tool for BundleSDF
===============================================================
Compare reconstructed point cloud/mesh against ground truth using various
point cloud registration methods and evaluation metrics.

Usage:
    conda run -n bundlesdf python tools/evaluate_point_cloud.py \\
        --pred results/box/mesh_cleaned.obj \\
        --gt data/box/gt.ply \\
        --out evaluation_output \\
        --coarse fpfh_ransac \\
        --fine icp_p2plane \\
        --voxel_size 0.005

Supported Inputs:
    - Point clouds: .ply, .pcd
    - Meshes: .obj, .stl, .ply (auto-sampled to point cloud)

Supported Coarse Registration Methods:
    - fpfh_ransac     : FPFH features + RANSAC (Open3D)
    - fgr             : Fast Global Registration (Open3D)
    - teaserpp        : TEASER++ (fast robust global registration, optional)
    - cpd             : Coherent Point Drift (optional, pycpd)
    - none            : Skip coarse registration

Supported Fine Registration Methods:
    - icp_p2p         : ICP Point-to-Point (Open3D)
    - icp_p2plane     : ICP Point-to-Plane (Open3D)
    - icp_gicp        : Generalized ICP (Open3D)
    - icp_colored     : Colored ICP (Open3D, requires colors)
    - pytorch3d_icp   : PyTorch3D Iterative Closest Point
    - none            : Skip fine registration

Evaluation Metrics:
    - Chamfer Distance (bidirectional mean)
    - Hausdorff Distance (directed & bidirectional)
    - Earth Mover's Distance (EMD, optimal transport)
    - F-score (@ multiple thresholds)
    - Point-to-point RMSE, Mean, Median, Std, Max error
    - Precision & Recall (@ threshold)
    - AUC of cumulative error curve

Environment:
    Requires the bundlesdf conda environment (or equivalent with open3d,
    pytorch3d, trimesh, numpy, scipy, scikit-learn).

    Optional packages for advanced methods:
    - pip install teaserpp-python    (for TEASER++)
    - pip install pycpd              (for CPD)
"""

import os
import sys
import argparse
import json
import time
import warnings
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import trimesh

# Open3D
import open3d as o3d

# Plotting (optional)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    warnings.warn("matplotlib not available. Curve/figure export will be disabled.")

# PyTorch & PyTorch3D
try:
    import torch
    from pytorch3d.structures import Pointclouds
    from pytorch3d.ops import iterative_closest_point
    from pytorch3d.loss import chamfer_distance as pytorch3d_chamfer
    HAS_PYTORCH3D = True
except ImportError:
    HAS_PYTORCH3D = False
    warnings.warn("PyTorch3D not available. Some features will be disabled.")
def auto_compute_sc_factor(pred_path: str, gt_path: str):
    """Estimate recommended `--sc_factor` and return diagnostics.

    Returns (sc_factor, pred_diag, gt_diag) where sc_factor = pred_diag / gt_diag
    (this matches the code's use of `source_pcd.scale(1.0 / sc_factor)`).
    Returns None on failure.
    """
    try:
        # Use load_geometry to support meshes (obj/stl/off) via surface sampling
        p_pred = load_geometry(pred_path, sample_points=50000)
        p_gt = load_geometry(gt_path, sample_points=50000)
    except Exception:
        return None

    pts_pred = np.asarray(p_pred.points)
    pts_gt = np.asarray(p_gt.points)
    if pts_pred.size == 0 or pts_gt.size == 0:
        return None

    pred_diag = float(np.linalg.norm(pts_pred.max(axis=0) - pts_pred.min(axis=0)))
    gt_diag = float(np.linalg.norm(pts_gt.max(axis=0) - pts_gt.min(axis=0)))
    if gt_diag == 0 or pred_diag == 0:
        return None

    sc = float(pred_diag / gt_diag)
    return sc, pred_diag, gt_diag


def suggest_fscore_thresholds(gt_diag: float):
    """Suggest reasonable F-score thresholds (in meters) given gt diagonal.

    Scales the default tiny thresholds to the scene/object size so they are
    meaningful for large-scale scans.
    """
    base = [0.001, 0.005, 0.01, 0.02, 0.05]
    return [float(b * gt_diag) for b in base]

# SciPy for EMD and KDTree
try:
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    warnings.warn("SciPy not fully available. EMD metric will be disabled.")

# Optional: TEASER++
try:
    import teaserpp_python
    HAS_TEASER = True
except ImportError:
    HAS_TEASER = False

# Optional: CPD
try:
    import pycpd
    HAS_CPD = True
except ImportError:
    HAS_CPD = False


def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def setup_paper_plot_style() -> None:
    """Configure a clean, publication-friendly matplotlib style."""
    if not HAS_MATPLOTLIB:
        return

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "grid.linestyle": "--",
        "lines.linewidth": 2.0,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save_figure(fig, output_base: str) -> None:
    """Save a figure as both PNG and PDF for paper use."""
    fig.savefig(f"{output_base}.png")
    fig.savefig(f"{output_base}.pdf")
    plt.close(fig)


def compute_nearest_neighbor_distances(
    pts_pred: np.ndarray,
    pts_gt: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute nearest-neighbor distances in both directions."""
    tree_gt = cKDTree(pts_gt)
    tree_pred = cKDTree(pts_pred)
    dists_pred_to_gt, _ = tree_gt.query(pts_pred, k=1, workers=-1)
    dists_gt_to_pred, _ = tree_pred.query(pts_gt, k=1, workers=-1)
    return dists_pred_to_gt, dists_gt_to_pred


def compute_curve_metrics_from_distances(
    dists_pred_to_gt: np.ndarray,
    dists_gt_to_pred: np.ndarray,
    thresholds: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute precision, recall and F-score curves for a threshold sweep."""
    precision = np.array([(dists_pred_to_gt < th).mean() for th in thresholds], dtype=np.float64)
    recall = np.array([(dists_gt_to_pred < th).mean() for th in thresholds], dtype=np.float64)
    fscore = np.zeros_like(precision)
    valid = (precision + recall) > 0
    fscore[valid] = 2.0 * precision[valid] * recall[valid] / (precision[valid] + recall[valid])
    return {
        "thresholds": thresholds.astype(np.float64),
        "precision": precision,
        "recall": recall,
        "fscore": fscore,
    }


def generate_paper_figures(
    output_dir: str,
    pts_pred: np.ndarray,
    pts_gt: np.ndarray,
    dists_pred_to_gt: np.ndarray,
    dists_gt_to_pred: np.ndarray,
    metrics: Dict[str, float],
    thresholds: List[float],
    auc_max_error: float,
) -> None:
    """Generate publication-style summary figures for point cloud evaluation."""
    if not HAS_MATPLOTLIB:
        print("  Skipping figure export because matplotlib is unavailable.")
        return

    setup_paper_plot_style()
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    dist_thresholds = np.asarray(sorted(set(float(x) for x in thresholds)), dtype=np.float64)
    max_curve_error = max(
        float(auc_max_error),
        float(np.percentile(np.concatenate([dists_pred_to_gt, dists_gt_to_pred]), 99) * 1.1),
        float(dist_thresholds.max() if len(dist_thresholds) else 0.05),
    )
    curve_thresholds = np.unique(np.concatenate([
        np.linspace(0.0, max_curve_error, 160),
        dist_thresholds,
    ]))
    curve_metrics = compute_curve_metrics_from_distances(
        dists_pred_to_gt,
        dists_gt_to_pred,
        curve_thresholds,
    )

    thresholds_mm = curve_metrics["thresholds"] * 1000.0
    precision = curve_metrics["precision"]
    recall = curve_metrics["recall"]
    fscore = curve_metrics["fscore"]

    palette = {
        "precision": "#1f77b4",
        "recall": "#ff7f0e",
        "fscore": "#2ca02c",
        "hist": "#4c78a8",
        "cdf": "#d62728",
        "aux": "#7f7f7f",
    }

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(thresholds_mm, fscore, color=palette["fscore"], label="F-score")
    ax.plot(thresholds_mm, precision, color=palette["precision"], linestyle="--", alpha=0.9, label="Precision")
    ax.plot(thresholds_mm, recall, color=palette["recall"], linestyle="--", alpha=0.9, label="Recall")
    for th in dist_thresholds * 1000.0:
        ax.axvline(th, color=palette["aux"], linestyle=":", linewidth=0.9, alpha=0.45)
    ax.set_xlabel("Threshold (mm)")
    ax.set_ylabel("Score")
    ax.set_xlim(0, max(thresholds_mm.max(), 1.0))
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision / Recall / F-score vs. Threshold")
    ax.legend(frameon=False, loc="lower right")
    save_figure(fig, os.path.join(figures_dir, "fscore_curve"))

    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    scatter = ax.scatter(recall, precision, c=thresholds_mm, cmap="viridis", s=18, linewidths=0)
    ax.plot(recall, precision, color="#222222", alpha=0.7, linewidth=1.6)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-Recall Curve")
    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Threshold (mm)")
    save_figure(fig, os.path.join(figures_dir, "precision_recall_curve"))

    pred_errors_mm = dists_pred_to_gt * 1000.0
    gt_errors_mm = dists_gt_to_pred * 1000.0
    combined_errors = np.concatenate([pred_errors_mm, gt_errors_mm])
    hist_max = np.percentile(combined_errors, 99.5)
    hist_bins = np.linspace(0, max(hist_max, 1.0), 60)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    axes[0].hist(pred_errors_mm, bins=hist_bins, density=True, color=palette["hist"], alpha=0.85)
    axes[0].axvline(np.median(pred_errors_mm), color=palette["aux"], linestyle="--", linewidth=1.2, label="Median")
    axes[0].axvline(np.percentile(pred_errors_mm, 95), color=palette["cdf"], linestyle=":", linewidth=1.6, label="95th pct.")
    axes[0].set_xlabel("Pred → GT error (mm)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Error Histogram")
    axes[0].legend(frameon=False)

    sorted_errors = np.sort(pred_errors_mm)
    cdf = np.arange(1, len(sorted_errors) + 1, dtype=np.float64) / max(len(sorted_errors), 1)
    axes[1].plot(sorted_errors, cdf, color=palette["cdf"], linewidth=2.0)
    axes[1].axvline(np.percentile(pred_errors_mm, 95), color=palette["aux"], linestyle="--", linewidth=1.1, label="95th pct.")
    axes[1].axhline(0.95, color=palette["aux"], linestyle=":", linewidth=1.1)
    axes[1].set_xlabel("Pred → GT error (mm)")
    axes[1].set_ylabel("Cumulative ratio")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Cumulative Error Distribution")
    axes[1].legend(frameon=False, loc="lower right")
    save_figure(fig, os.path.join(figures_dir, "error_distribution"))

    fig = plt.figure(figsize=(11.0, 8.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.28, wspace=0.22)

    ax1 = fig.add_subplot(grid[0, 0])
    ax1.plot(thresholds_mm, fscore, color=palette["fscore"], label="F-score")
    ax1.plot(thresholds_mm, precision, color=palette["precision"], linestyle="--", label="Precision")
    ax1.plot(thresholds_mm, recall, color=palette["recall"], linestyle="--", label="Recall")
    ax1.set_xlabel("Threshold (mm)")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.02)
    ax1.set_title("Threshold Sweep")
    ax1.legend(frameon=False, loc="lower right")

    ax2 = fig.add_subplot(grid[0, 1])
    ax2.scatter(recall, precision, c=thresholds_mm, cmap="viridis", s=16, linewidths=0)
    ax2.plot(recall, precision, color="#222222", alpha=0.65, linewidth=1.5)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_xlim(0, 1.02)
    ax2.set_ylim(0, 1.02)
    ax2.set_title("PR Curve")

    ax3 = fig.add_subplot(grid[1, 0])
    ax3.plot(sorted_errors, cdf, color=palette["cdf"], linewidth=2.0)
    ax3.set_xlabel("Pred → GT error (mm)")
    ax3.set_ylabel("Cumulative ratio")
    ax3.set_ylim(0, 1.02)
    ax3.set_title("Error CDF")

    ax4 = fig.add_subplot(grid[1, 1])
    ax4.axis("off")
    summary_lines = [
        "Evaluation Summary",
        "",
        f"CD: {metrics.get('cd_symmetric', 0.0) * 1000:.2f} mm",
        f"Hausdorff: {metrics.get('hausdorff_symmetric', 0.0) * 1000:.2f} mm",
        f"RMSE: {metrics.get('rmse', 0.0) * 1000:.2f} mm",
    ]
    best_idx = int(np.argmax(fscore)) if len(fscore) else 0
    if len(fscore):
        summary_lines.extend([
            f"Best F-score: {fscore[best_idx]:.4f}",
            f"at {thresholds_mm[best_idx]:.1f} mm",
            f"Precision: {precision[best_idx]:.4f}",
            f"Recall: {recall[best_idx]:.4f}",
        ])
    summary_lines.extend([
        "",
        f"AUC: {metrics.get('auc', 0.0):.4f}",
        f"95th error: {np.percentile(pred_errors_mm, 95):.2f} mm",
    ])
    ax4.text(
        0.02,
        0.98,
        "\n".join(summary_lines),
        va="top",
        ha="left",
        fontsize=11,
        family="serif",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f7f7f7", "edgecolor": "#dddddd"},
    )
    save_figure(fig, os.path.join(figures_dir, "paper_summary"))

    curve_data = {
        "thresholds_mm": thresholds_mm.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "fscore": fscore.tolist(),
        "pred_to_gt_error_mm": pred_errors_mm.tolist(),
        "gt_to_pred_error_mm": gt_errors_mm.tolist(),
    }
    with open(os.path.join(figures_dir, "curve_data.json"), "w") as f:
        json.dump(curve_data, f, indent=2)

    print(f"  Paper figures saved to: {figures_dir}")


def load_geometry(path: str, sample_points: int = 100000) -> o3d.geometry.PointCloud:
    """
    Load a geometry file (mesh or point cloud) and return as Open3D PointCloud.
    
    Args:
        path: Path to .ply, .pcd, .obj, .stl file
        sample_points: Number of points to sample if input is a mesh
        
    Returns:
        Open3D PointCloud
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    
    suffix = path.suffix.lower()
    
    if suffix in ['.obj', '.stl', '.off']:
        # Load mesh and sample points
        print(f"Loading mesh: {path}")
        mesh = trimesh.load(str(path), force='mesh')
        if mesh is None or len(mesh.vertices) == 0:
            raise ValueError(f"Failed to load mesh: {path}")
        
        # Sample points from mesh surface
        points, face_indices = trimesh.sample.sample_surface(mesh, sample_points)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        
        # Transfer vertex colors if available
        if mesh.visual.kind == 'vertex' and mesh.visual.vertex_colors is not None:
            colors = mesh.visual.vertex_colors[:, :3] / 255.0
            pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
        elif mesh.visual.kind == 'face' and mesh.visual.face_colors is not None:
            # Sample colors from faces
            face_colors = mesh.visual.face_colors[face_indices, :3] / 255.0
            pcd.colors = o3d.utility.Vector3dVector(face_colors.astype(np.float64))
            
        print(f"  Sampled {len(points)} points from mesh ({len(mesh.vertices)} vertices)")
        
    elif suffix in ['.ply', '.pcd']:
        pcd = o3d.io.read_point_cloud(str(path))
        if pcd.is_empty():
            raise ValueError(f"Failed to load point cloud: {path}")
        print(f"Loaded point cloud: {path} ({len(pcd.points)} points)")
        
    else:
        # Try open3d anyway
        pcd = o3d.io.read_point_cloud(str(path))
        if pcd.is_empty():
            raise ValueError(f"Unsupported or empty file: {path}")
        print(f"Loaded point cloud: {path} ({len(pcd.points)} points)")
    
    return pcd


def preprocess_point_cloud(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
    estimate_normals: bool = True,
    remove_outliers: bool = True,
    normalize: bool = False
) -> o3d.geometry.PointCloud:
    """
    Preprocess point cloud: downsample, estimate normals, remove outliers.
    
    Args:
        pcd: Input point cloud
        voxel_size: Voxel size for downsampling
        estimate_normals: Whether to estimate normals
        remove_outliers: Whether to remove statistical outliers
        normalize: Whether to normalize point cloud to unit sphere
        
    Returns:
        Preprocessed point cloud
    """
    pcd = pcd.voxel_down_sample(voxel_size)
    
    if estimate_normals:
        # Only estimate normals if we have enough points
        if len(pcd.points) >= 100:
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=voxel_size * 2.0, max_nn=30
                )
            )
            # Only orient if we have enough points for tangent plane computation
            if len(pcd.points) >= 100:
                pcd.orient_normals_consistent_tangent_plane(100)
        else:
            print(f"  ⚠️  Warning: Too few points ({len(pcd.points)}) to estimate normals reliably")
    
    if remove_outliers:
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
    
    if normalize:
        pts = np.asarray(pcd.points)
        center = pts.mean(axis=0)
        scale = np.linalg.norm(pts - center, axis=1).max()
        pts = (pts - center) / scale
        pcd.points = o3d.utility.Vector3dVector(pts)
    
    return pcd


def print_geometry_diagnostics(source: o3d.geometry.PointCloud, target: o3d.geometry.PointCloud) -> None:
    """Print a quick sanity check for scale and translation mismatch."""
    src_pts = np.asarray(source.points)
    tgt_pts = np.asarray(target.points)
    if len(src_pts) == 0 or len(tgt_pts) == 0:
        return

    src_min = src_pts.min(axis=0)
    src_max = src_pts.max(axis=0)
    tgt_min = tgt_pts.min(axis=0)
    tgt_max = tgt_pts.max(axis=0)
    src_diag = float(np.linalg.norm(src_max - src_min))
    tgt_diag = float(np.linalg.norm(tgt_max - tgt_min))
    src_center = src_pts.mean(axis=0)
    tgt_center = tgt_pts.mean(axis=0)
    center_dist = float(np.linalg.norm(src_center - tgt_center))

    print("\n  Geometry sanity check:")
    print(f"    Source bbox diag: {src_diag:.6f}")
    print(f"    Target bbox diag: {tgt_diag:.6f}")
    print(f"    Source center:    {src_center}")
    print(f"    Target center:    {tgt_center}")
    print(f"    Center distance:  {center_dist:.6f}")

    if src_diag > 0 and tgt_diag > 0:
        ratio = max(src_diag, tgt_diag) / min(src_diag, tgt_diag)
        if ratio > 10.0:
            print("    ⚠️  Detected a large scale mismatch between source and target.")
            print("       Check whether one cloud is in mm and the other in m, or whether")
            print("       the BundleSDF mesh is still in normalized coordinates.")
        if center_dist > max(src_diag, tgt_diag) * 2.0:
            print("    ⚠️  Large translation offset detected. A coordinate-frame transform")
            print("       is likely required before registration.")


def compute_fpfh_features(pcd: o3d.geometry.PointCloud, voxel_size: float):
    """Compute FPFH features for a point cloud."""
    radius_normal = voxel_size * 2.0
    radius_feature = voxel_size * 5.0
    
    pcd_fpfh = o3d.geometry.PointCloud(pcd)
    pcd_fpfh.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_normal, max_nn=30
        )
    )
    
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_fpfh,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    return fpfh


def register_fpfh_ransac(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float,
    mutual_filter: bool = True
) -> Tuple[np.ndarray, o3d.pipelines.registration.RegistrationResult]:
    """
    Coarse registration using FPFH + RANSAC.
    
    Returns:
        transformation: 4x4 numpy array
        result: Open3D registration result
    """
    print("  Computing FPFH features...")
    source_fpfh = compute_fpfh_features(source, voxel_size)
    target_fpfh = compute_fpfh_features(target, voxel_size)
    
    distance_threshold = voxel_size * 1.5
    
    print("  Running RANSAC...")
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source, target, source_fpfh, target_fpfh, mutual_filter,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3,  # ransac_n
        [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
        ],
        o3d.pipelines.registration.RANSACConvergenceCriteria(4000000, 500)
    )
    
    print(f"  FPFH+RANSAC fitness: {result.fitness:.4f}, inlier RMSE: {result.inlier_rmse:.6f}")
    return result.transformation, result


def register_fgr(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float
) -> Tuple[np.ndarray, o3d.pipelines.registration.RegistrationResult]:
    """
    Coarse registration using Fast Global Registration.
    
    Returns:
        transformation: 4x4 numpy array
        result: Open3D registration result
    """
    print("  Computing FPFH features for FGR...")
    source.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2.0, max_nn=30)
    )
    target.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2.0, max_nn=30)
    )
    
    source_fpfh = compute_fpfh_features(source, voxel_size)
    target_fpfh = compute_fpfh_features(target, voxel_size)
    
    option = o3d.pipelines.registration.FastGlobalRegistrationOption(
        maximum_correspondence_distance=voxel_size * 1.5
    )
    
    print("  Running Fast Global Registration...")
    result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        source, target, source_fpfh, target_fpfh, option
    )
    
    print(f"  FGR fitness: {result.fitness:.4f}, inlier RMSE: {result.inlier_rmse:.6f}")
    return result.transformation, result


def register_teaserpp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float,
    noise_bound: Optional[float] = None
) -> np.ndarray:
    """
    Coarse registration using TEASER++ (optional).
    
    TEASER++ is a fast, certifiably robust solver for point cloud registration
    with extreme outlier rates.
    
    Returns:
        transformation: 4x4 numpy array
    """
    if not HAS_TEASER:
        raise ImportError("TEASER++ not installed. Run: pip install teaserpp-python")
    
    print("  Running TEASER++...")
    
    # Downsample for teaser (too many points is slow)
    source_ds = source.voxel_down_sample(voxel_size)
    target_ds = target.voxel_down_sample(voxel_size)
    
    src_pts = np.asarray(source_ds.points).T  # 3 x N
    tgt_pts = np.asarray(target_ds.points).T
    
    if noise_bound is None:
        noise_bound = voxel_size
    
    # Solve with TEASER++
    solver_params = teaserpp_python.RobustRegistrationSolver.Params()
    solver_params.cbar2 = 1.0
    solver_params.noise_bound = noise_bound
    solver_params.estimate_scaling = False
    solver_params.rotation_estimation_algorithm = teaserpp_python.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    solver_params.rotation_gnc_factor = 1.4
    solver_params.rotation_max_iterations = 100
    solver_params.rotation_cost_threshold = 1e-12
    
    solver = teaserpp_python.RobustRegistrationSolver(solver_params)
    solver.solve(src_pts, tgt_pts)
    
    solution = solver.getSolution()
    R = solution.rotation
    t = solution.translation
    
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    
    print(f"  TEASER++ completed.")
    return T


def register_cpd(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float,
    max_iterations: int = 100
) -> np.ndarray:
    """
    Coarse registration using Coherent Point Drift (optional).
    
    CPD is a probabilistic registration method that is robust to noise and
    outliers, and can handle non-rigid deformations (though here we use rigid).
    
    Returns:
        transformation: 4x4 numpy array
    """
    if not HAS_CPD:
        raise ImportError("pycpd not installed. Run: pip install pycpd")
    
    print("  Running CPD...")
    
    source_ds = source.voxel_down_sample(voxel_size * 2)
    target_ds = target.voxel_down_sample(voxel_size * 2)
    
    src_pts = np.asarray(source_ds.points)
    tgt_pts = np.asarray(target_ds.points)
    
    reg = pycpd.RigidRegistration(X=tgt_pts, Y=src_pts, max_iterations=max_iterations)
    transformed, _ = reg.register()
    
    # Extract transformation from CPD result
    # CPD returns scaled/rotated/translated Y -> compute from correspondences
    from sklearn.decomposition import PCA
    from scipy.spatial.transform import Rotation
    
    # Use SVD to compute optimal rigid transformation
    src_mean = src_pts.mean(axis=0)
    tgt_mean = tgt_pts.mean(axis=0)
    
    src_centered = src_pts - src_mean
    tgt_centered = tgt_pts - tgt_mean
    
    H = src_centered.T @ tgt_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    t = tgt_mean - R @ src_mean
    
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    
    print(f"  CPD completed after {reg.iteration} iterations.")
    return T


def register_pca_align(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
) -> np.ndarray:
    """
    Coarse registration using PCA principal-axis alignment.

    This is a robust fallback when FPFH/RANSAC fails on large-scale or
    low-overlap point clouds. It aligns the principal axes of the two clouds.
    """
    print("  Running PCA alignment (fallback)...")
    src_pts = np.asarray(source.points)
    tgt_pts = np.asarray(target.points)

    # Centroids
    src_c = src_pts.mean(axis=0)
    tgt_c = tgt_pts.mean(axis=0)

    # Centered
    src_centered = src_pts - src_c
    tgt_centered = tgt_pts - tgt_c

    # PCA on each cloud separately
    _, _, Vt_src = np.linalg.svd(src_centered.T)
    _, _, Vt_tgt = np.linalg.svd(tgt_centered.T)

    # Principal axes (columns of Vt.T)
    axes_src = Vt_src.T
    axes_tgt = Vt_tgt.T

    # Align axes: R = axes_tgt @ axes_src.T maps src axes to tgt axes
    R = axes_tgt @ axes_src.T

    # Reflection correction
    if np.linalg.det(R) < 0:
        axes_tgt[:, -1] *= -1
        R = axes_tgt @ axes_src.T

    t = tgt_c - R @ src_c

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    # Try all axis reflections to resolve 180° ambiguity
    best_T = T
    best_error = float('inf')
    src_centered_T = src_centered.T
    for sx in [1, -1]:
        for sy in [1, -1]:
            for sz in [1, -1]:
                R_test = axes_tgt @ np.diag([sx, sy, sz]) @ axes_src.T
                if np.linalg.det(R_test) < 0:
                    continue
                t_test = tgt_c - R_test @ src_c
                src_test = (R_test @ src_centered_T).T + tgt_c
                # Approximate error using random subsample
                idx = np.random.choice(len(src_test), min(1000, len(src_test)), replace=False)
                tree = cKDTree(tgt_pts)
                dists, _ = tree.query(src_test[idx], k=1, workers=-1)
                err = float(dists.mean())
                if err < best_error:
                    best_error = err
                    best_T = np.eye(4)
                    best_T[:3, :3] = R_test
                    best_T[:3, 3] = t_test

    print(f"  PCA alignment completed (approx mean error: {best_error:.4f}m).")
    return best_T


def register_multiscale_icp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    gt_diag: float,
) -> Tuple[np.ndarray, o3d.pipelines.registration.RegistrationResult]:
    """
    Coarse registration using multiscale ICP with large distance thresholds.

    This is designed for large-scale point clouds where FPFH features fail
    because the feature radius is too small relative to the object size.
    """
    print("  Running multiscale coarse ICP...")
    current_trans = np.eye(4)
    # Scale thresholds relative to object diagonal
    distances = [gt_diag * 0.3, gt_diag * 0.1, gt_diag * 0.03]
    max_iters = [50, 30, 20]
    for dist, it in zip(distances, max_iters):
        result = o3d.pipelines.registration.registration_icp(
            source, target, dist, current_trans,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=it))
        current_trans = result.transformation
        print(f"    scale {dist:.1f}m: fitness={result.fitness:.4f}, rmse={result.inlier_rmse:.4f}")
    return result.transformation, result


def register_icp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    init_transform: np.ndarray,
    voxel_size: float,
    icp_method: str = "point-to-point",
    max_iterations: int = 2000
) -> Tuple[np.ndarray, o3d.pipelines.registration.RegistrationResult]:
    """
    Fine registration using ICP variants.
    
    Args:
        source: Source point cloud
        target: Target point cloud
        init_transform: Initial transformation guess
        voxel_size: Voxel size (used to set convergence threshold)
        icp_method: One of "point-to-point", "point-to-plane", "generalized", "colored"
        max_iterations: Max ICP iterations
        
    Returns:
        transformation: Refined 4x4 transformation
        result: Open3D registration result
    """
    distance_threshold = voxel_size * 0.4
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        max_iteration=max_iterations,
        relative_fitness=1e-6,
        relative_rmse=1e-6
    )
    
    if icp_method == "point-to-point":
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()
        result = o3d.pipelines.registration.registration_icp(
            source, target, distance_threshold, init_transform,
            estimation, criteria
        )
    elif icp_method == "point-to-plane":
        # Ensure normals exist on target
        if not target.has_normals():
            target.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=voxel_size * 2.0, max_nn=30
                )
            )
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
        result = o3d.pipelines.registration.registration_icp(
            source, target, distance_threshold, init_transform,
            estimation, criteria
        )
    elif icp_method == "generalized":
        estimation = o3d.pipelines.registration.TransformationEstimationForGeneralizedICP()
        result = o3d.pipelines.registration.registration_generalized_icp(
            source, target, distance_threshold, init_transform,
            estimation, criteria
        )
    elif icp_method == "colored":
        estimation = o3d.pipelines.registration.TransformationEstimationForColoredICP()
        result = o3d.pipelines.registration.registration_colored_icp(
            source, target, voxel_size, init_transform,
            estimation, criteria
        )
    else:
        raise ValueError(f"Unknown ICP method: {icp_method}")
    
    print(f"  ICP ({icp_method}) fitness: {result.fitness:.4f}, inlier RMSE: {result.inlier_rmse:.6f}")
    return result.transformation, result


def register_pytorch3d_icp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    init_transform: np.ndarray,
    max_iterations: int = 100
) -> np.ndarray:
    """
    Fine registration using PyTorch3D's iterative closest point.
    
    PyTorch3D ICP supports differentiable point cloud alignment and can
    leverage GPU acceleration.
    
    Returns:
        transformation: 4x4 numpy array
    """
    if not HAS_PYTORCH3D:
        raise ImportError("PyTorch3D not available.")
    
    print("  Running PyTorch3D ICP...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    src_pts = torch.from_numpy(np.asarray(source.points)).float().unsqueeze(0).to(device)
    tgt_pts = torch.from_numpy(np.asarray(target.points)).float().unsqueeze(0).to(device)
    
    src_cloud = Pointclouds(points=src_pts)
    tgt_cloud = Pointclouds(points=tgt_pts)
    
    # Initial transform as Transform3d
    from pytorch3d.transforms import Transform3d
    init_T = torch.from_numpy(init_transform).float().to(device)
    
    # Note: pytorch3d iterative_closest_point doesn't directly take init transform
    # We apply init transform first, then refine
    src_transformed = src_pts @ init_T[:3, :3].T + init_T[:3, 3]
    src_cloud_init = Pointclouds(points=src_transformed)
    
    result = iterative_closest_point(
        src_cloud_init, tgt_cloud,
        max_iterations=max_iterations,
        relative_rmse_thr=1e-6
    )
    
    # Combine transforms
    RTs = result.RTs
    R = RTs.rotation.squeeze(0)  # 3x3
    T = RTs.translation.squeeze(0)  # 3
    
    refined = np.eye(4)
    refined[:3, :3] = R.cpu().numpy()
    refined[:3, 3] = T.cpu().numpy()
    
    final = refined @ init_T.cpu().numpy()
    
    print(f"  PyTorch3D ICP converged in {result.converged_iteration} iterations.")
    return final


def compute_chamfer_distance(pts_pred: np.ndarray, pts_gt: np.ndarray) -> Dict[str, float]:
    """
    Compute bidirectional Chamfer Distance.
    
    Returns dict with 'cd_forward', 'cd_backward', 'cd_symmetric'.
    """
    dists_pred_to_gt, dists_gt_to_pred = compute_nearest_neighbor_distances(pts_pred, pts_gt)
    
    return {
        "cd_forward": float(dists_gt_to_pred.mean()),
        "cd_backward": float(dists_pred_to_gt.mean()),
        "cd_symmetric": float(0.5 * (dists_pred_to_gt.mean() + dists_gt_to_pred.mean()))
    }


def compute_hausdorff_distance(pts_pred: np.ndarray, pts_gt: np.ndarray) -> Dict[str, float]:
    """
    Compute Hausdorff distance (directed and bidirectional).
    """
    dists_pred_to_gt, dists_gt_to_pred = compute_nearest_neighbor_distances(pts_pred, pts_gt)
    
    return {
        "hausdorff_forward": float(dists_gt_to_pred.max()),
        "hausdorff_backward": float(dists_pred_to_gt.max()),
        "hausdorff_symmetric": float(max(dists_pred_to_gt.max(), dists_gt_to_pred.max()))
    }


def compute_emd(pts_pred: np.ndarray, pts_gt: np.ndarray, max_points: int = 2000) -> float:
    """
    Compute Earth Mover's Distance using optimal transport (Hungarian algorithm).
    
    For large point clouds, we randomly subsample to max_points for efficiency.
    """
    if not HAS_SCIPY:
        return float('nan')
    
    # Subsample if too large
    if len(pts_pred) > max_points:
        idx = np.random.choice(len(pts_pred), max_points, replace=False)
        pts_pred_sub = pts_pred[idx]
    else:
        pts_pred_sub = pts_pred
        
    if len(pts_gt) > max_points:
        idx = np.random.choice(len(pts_gt), max_points, replace=False)
        pts_gt_sub = pts_gt[idx]
    else:
        pts_gt_sub = pts_gt
    
    # Pad to same size
    n = max(len(pts_pred_sub), len(pts_gt_sub))
    pred_padded = np.zeros((n, 3))
    gt_padded = np.zeros((n, 3))
    pred_padded[:len(pts_pred_sub)] = pts_pred_sub
    gt_padded[:len(pts_gt_sub)] = pts_gt_sub
    
    # Compute pairwise distance matrix
    from scipy.spatial.distance import cdist
    cost_matrix = cdist(pred_padded, gt_padded, metric='euclidean')
    
    # Solve assignment problem
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    emd = cost_matrix[row_ind, col_ind].mean()
    
    return float(emd)


def compute_point_errors(pts_pred: np.ndarray, pts_gt: np.ndarray) -> Dict[str, float]:
    """
    Compute point-to-point error statistics (from pred to gt).
    """
    tree_gt = cKDTree(pts_gt)
    dists, _ = tree_gt.query(pts_pred, k=1, workers=-1)
    
    return {
        "rmse": float(np.sqrt(np.mean(dists ** 2))),
        "mean_error": float(dists.mean()),
        "median_error": float(np.median(dists)),
        "std_error": float(dists.std()),
        "max_error": float(dists.max()),
        "min_error": float(dists.min()),
        "q90_error": float(np.percentile(dists, 90)),
        "q95_error": float(np.percentile(dists, 95)),
        "q99_error": float(np.percentile(dists, 99)),
    }


def compute_fscore(
    pts_pred: np.ndarray,
    pts_gt: np.ndarray,
    thresholds: List[float] = None
) -> Dict[str, float]:
    """
    Compute F-score at multiple distance thresholds.
    
    F-score = 2 * (Precision * Recall) / (Precision + Recall)
    
    Metrics Definitions:
    - Precision = % of predicted points within threshold of GT (measures false positives)
    - Recall = % of GT points within threshold of predictions (measures false negatives)
    - F-score = Harmonic mean of Precision and Recall (0-1, higher is better)
    
    Args:
        pts_pred: Predicted point cloud (Nx3)
        pts_gt: Ground truth point cloud (Mx3)
        thresholds: Distance thresholds in meters for evaluation
        
    Returns:
        Dictionary with precision, recall, fscore for each threshold
    """
    if thresholds is None:
        thresholds = [0.001, 0.005, 0.01, 0.02, 0.05]
    
    dists_pred_to_gt, dists_gt_to_pred = compute_nearest_neighbor_distances(pts_pred, pts_gt)
    
    results = {}
    for th in thresholds:
        precision = (dists_pred_to_gt < th).sum() / len(dists_pred_to_gt)
        recall = (dists_gt_to_pred < th).sum() / len(dists_gt_to_pred)
        if precision + recall > 0:
            fscore = 2 * precision * recall / (precision + recall)
        else:
            fscore = 0.0
        results[f"precision@{th}"] = float(precision)
        results[f"recall@{th}"] = float(recall)
        results[f"fscore@{th}"] = float(fscore)
    
    return results


def compute_auc_error(errors: np.ndarray, max_val: float = 0.1) -> float:
    """
    Compute AUC of cumulative error curve.
    Similar to benchmark_ho3d's compute_auc.
    """
    errors = np.sort(np.array(errors))
    n = len(errors)
    if n == 0:
        return 0.0
    prec = np.arange(1, n + 1) / float(n)
    index = np.where(errors < max_val)[0]
    if len(index) == 0:
        return 0.0
    errors = errors[index]
    prec = prec[index]
    
    # Trapezoidal integration
    if hasattr(np, 'trapezoid'):
        auc = np.trapezoid(prec, errors) / max_val
    else:
        auc = np.trapz(prec, errors) / max_val
    return float(auc)


def generate_metrics_report(
    metrics: Dict[str, float],
    pts_pred: np.ndarray,
    pts_gt: np.ndarray,
    output_path: str
) -> None:
    """
    Generate a detailed metrics report with analysis.
    
    Creates a human-readable report including:
    - All computed metrics with interpretations
    - Statistical summaries
    - Recommendations for improvement
    """
    tree_gt = cKDTree(pts_gt)
    dists_pred_to_gt, _ = tree_gt.query(pts_pred, k=1, workers=-1)
    
    report = []
    report.append("=" * 80)
    report.append("POINT CLOUD EVALUATION REPORT")
    report.append("=" * 80)
    report.append("")
    
    report.append("DISTANCE METRICS (Lower is Better)")
    report.append("-" * 80)
    report.append(f"Chamfer Distance (symmetric):    {metrics.get('cd_symmetric', 0):.6f} m ({metrics.get('cd_symmetric', 0)*1000:.2f} mm)")
    report.append(f"Hausdorff Distance (symmetric):  {metrics.get('hausdorff_symmetric', 0):.6f} m ({metrics.get('hausdorff_symmetric', 0)*1000:.2f} mm)")
    report.append(f"Root Mean Square Error (RMSE):   {metrics.get('rmse', 0):.6f} m ({metrics.get('rmse', 0)*1000:.2f} mm)")
    report.append(f"Mean Error:                      {metrics.get('mean_error', 0):.6f} m ({metrics.get('mean_error', 0)*1000:.2f} mm)")
    report.append(f"Median Error:                    {metrics.get('median_error', 0):.6f} m ({metrics.get('median_error', 0)*1000:.2f} mm)")
    report.append(f"Standard Deviation:              {metrics.get('std_error', 0):.6f} m ({metrics.get('std_error', 0)*1000:.2f} mm)")
    report.append(f"Maximum Error:                   {metrics.get('max_error', 0):.6f} m ({metrics.get('max_error', 0)*1000:.2f} mm)")
    if 'emd' in metrics and not np.isnan(metrics['emd']):
        report.append(f"Earth Mover's Distance (EMD):    {metrics['emd']:.6f} m ({metrics['emd']*1000:.2f} mm)")
    report.append("")
    
    report.append("ACCURACY METRICS (Higher is Better, Range: 0-1)")
    report.append("-" * 80)
    
    # Find best threshold
    fscore_keys = [k for k in metrics.keys() if k.startswith('fscore@')]
    if fscore_keys:
        fscore_vals = [metrics[k] for k in fscore_keys]
        best_idx = np.argmax(fscore_vals)
        best_key = fscore_keys[best_idx]
        best_th = float(best_key.replace('fscore@', ''))
        
        report.append(f"\nBest Performance at {best_th*1000:.1f}mm threshold:")
        report.append(f"  F-score:   {metrics[best_key]:.4f}")
        report.append(f"  Precision: {metrics[f'precision@{best_th}']:.4f}  (% predicted points near GT)")
        report.append(f"  Recall:    {metrics[f'recall@{best_th}']:.4f}  (% ground truth points near pred)")
        
        report.append(f"\nPerformance Across Thresholds:")
        for key in sorted(fscore_keys):
            th = float(key.replace('fscore@', ''))
            p = metrics[f'precision@{th}']
            r = metrics[f'recall@{th}']
            f = metrics[key]
            report.append(f"  {th*1000:6.1f}mm: F={f:.4f}, P={p:.4f}, R={r:.4f}")
    
    report.append(f"\nAUC Score:                       {metrics.get('auc', 0):.4f}")
    report.append("")
    
    report.append("METRIC INTERPRETATIONS")
    report.append("-" * 80)
    report.append("• Chamfer Distance: Average bidirectional nearest-neighbor distance")
    report.append("  Measures overall geometric similarity between clouds (shape matching)")
    report.append("")
    report.append("• Hausdorff Distance: Maximum nearest-neighbor distance")
    report.append("  Measures worst-case alignment; sensitive to outliers")
    report.append("")
    report.append("• Precision @ threshold: % of predicted points within threshold of GT")
    report.append("  Indicates false positive rate (excess/spurious points in prediction)")
    report.append("  High precision = few false positive predictions")
    report.append("")
    report.append("• Recall @ threshold: % of GT points within threshold of prediction")
    report.append("  Indicates false negative rate (missing points in prediction)")
    report.append("  High recall = few false negative predictions (complete reconstruction)")
    report.append("")
    report.append("• F-score: Harmonic mean of Precision and Recall")
    report.append("  Balanced metric when both precision and recall matter equally")
    report.append("  F-score = 2 × (P × R) / (P + R)")
    report.append("")
    report.append("• AUC: Area under cumulative error distribution curve")
    report.append("  Measure of overall accuracy; higher is better")
    report.append("")
    
    report.append("ANALYSIS & RECOMMENDATIONS")
    report.append("-" * 80)
    
    # Analyze the error distribution
    percentile_90 = np.percentile(dists_pred_to_gt, 90)
    percentile_95 = np.percentile(dists_pred_to_gt, 95)
    
    report.append(f"Error Distribution (Pred -> GT):")
    report.append(f"  90th percentile: {percentile_90*1000:.2f}mm")
    report.append(f"  95th percentile: {percentile_95*1000:.2f}mm")
    report.append(f"  Points > 10mm:   {(dists_pred_to_gt > 0.01).sum() / len(dists_pred_to_gt) * 100:.1f}%")
    report.append(f"  Points > 50mm:   {(dists_pred_to_gt > 0.05).sum() / len(dists_pred_to_gt) * 100:.1f}%")
    report.append("")
    
    # Recommendations
    report.append("Recommendations for Improving Reconstruction:")
    cd = metrics.get('cd_symmetric', 0)
    if cd > 0.01:
        report.append("  • Chamfer distance is large (>10mm) - check coarse registration alignment")
    if metrics.get('std_error', 0) > metrics.get('mean_error', 0) * 2:
        report.append("  • High standard deviation - presence of outliers; try outlier removal")
    
    # Precision/Recall analysis
    fscore_keys = [k for k in metrics.keys() if k.startswith('fscore@')]
    if fscore_keys:
        fscore_vals = [metrics[k] for k in fscore_keys]
        best_idx = np.argmax(fscore_vals)
        best_key = fscore_keys[best_idx]
        best_th = float(best_key.replace('fscore@', ''))
        
        p = metrics[f'precision@{best_th}']
        r = metrics[f'recall@{best_th}']
        
        if p < 0.8:
            report.append("  • Low precision - prediction has excess points; refine reconstruction")
        if r < 0.8:
            report.append("  • Low recall - prediction is incomplete; ensure surface coverage")
        if p > 0.95 and r > 0.95:
            report.append("  ✓ Excellent reconstruction quality (both precision and recall > 95%)")
    
    report.append("")
    report.append("=" * 80)
    
    # Write report
    with open(output_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"\n  Detailed report saved to: {output_path}")
    print('\n'.join(report))


def visualize_error_heatmap(
    pcd_pred: o3d.geometry.PointCloud,
    pcd_gt: o3d.geometry.PointCloud,
    output_path: str,
    max_error: Optional[float] = None
) -> None:
    """
    Save a colorized point cloud showing per-point error (pred -> gt).
    Uses jet colormap: blue (low error) -> red (high error).
    """
    pts_pred = np.asarray(pcd_pred.points)
    pts_gt = np.asarray(pcd_gt.points)
    
    tree_gt = cKDTree(pts_gt)
    dists, _ = tree_gt.query(pts_pred, k=1, workers=-1)
    
    if max_error is None:
        max_error = np.percentile(dists, 95) * 1.5
    
    # Normalize to [0, 1]
    normalized = np.clip(dists / max_error, 0, 1)
    
    # Jet colormap
    def jet_colormap(t):
        """Simple jet colormap."""
        t = np.clip(t, 0, 1)
        r = np.clip(1.5 - 4 * np.abs(t - 0.75), 0, 1)
        g = np.clip(1.5 - 4 * np.abs(t - 0.5), 0, 1)
        b = np.clip(1.5 - 4 * np.abs(t - 0.25), 0, 1)
        return np.stack([r, g, b], axis=-1)
    
    colors = jet_colormap(normalized)
    
    pcd_vis = o3d.geometry.PointCloud()
    pcd_vis.points = o3d.utility.Vector3dVector(pts_pred)
    pcd_vis.colors = o3d.utility.Vector3dVector(colors)

    save_point_cloud_with_compat(output_path, pcd_vis, name="error heatmap")


def save_point_cloud_with_compat(
    output_path: str,
    pcd: o3d.geometry.PointCloud,
    name: str = "point cloud",
) -> None:
    """
    Save a point cloud in robust/compatible formats.

    - Writes binary PLY (small size, fast I/O) when possible
    - Always writes ASCII PLY companion for maximum viewer compatibility
      (some tools fail on binary + double-precision PLY)
    - Sanitizes NaN/Inf before saving
    """
    pts = np.asarray(pcd.points)
    if pts.size == 0:
        warnings.warn(f"{name} has 0 points. Skipping save: {output_path}")
        return

    finite_mask = np.isfinite(pts).all(axis=1)
    if not np.all(finite_mask):
        removed = int((~finite_mask).sum())
        warnings.warn(f"{name}: removed {removed} non-finite points before saving.")
        pcd_clean = pcd.select_by_index(np.where(finite_mask)[0].tolist())
    else:
        pcd_clean = pcd

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Compatibility copy (ASCII) — save first so it's always available
    base, ext = os.path.splitext(output_path)
    compat_ascii_path = f"{base}_ascii{ext}"
    ok_ascii = o3d.io.write_point_cloud(
        compat_ascii_path,
        pcd_clean,
        write_ascii=True,
        compressed=False,
    )

    ok_bin = o3d.io.write_point_cloud(
        output_path,
        pcd_clean,
        write_ascii=False,
        compressed=False,
    )

    if ok_bin:
        print(f"  {name.capitalize()} saved: {output_path}")
    else:
        warnings.warn(f"Failed to save binary PLY: {output_path}. Use the ASCII copy instead.")

    if ok_ascii:
        print(f"  {name.capitalize()} ASCII copy: {compat_ascii_path}")
    else:
        raise RuntimeError(f"Failed to save ASCII PLY: {compat_ascii_path}")


def save_registration_result(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    transform: np.ndarray,
    output_dir: str,
    prefix: str = ""
):
    """Save aligned point clouds and transformation matrix."""
    os.makedirs(output_dir, exist_ok=True)

    source_aligned = o3d.geometry.PointCloud(source)
    source_aligned.transform(transform)
    target_to_save = o3d.geometry.PointCloud(target)

    save_point_cloud_with_compat(
        os.path.join(output_dir, f"{prefix}source_aligned.ply"),
        source_aligned,
        name="source aligned",
    )
    save_point_cloud_with_compat(
        os.path.join(output_dir, f"{prefix}target.ply"),
        target_to_save,
        name="target",
    )
    np.savetxt(
        os.path.join(output_dir, f"{prefix}transform.txt"),
        transform
    )


def run_evaluation(args):
    """Main evaluation pipeline."""
    
    print_section("Loading Geometry")
    source_pcd = load_geometry(args.pred, sample_points=args.sample_points)
    target_pcd = load_geometry(args.gt, sample_points=args.sample_points)

    # Convert GT units to meters
    gt_unit_scale = {"m": 1.0, "mm": 0.001, "cm": 0.01}.get(args.gt_unit, 1.0)
    if gt_unit_scale != 1.0:
        print(f"  Converting GT from {args.gt_unit} to meters (scale={gt_unit_scale})")
        target_pcd = target_pcd.scale(gt_unit_scale, center=np.zeros(3))

    if args.gt_scale is not None:
        print(f"  Scaling ground truth by factor: {args.gt_scale}")
        target_pcd = target_pcd.scale(args.gt_scale, center=np.zeros(3))
    
    # Optional: scale adjustment if predicted is in normalized space
    if args.sc_factor is not None:
        print(f"  Scaling predicted mesh by factor: {args.sc_factor}")
        source_pcd = source_pcd.scale(1.0 / args.sc_factor, center=np.zeros(3))
        # Note: centroid alignment is deferred until after preprocessing to avoid
        # centroid shifts caused by voxel downsampling / outlier removal.
    
    if args.translation is not None:
        translation = np.array(args.translation)
        print(f"  Translating predicted mesh by: {translation}")
        source_pcd = source_pcd.translate(translation)

    print_geometry_diagnostics(source_pcd, target_pcd)
    
    # Auto-detect coordinate-system flips (common with NeRF/BundleSDF outputs)
    src_pts = np.asarray(source_pcd.points)
    tgt_pts = np.asarray(target_pcd.points)
    if len(src_pts) > 0 and len(tgt_pts) > 0:
        src_c = src_pts.mean(axis=0)
        tgt_c = tgt_pts.mean(axis=0)
        # Use a small random subset for speed
        n_sample = min(2000, len(src_pts))
        idx = np.random.choice(len(src_pts), n_sample, replace=False)
        src_sub = src_pts[idx]
        tree_tgt = cKDTree(tgt_pts)
        best_err = float('inf')
        best_flip = (1, 1, 1)
        for sx, sy, sz in [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]:
            flipped = src_sub * [sx, sy, sz]
            # Re-align centroid after flip
            flipped = flipped + (tgt_c - flipped.mean(axis=0))
            dists, _ = tree_tgt.query(flipped, k=1, workers=-1)
            err = float(dists.mean())
            if err < best_err:
                best_err = err
                best_flip = (sx, sy, sz)
        if best_flip != (1, 1, 1):
            sx, sy, sz = best_flip
            print(f"\n  🔄 Auto-detected coordinate flip: ({sx}, {sy}, {sz})")
            print(f"     Applying reflection before registration (reduces mean NN error from")
            # Show approximate error reduction
            src_sub_orig = src_sub + (tgt_c - src_sub.mean(axis=0))
            err_orig, _ = tree_tgt.query(src_sub_orig, k=1, workers=-1)
            print(f"     {err_orig.mean():.1f}m -> {best_err:.1f}m)")
            # Apply flip to full source cloud
            pts = np.asarray(source_pcd.points)
            pts = pts * [sx, sy, sz]
            pts = pts + (tgt_c - pts.mean(axis=0))
            source_pcd.points = o3d.utility.Vector3dVector(pts)
    
    # Auto-adjust voxel_size for large objects if user left it at default
    tgt_pts_tmp = np.asarray(target_pcd.points)
    if len(tgt_pts_tmp) > 0:
        gt_diag_tmp = float(np.linalg.norm(tgt_pts_tmp.max(axis=0) - tgt_pts_tmp.min(axis=0)))
        # Default voxel_size is 0.005; if GT is huge and user didn't change it, auto-adjust
        if gt_diag_tmp > 10.0 and args.voxel_size == 0.005:
            old_voxel = args.voxel_size
            args.voxel_size = max(args.voxel_size, gt_diag_tmp / 500.0)
            print(f"\n  ⚠️  Auto-adjusted voxel_size from {old_voxel:.4f}m to {args.voxel_size:.4f}m")
            print(f"     (GT diagonal is {gt_diag_tmp:.1f}m; tiny voxel_size causes FPFH/ICP to fail)")
        elif gt_diag_tmp > 10.0 and args.voxel_size < 0.01:
            recommended = max(args.voxel_size, gt_diag_tmp / 1000.0)
            print(f"\n  ⚠️  WARNING: GT diagonal is {gt_diag_tmp:.1f}m but voxel_size is {args.voxel_size:.4f}m.")
            print(f"     For large objects, FPFH/ICP with tiny voxel_size will likely fail.")
            print(f"     Consider using --voxel_size {recommended:.3f} or larger.")
    
    print_section("Preprocessing")
    print(f"  Voxel size: {args.voxel_size}")
    
    # For small source clouds, disable normal estimation as it requires many points
    # and voxel downsampling might reduce point count significantly
    source_estimate_normals = len(source_pcd.points) > 1000 and args.voxel_size < 0.1
    target_estimate_normals = True
    
    source_processed = preprocess_point_cloud(
        source_pcd, args.voxel_size,
        estimate_normals=source_estimate_normals,
        remove_outliers=args.remove_outliers

    )
    target_processed = preprocess_point_cloud(
        target_pcd, args.voxel_size,
        estimate_normals=target_estimate_normals,
        remove_outliers=args.remove_outliers
    )
    print(f"  Source: {len(source_processed.points)} points")
    print(f"  Target: {len(target_processed.points)} points")

    # Auto-align centroids after preprocessing to avoid centroid shifts
    # introduced by voxel downsampling or outlier removal. This yields a more
    # stable initial alignment for coarse registration.
    try:
        pts_src_proc = np.asarray(source_processed.points)
        pts_tgt_proc = np.asarray(target_processed.points)
        if pts_src_proc.size and pts_tgt_proc.size:
            src_centroid_proc = pts_src_proc.mean(axis=0)
            tgt_centroid_proc = pts_tgt_proc.mean(axis=0)
            centroid_distance_proc = np.linalg.norm(src_centroid_proc - tgt_centroid_proc)
            pred_diag_proc = float(np.linalg.norm(pts_src_proc.max(axis=0) - pts_src_proc.min(axis=0)))
            gt_diag_proc = float(np.linalg.norm(pts_tgt_proc.max(axis=0) - pts_tgt_proc.min(axis=0)))
            rel_thresh_proc = max(pred_diag_proc, gt_diag_proc) * 0.5 if max(pred_diag_proc, gt_diag_proc) > 0 else 100.0
            if centroid_distance_proc > rel_thresh_proc:
                print(f"  ⚠️  Large centroid offset after preprocessing: {centroid_distance_proc:.1f}m (threshold={rel_thresh_proc:.1f}m)")
                print("     Auto-aligning centroids (post-preprocess)")
                source_processed.translate(tgt_centroid_proc - src_centroid_proc)
                # Also translate the original source_pcd so saved raw-aligned files stay consistent
                source_pcd.translate(tgt_centroid_proc - src_centroid_proc)
    except Exception:
        pass
    
    # Initialize transformation
    current_transform = np.eye(4)
    
    # ==================== Coarse Registration ====================
    # For large objects, override default fpfh_ransac with multiscale_icp
    actual_coarse = args.coarse
    if gt_diag_tmp > 10.0 and args.coarse == "fpfh_ransac":
        actual_coarse = "multiscale_icp"
        print(f"\n  ℹ️  Large object detected ({gt_diag_tmp:.1f}m). Using multiscale ICP instead of FPFH+RANSAC.")
    
    if actual_coarse != "none":
        print_section(f"Coarse Registration: {actual_coarse}")
        t0 = time.time()
        
        if actual_coarse == "fpfh_ransac":
            T, result = register_fpfh_ransac(
                source_processed, target_processed, args.voxel_size,
                mutual_filter=args.mutual_filter
            )
            # Fallback to multiscale ICP if FPFH+RANSAC completely failed
            if result.fitness < 0.01 or result.inlier_rmse > gt_diag_tmp * 0.1:
                print(f"  ⚠️  FPFH+RANSAC looks bad (fitness={result.fitness:.4f}, inlier_rmse={result.inlier_rmse:.4f}).")
                print(f"     Falling back to multiscale ICP...")
                T, _ = register_multiscale_icp(source_processed, target_processed, gt_diag_tmp)
        elif actual_coarse == "multiscale_icp":
            T, _ = register_multiscale_icp(source_processed, target_processed, gt_diag_tmp)
        elif actual_coarse == "fgr":
            T, _ = register_fgr(source_processed, target_processed, args.voxel_size)
        elif actual_coarse == "teaserpp":
            T = register_teaserpp(source_processed, target_processed, args.voxel_size)
        elif actual_coarse == "cpd":
            T = register_cpd(source_processed, target_processed, args.voxel_size)
        elif actual_coarse == "pca":
            T = register_pca_align(source_processed, target_processed)
        else:
            raise ValueError(f"Unknown coarse method: {actual_coarse}")
        
        current_transform = T
        print(f"  Coarse registration time: {time.time() - t0:.2f}s")
        print(f"  Translation: {T[:3, 3]}")
    
    # ==================== Fine Registration ====================
    if args.fine != "none":
        print_section(f"Fine Registration: {args.fine}")
        t0 = time.time()
        
        if args.fine.startswith("icp_"):
            icp_type_map = {
                "p2p": "point-to-point",
                "p2plane": "point-to-plane",
                "gicp": "generalized",
                "colored": "colored"
            }
            icp_key = args.fine.replace("icp_", "").replace("-", "_")
            icp_type = icp_type_map.get(icp_key, icp_key)
            T, _ = register_icp(
                source_processed, target_processed,
                current_transform, args.voxel_size,
                icp_method=icp_type,
                max_iterations=args.icp_max_iterations
            )
        elif args.fine == "pytorch3d_icp":
            T = register_pytorch3d_icp(
                source_processed, target_processed,
                current_transform,
                max_iterations=args.icp_max_iterations
            )
        else:
            raise ValueError(f"Unknown fine method: {args.fine}")
        
        current_transform = T
        print(f"  Fine registration time: {time.time() - t0:.2f}s")
    
    # Apply final transform to source
    source_aligned = o3d.geometry.PointCloud(source_processed)
    source_aligned.transform(current_transform)
    
    # Save aligned result
    if args.out:
        save_registration_result(
            source_processed, target_processed, current_transform,
            args.out, prefix=""
        )
    
    # ==================== Evaluation ====================
    print_section("Evaluation Metrics")
    
    pts_pred = np.asarray(source_aligned.points)
    pts_gt = np.asarray(target_processed.points)
    dists_pred_to_gt, dists_gt_to_pred = compute_nearest_neighbor_distances(pts_pred, pts_gt)
    
    metrics = {}
    
    # Chamfer Distance
    print("  Computing Chamfer Distance...")
    cd_metrics = compute_chamfer_distance(pts_pred, pts_gt)
    metrics.update(cd_metrics)
    print(f"    CD (symmetric): {cd_metrics['cd_symmetric']:.6f}")
    
    # Hausdorff Distance
    print("  Computing Hausdorff Distance...")
    hd_metrics = compute_hausdorff_distance(pts_pred, pts_gt)
    metrics.update(hd_metrics)
    print(f"    Hausdorff (symmetric): {hd_metrics['hausdorff_symmetric']:.6f}")
    
    # EMD
    if HAS_SCIPY:
        print("  Computing Earth Mover's Distance...")
        emd = compute_emd(pts_pred, pts_gt, max_points=args.emd_max_points)
        metrics["emd"] = emd
        print(f"    EMD: {emd:.6f}")
    
    # Point-to-point errors
    print("  Computing point-to-point errors...")
    error_metrics = compute_point_errors(pts_pred, pts_gt)
    metrics.update(error_metrics)
    print(f"    RMSE: {error_metrics['rmse']:.6f}")
    print(f"    Mean: {error_metrics['mean_error']:.6f}")
    print(f"    Median: {error_metrics['median_error']:.6f}")
    print(f"    Max: {error_metrics['max_error']:.6f}")
    print(f"    Q95: {error_metrics['q95_error']:.6f}")
    
    # F-score, Precision, Recall with detailed analysis
    print("  Computing Precision, Recall, F-score...")
    fscore_metrics = compute_fscore(pts_pred, pts_gt, thresholds=args.fscore_thresholds)
    metrics.update(fscore_metrics)
    
    print("\n  📊 Detailed Precision/Recall/F-score Analysis:")
    print("     Threshold | Precision | Recall    | F-score")
    print("     " + "-" * 45)
    for th in args.fscore_thresholds:
        p = fscore_metrics[f'precision@{th}']
        r = fscore_metrics[f'recall@{th}']
        f = fscore_metrics[f'fscore@{th}']
        th_mm = th * 1000
        print(f"     {th_mm:6.1f}mm  |  {p:7.2%}   |  {r:7.2%}   |  {f:7.4f}")
    
    # AUC
    auc = compute_auc_error(dists_pred_to_gt, max_val=args.auc_max_error)
    metrics["auc"] = auc
    print(f"\n    AUC (max={args.auc_max_error}m): {auc:.4f}")
    
    # ==================== Visualization ====================
    if args.out:
        print_section("Saving Visualizations")
        
        # Error heatmap
        visualize_error_heatmap(
            source_aligned, target_processed,
            os.path.join(args.out, "error_heatmap.ply")
        )
        
        # Combined visualization (pred = red, gt = green)
        pcd_pred_vis = o3d.geometry.PointCloud(source_aligned)
        pcd_pred_vis.paint_uniform_color([1, 0, 0])
        pcd_gt_vis = o3d.geometry.PointCloud(target_processed)
        pcd_gt_vis.paint_uniform_color([0, 1, 0])
        save_point_cloud_with_compat(
            os.path.join(args.out, "overlay_red_green.ply"),
            pcd_pred_vis + pcd_gt_vis,
            name="overlay",
        )
        print(f"  Overlay saved to: {args.out}/overlay_red_green.ply")

        # Paper-style figures: F-score curve, PR curve, error distribution, summary panel
        generate_paper_figures(
            args.out,
            pts_pred,
            pts_gt,
            dists_pred_to_gt,
            dists_gt_to_pred,
            metrics,
            args.fscore_thresholds,
            args.auc_max_error,
        )
    
    # ==================== Save Metrics ====================
    if args.out:
        # Save metrics JSON
        metrics_path = os.path.join(args.out, "metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics JSON saved to: {metrics_path}")
        
        # Generate detailed report
        report_path = os.path.join(args.out, "evaluation_report.txt")
        generate_metrics_report(metrics, pts_pred, pts_gt, report_path)
    
    # Print summary
    print_section("Summary & Metrics Interpretation")
    print("\n  📏 Distance Metrics (Lower is Better):")
    print(f"     Chamfer Distance:   {metrics['cd_symmetric']:.6f} m ({metrics['cd_symmetric']*1000:.2f} mm)")
    print(f"     Hausdorff Distance: {metrics['hausdorff_symmetric']:.6f} m ({metrics['hausdorff_symmetric']*1000:.2f} mm)")
    print(f"     RMSE:               {metrics['rmse']:.6f} m ({metrics['rmse']*1000:.2f} mm)")
    print(f"     Mean Error:         {metrics['mean_error']:.6f} m ({metrics['mean_error']*1000:.2f} mm)")
    print(f"     Median Error:       {metrics['median_error']:.6f} m ({metrics['median_error']*1000:.2f} mm)")
    print(f"     Std Dev:            {metrics['std_error']:.6f} m ({metrics['std_error']*1000:.2f} mm)")
    print(f"     Max Error:          {metrics['max_error']:.6f} m ({metrics['max_error']*1000:.2f} mm)")
    if 'emd' in metrics:
        print(f"     EMD:                {metrics['emd']:.6f} m ({metrics['emd']*1000:.2f} mm)")
    
    print("\n  ✅ Accuracy Metrics (Higher is Better, Range: 0-1):")
    best_fscore_idx = np.argmax([metrics[f'fscore@{th}'] for th in args.fscore_thresholds])
    best_fscore_th = args.fscore_thresholds[best_fscore_idx]
    print(f"     Best F-score:  {metrics[f'fscore@{best_fscore_th}']:.4f} @ {best_fscore_th*1000:.1f}mm threshold")
    print(f"       ├─ Precision: {metrics[f'precision@{best_fscore_th}']:.4f} (% pred points near GT)")
    print(f"       └─ Recall:    {metrics[f'recall@{best_fscore_th}']:.4f} (% GT points near pred)")
    print(f"     AUC Score:     {metrics['auc']:.4f}")
    
    print("\n  📝 Metric Interpretation:")
    print("     • Chamfer Distance: Average bidirectional distance between point clouds")
    print("     • Precision: % of predicted points close to ground truth (≤ false positives)")
    print("     • Recall: % of ground truth points close to prediction (≤ false negatives)")
    print("     • F-score: Harmonic mean of precision & recall (0-1, higher is better)")
    print("     • AUC: Area under error accumulation curve (0-1, higher is better)")
    
    return metrics


def main():
    # ==================== HARDCODED PATHS ====================
    # Edit these to change default paths
    PRED_PATH = "/home/ywl/3dcv/paper/xiaorong/sgbm/tiaocan/yuantong/results/final/nerf/naive_fusion.ply"
    GT_PATH = "/home/ywl/3dcv/paper/pointcloudcompare/gt/yuantonggt.ply"
    OUTPUT_DIR = "/home/ywl/3dcv/paper/xiaorong/sgbm/tiaocan/cloudcompare/yuantong/"
    # Scale factors: if point clouds have different units/scales
    # Formula: actual_size = original_size / SC_FACTOR
    # Set to 1.0 to rely purely on auto_compute_sc_factor.
    SC_FACTOR = 1.0
    # =========================================================
    
    parser = argparse.ArgumentParser(
        description="Point Cloud Registration & Error Evaluation for BundleSDF",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic evaluation with hardcoded paths
  python evaluate_point_cloud.py

  # Or override hardcoded paths with command-line arguments
  python evaluate_point_cloud.py --pred results/box/mesh_cleaned.obj --gt data/box/gt.ply --out eval_output

  # Full pipeline: FPFH+RANSAC coarse + Point-to-Plane ICP fine
  python evaluate_point_cloud.py --pred pred.ply --gt gt.ply \\
      --coarse fpfh_ransac --fine icp_p2plane --voxel_size 0.005

  # Use TEASER++ for robust coarse registration (requires teaserpp-python)
  python evaluate_point_cloud.py --pred pred.ply --gt gt.ply \\
      --coarse teaserpp --fine icp_p2plane

  # Evaluate with normalized-space mesh (BundleSDF output)
  python evaluate_point_cloud.py --pred mesh_normalized.obj --gt gt.ply \\
      --sc_factor 0.5 --translation "0.1,0.2,0.3"
        """
    )
    
    # Input/Output
    parser.add_argument("--pred", type=str, default=PRED_PATH,
                        help="Path to predicted point cloud or mesh (.ply, .pcd, .obj, .stl)")
    parser.add_argument("--gt", type=str, default=GT_PATH,
                        help="Path to ground truth point cloud or mesh (.ply, .pcd, .obj, .stl)")
    parser.add_argument("--out", type=str, default=OUTPUT_DIR,
                        help="Output directory for results")
    
    # Preprocessing
    parser.add_argument("--voxel_size", type=float, default=0.005,
                        help="Voxel size for downsampling (default: 0.005m = 5mm)")
    parser.add_argument("--sample_points", type=int, default=100000,
                        help="Number of points to sample from mesh (default: 100000)")
    parser.add_argument("--remove_outliers", action="store_true",
                        help="Remove statistical outliers before registration")
    
    # Normalization (for BundleSDF normalized output)
    parser.add_argument("--sc_factor", type=float, default=None,
                        help="Scale factor to convert normalized mesh to real scale (1/sc_factor)")
    parser.add_argument("--gt_scale", type=float, default=None,
                        help="Optional scale factor to convert ground-truth units to match prediction (e.g. 0.001 for mm->m)")
    parser.add_argument("--gt_unit", type=str, default="m",
                        choices=["m", "mm", "cm"],
                        help="Unit of ground-truth coordinates. If 'mm' or 'cm', GT is converted to meters internally (default: m)")
    parser.add_argument("--translation", type=str, default=None,
                        help="Translation to apply to predicted mesh, as 'x,y,z'")
    
    # Registration methods
    parser.add_argument("--coarse", type=str, default="fpfh_ransac",
                        choices=["none", "fpfh_ransac", "multiscale_icp", "fgr", "teaserpp", "cpd", "pca"],
                        help="Coarse registration method")
    parser.add_argument("--fine", type=str, default="icp_p2plane",
                        choices=["none", "icp_p2p", "icp_p2plane", "icp_gicp", "icp_colored", "pytorch3d_icp"],
                        help="Fine registration method")
    parser.add_argument("--mutual_filter", action="store_true", default=True,
                        help="Use mutual filter for FPFH correspondence (default: True)")
    parser.add_argument("--icp_max_iterations", type=int, default=2000,
                        help="Max iterations for ICP (default: 2000)")
    
    # Evaluation settings
    parser.add_argument("--fscore_thresholds", type=float, nargs="+",
                        default=[0.001, 0.005, 0.01, 0.02, 0.05],
                        help="Thresholds for F-score computation (default: 1mm 5mm 1cm 2cm 5cm)")
    parser.add_argument("--emd_max_points", type=int, default=2000,
                        help="Max points for EMD computation (Hungarian algorithm is O(n^3))")
    parser.add_argument("--auc_max_error", type=float, default=0.1,
                        help="Max error for AUC computation (default: 0.1m = 10cm)")
    parser.add_argument("--batch_file", type=str, default=None,
                        help="Optional CSV/TSV file listing pred,gt,out per line for batch runs")
    
    args = parser.parse_args()

    # Batch mode: each line should be 'pred,gt,out' (comma or whitespace separated)
    if args.batch_file is not None:
        if not os.path.exists(args.batch_file):
            print(f"Batch file not found: {args.batch_file}")
            sys.exit(1)
        with open(args.batch_file, 'r') as bf:
            for line in bf:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = [p.strip() for p in line.replace(',', ' ').split()]
                if len(parts) < 2:
                    print(f"Skipping invalid line: {line}")
                    continue
                pred_p = parts[0]
                gt_p = parts[1]
                out_p = parts[2] if len(parts) > 2 else OUTPUT_DIR
                # Create a fresh args namespace for each job
                job_args = argparse.Namespace(**vars(args))
                job_args.pred = pred_p
                job_args.gt = gt_p
                job_args.out = out_p
                # run evaluation for this pair
                run_evaluation(job_args)
        return

    # Auto-compute sc_factor if not provided
    if args.sc_factor is None:
        res = auto_compute_sc_factor(args.pred, args.gt)
        if res is not None:
            sc, pred_diag, gt_diag_raw = res
            # Adjust sc_factor if GT unit is not meters
            gt_unit_scale = {"m": 1.0, "mm": 0.001, "cm": 0.01}.get(args.gt_unit, 1.0)
            if gt_unit_scale != 1.0:
                sc = sc / gt_unit_scale
                gt_diag = gt_diag_raw * gt_unit_scale
                print(f"ℹ️  Auto-detected sc_factor={sc:.6f} (adjusted for {args.gt_unit})")
            else:
                gt_diag = gt_diag_raw
                print(f"ℹ️  Auto-detected sc_factor={sc:.6f} (pred_diag={pred_diag:.4f} m, gt_diag={gt_diag:.4f} m)")
            args.sc_factor = sc
            # If user left fscore thresholds as defaults, scale them to object size
            default_fscore = [0.001, 0.005, 0.01, 0.02, 0.05]
            if list(args.fscore_thresholds) == default_fscore:
                args.fscore_thresholds = suggest_fscore_thresholds(gt_diag)
                print(f"ℹ️  Auto-adjusted F-score thresholds to: {args.fscore_thresholds}")
        else:
            # Fall back to hardcoded SC_FACTOR if available
            if SC_FACTOR != 1.0:
                args.sc_factor = SC_FACTOR
                print(f"ℹ️  Using hardcoded scale factor: {SC_FACTOR}")
                print(f"   (Scaling pred cloud by {SC_FACTOR:.6f} to match GT scale)")
    
    # Parse translation if provided
    if args.translation is not None:
        args.translation = [float(x.strip()) for x in args.translation.split(",")]
    
    run_evaluation(args)


if __name__ == "__main__":
    main()
