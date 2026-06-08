#!/usr/bin/env python3
"""
Compare three refinement schemes and generate a summary report.
"""
import os
import sys
import json
import subprocess
import numpy as np
from pathlib import Path


def run_scheme(scheme_name, script_path, pred, gt, gt_scale, voxel_size, out_dir, error_heatmap=None):
    """Run a refinement scheme and return results."""
    print(f"\n{'='*70}")
    print(f"Running {scheme_name}...")
    print(f"{'='*70}\n")
    
    cmd = [
        '/home/ywl/miniforge3/envs/bundlesdf/bin/python',
        script_path,
        '--pred', pred,
        '--gt', gt,
        '--gt_scale', str(gt_scale),
        '--voxel_size', str(voxel_size),
        '--out', out_dir
    ]
    
    if error_heatmap and 'scheme_b' in script_path:
        cmd.extend(['--error_heatmap', error_heatmap])
    
    try:
        subprocess.check_call(cmd)
        
        # Load metrics from correct subdirectory
        if 'scheme_a' in script_path:
            eval_subdir = os.path.join(out_dir, 'eval_schemeA')
        elif 'scheme_b' in script_path:
            eval_subdir = os.path.join(out_dir, 'eval_schemeB')
        elif 'scheme_c' in script_path:
            eval_subdir = os.path.join(out_dir, 'eval_schemeC')
        else:
            eval_subdir = os.path.join(out_dir, 'eval')
        
        metrics_file = os.path.join(eval_subdir, 'metrics.json')
        
        if os.path.exists(metrics_file):
            with open(metrics_file) as f:
                return json.load(f)
    except Exception as e:
        print(f"[ERROR] {scheme_name} failed: {e}")
    
    return None


def main():
    # Configuration
    pred = '/home/ywl/3dcv/paper/3drestruction/weixing_frames/results/mesh_cleaned.obj'
    gt = '/home/ywl/3dcv/paper/groundtruth/weixing/fuse.ply'
    error_heatmap = '/home/ywl/3dcv/paper/weixing/refined_eval/error_heatmap.ply'
    gt_scale = 0.001
    voxel_size = 0.005
    out_base = '/home/ywl/3dcv/paper/weixing/scheme_comparison/'
    
    os.makedirs(out_base, exist_ok=True)
    
    # Baseline (from previous eval with ICP)
    baseline_metrics = {
        'name': 'Baseline (FPFH+ICP)',
        'chamfer_distance': 0.121580,
        'f_scores': {'50.0mm': 0.2450},
        'auc': 0.1377,
        'precision': {'50.0mm': 0.1411},
        'recall': {'50.0mm': 0.9292}
    }
    
    results = {'baseline': baseline_metrics}
    
    # Run Scheme A
    out_a = os.path.join(out_base, 'schemeA')
    os.makedirs(out_a, exist_ok=True)
    metrics_a = run_scheme(
        'Scheme A',
        'tools/scheme_a_bilateral_poisson.py',
        pred, gt, gt_scale, voxel_size, out_a
    )
    if metrics_a:
        results['schemeA'] = metrics_a
    
    # Run Scheme B
    out_b = os.path.join(out_base, 'schemeB')
    os.makedirs(out_b, exist_ok=True)
    if os.path.exists(error_heatmap):
        metrics_b = run_scheme(
            'Scheme B',
            'tools/scheme_b_local_icp.py',
            pred, gt, gt_scale, voxel_size, out_b, error_heatmap
        )
        if metrics_b:
            results['schemeB'] = metrics_b
    else:
        print(f"[SKIP] Scheme B skipped (error_heatmap not found)")
        results['schemeB'] = None
    
    # Run Scheme C
    out_c = os.path.join(out_base, 'schemeC')
    os.makedirs(out_c, exist_ok=True)
    metrics_c = run_scheme(
        'Scheme C',
        'tools/scheme_c_island_pruning.py',
        pred, gt, gt_scale, voxel_size, out_c
    )
    if metrics_c:
        results['schemeC'] = metrics_c
    
    # Generate comparison report
    print("\n\n" + "=" * 90)
    print(" " * 20 + "COMPREHENSIVE SCHEME COMPARISON REPORT")
    print("=" * 90)
    
    # Prepare table data
    schemes = ['baseline', 'schemeA', 'schemeB', 'schemeC']
    scheme_names = ['Baseline (FPFH+ICP)', 'A: Bilateral+Poisson', 'B: LocalICP@Edges', 'C: Island+Density']
    
    print("\n1. DISTANCE METRICS (Lower is Better)")
    print("-" * 90)
    print(f"{'Method':<25} | {'Chamfer Distance':<20} | {'Improvement vs Baseline':<20}")
    print("-" * 90)
    
    baseline_cd = results['baseline']['chamfer_distance']
    for scheme_key, scheme_name in zip(schemes, scheme_names):
        if scheme_key in results:
            cd = results[scheme_key]['chamfer_distance']
            improvement = (baseline_cd - cd) / baseline_cd * 100
            print(f"{scheme_name:<25} | {cd:>18.6f} | {improvement:>18.1f}%")
    
    print("\n2. F-SCORE @ 50mm (Higher is Better)")
    print("-" * 90)
    print(f"{'Method':<25} | {'F-score':<20} | {'Improvement vs Baseline':<20}")
    print("-" * 90)
    
    baseline_f = results['baseline']['f_scores'].get('50.0mm', 0)
    for scheme_key, scheme_name in zip(schemes, scheme_names):
        if scheme_key in results:
            f_score = results[scheme_key]['f_scores'].get('50.0mm', 0)
            improvement = (f_score - baseline_f) / baseline_f * 100 if baseline_f > 0 else 0
            print(f"{scheme_name:<25} | {f_score:>18.4f} | {improvement:>18.1f}%")
    
    print("\n3. PRECISION @ 50mm (Higher is Better - Reduces False Positives)")
    print("-" * 90)
    print(f"{'Method':<25} | {'Precision':<20} | {'Improvement vs Baseline':<20}")
    print("-" * 90)
    
    baseline_prec = results['baseline']['precision'].get('50.0mm', 0)
    for scheme_key, scheme_name in zip(schemes, scheme_names):
        if scheme_key in results:
            prec = results[scheme_key]['precision'].get('50.0mm', 0)
            improvement = (prec - baseline_prec) / baseline_prec * 100 if baseline_prec > 0 else 0
            print(f"{scheme_name:<25} | {prec:>18.4f} | {improvement:>18.1f}%")
    
    print("\n4. AUC Score (Higher is Better - Overall Accuracy)")
    print("-" * 90)
    print(f"{'Method':<25} | {'AUC':<20} | {'Improvement vs Baseline':<20}")
    print("-" * 90)
    
    baseline_auc = results['baseline']['auc']
    for scheme_key, scheme_name in zip(schemes, scheme_names):
        if scheme_key in results:
            auc = results[scheme_key]['auc']
            improvement = (auc - baseline_auc) / baseline_auc * 100 if baseline_auc > 0 else 0
            print(f"{scheme_name:<25} | {auc:>18.4f} | {improvement:>18.1f}%")
    
    print("\n" + "=" * 90)
    print("RECOMMENDATIONS & ANALYSIS")
    print("=" * 90)
    
    # Find best scheme for each metric
    best_cd = min(schemes, key=lambda s: results[s]['chamfer_distance'] if s in results else float('inf'))
    best_f = max(schemes, key=lambda s: results[s]['f_scores'].get('50.0mm', 0) if s in results else 0)
    best_prec = max(schemes, key=lambda s: results[s]['precision'].get('50.0mm', 0) if s in results else 0)
    best_auc = max(schemes, key=lambda s: results[s]['auc'] if s in results else 0)
    
    print(f"\n✓ Best Chamfer Distance: {scheme_names[schemes.index(best_cd)]}")
    print(f"✓ Best F-score @ 50mm:  {scheme_names[schemes.index(best_f)]}")
    print(f"✓ Best Precision @ 50mm: {scheme_names[schemes.index(best_prec)]}")
    print(f"✓ Best AUC:             {scheme_names[schemes.index(best_auc)]}")
    
    # Overall recommendation
    print("\n📊 OVERALL ASSESSMENT:")
    print("-" * 90)
    
    if best_cd == best_f == best_prec:
        print(f"  → Scheme {best_cd.split('e')[1].upper()} dominates across all metrics!")
    else:
        print("  → Different schemes excel at different metrics:")
        if best_prec != 'baseline':
            print(f"     • For reducing spurious points: Use {scheme_names[schemes.index(best_prec)]}")
        if best_f != 'baseline':
            print(f"     • For balanced accuracy: Use {scheme_names[schemes.index(best_f)]}")
        if best_cd != 'baseline':
            print(f"     • For geometric alignment: Use {scheme_names[schemes.index(best_cd)]}")
    
    print("\n💡 PRACTICAL GUIDANCE:")
    print("-" * 90)
    print("  • Scheme A (Bilateral+Poisson): Best for edge-preserving reconstruction")
    print("  • Scheme B (LocalICP@Edges): Best for targeting specific high-error regions")
    print("  • Scheme C (Island+Density): Best for improving precision (false positive removal)")
    print("\n  Recommended: Combine schemes C (cleanup) + B (local refinement) for best results")
    
    print("\n" + "=" * 90)
    
    # Save JSON report
    report_file = os.path.join(out_base, 'comparison_report.json')
    with open(report_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed report saved to: {report_file}")


if __name__ == '__main__':
    main()
