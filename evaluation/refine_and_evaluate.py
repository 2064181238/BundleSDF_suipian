import argparse
import os
import subprocess
import numpy as np
import open3d as o3d


def load_cloud(path):
    if path.lower().endswith('.ply') or path.lower().endswith('.pcd'):
        return o3d.io.read_point_cloud(path)
    else:
        mesh = o3d.io.read_triangle_mesh(path)
        pcd = mesh.sample_points_uniformly(50000)
        return pcd


def preprocess(pcd, voxel_size, nb_neighbors=30, std_ratio=2.0, radius=None, min_points=16):
    if radius is None:
        radius = voxel_size * 2.5
    # First downsample to reduce memory for large clouds, then remove outliers
    pcd = pcd.voxel_down_sample(voxel_size * 1.5)
    if len(pcd.points) == 0:
        return pcd
    try:
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
        if len(pcd.points) == 0:
            return pcd
    except Exception:
        pass
    try:
        pcd, ind2 = pcd.remove_radius_outlier(nb_points=min_points, radius=radius)
        if len(pcd.points) == 0:
            return pcd
    except Exception:
        pass
    pcd = pcd.voxel_down_sample(voxel_size)
    if len(pcd.points) >= 3:
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    return pcd


def multiscale_icp(source, target, voxel_size, max_iter=[50,30,14], distances=None):
    if distances is None:
        distances = [voxel_size * 10, voxel_size * 4, voxel_size]
    current_trans = np.eye(4)
    for i in range(len(distances)):
        radius = distances[i]
        iter = max_iter[i] if i < len(max_iter) else max_iter[-1]
        print(f"Running ICP scale {i}: distance={radius}, max_iter={iter}")
        icp_res = o3d.pipelines.registration.registration_icp(
            source, target, radius, current_trans,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iter))
        current_trans = icp_res.transformation
        print("  fitness:", icp_res.fitness, "inlier_rmse:", icp_res.inlier_rmse)
    return current_trans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', required=True)
    parser.add_argument('--gt', required=True)
    parser.add_argument('--gt_scale', type=float, default=1.0)
    parser.add_argument('--voxel_size', type=float, default=0.005)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print('Loading source (pred)')
    src = load_cloud(args.pred)
    print('Loading target (gt)')
    tgt = load_cloud(args.gt)

    print('Scaling GT by', args.gt_scale)
    tgt_pts = np.asarray(tgt.points) * args.gt_scale
    tgt.points = o3d.utility.Vector3dVector(tgt_pts)

    print('Preprocessing source')
    src_p = preprocess(src, args.voxel_size)
    print('Preprocessing target')
    tgt_p = preprocess(tgt, args.voxel_size)

    print('Running multiscale ICP')
    trans = multiscale_icp(src_p, tgt_p, args.voxel_size)

    print('Transforming original (non-downsampled) source')
    src.transform(trans)

    refined_path = os.path.join(args.out, 'pred_refined.ply')
    refined_ascii_path = os.path.join(args.out, 'pred_refined_ascii.ply')
    print('Saving refined prediction to', refined_path, '(and ASCII copy)')
    o3d.io.write_point_cloud(refined_path, src, write_ascii=False, compressed=False)
    o3d.io.write_point_cloud(refined_ascii_path, src, write_ascii=True, compressed=False)

    # Save scaled GT so evaluate_point_cloud.py doesn't double-scale it
    gt_scaled_path = os.path.join(args.out, 'gt_scaled.ply')
    gt_scaled_ascii_path = os.path.join(args.out, 'gt_scaled_ascii.ply')
    print('Saving scaled GT to', gt_scaled_path)
    o3d.io.write_point_cloud(gt_scaled_path, tgt, write_ascii=False, compressed=False)
    o3d.io.write_point_cloud(gt_scaled_ascii_path, tgt, write_ascii=True, compressed=False)

    # run evaluation script
    eval_out = os.path.join(args.out, 'eval')
    os.makedirs(eval_out, exist_ok=True)
    cmd = [
        'python', 'tools/evaluate_point_cloud.py',
        '--pred', refined_path,
        '--gt', gt_scaled_path,
        '--coarse', 'none',
        '--fine', 'none',
        '--out', eval_out,
        '--voxel_size', str(args.voxel_size)
    ]
    print('Running evaluation:', ' '.join(cmd))
    subprocess.check_call(cmd)


if __name__ == '__main__':
    main()
