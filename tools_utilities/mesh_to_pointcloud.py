#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch Convert Mesh to Point Cloud
==================================
Convert mesh files (obj, stl, ply) to point cloud files by sampling
surface points from the mesh.

Usage:
    python tools/mesh_to_pointcloud.py --input_dir ./meshes --output_dir ./pointclouds
    python tools/mesh_to_pointcloud.py --input_dir ./meshes --output_dir ./pointclouds --num_points 1000000
    python tools/mesh_to_pointcloud.py --input ./mesh.obj --output ./mesh.ply

Options:
    --input_dir       : Directory containing mesh files
    --output_dir      : Output directory for point cloud files
    --input           : Single input mesh file
    --output          : Single output point cloud file
    --num_points      : Number of points to sample (default: 1000000)
    --method          : Sampling method: 'uniform' or 'poisson' (default: 'uniform')
    --formats         : Input formats to process, comma-separated (default: 'obj,stl,ply')
"""

import os
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False

try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False


def load_mesh(file_path):
    """Load mesh from file using available libraries."""
    if HAS_OPEN3D:
        try:
            mesh = o3d.io.read_triangle_mesh(str(file_path))
            if not mesh.is_empty():
                return mesh, 'open3d'
        except Exception as e:
            print(f"  Warning: open3d failed to load {file_path}: {e}")
    
    if HAS_TRIMESH:
        try:
            mesh = trimesh.load(str(file_path))
            return mesh, 'trimesh'
        except Exception as e:
            print(f"  Warning: trimesh failed to load {file_path}: {e}")
    
    raise RuntimeError(f"Failed to load mesh {file_path}. Ensure open3d or trimesh is installed.")


def mesh_to_pointcloud_open3d(mesh, num_points=1000000, method='uniform'):
    """Convert mesh to point cloud using Open3D."""
    if method == 'poisson':
        # Poisson disk sampling
        pcd = mesh.sample_points_poisson_disk(num_points)
    else:
        # Uniform sampling
        pcd = mesh.sample_points_uniformly(num_points)
    
    return pcd


def mesh_to_pointcloud_trimesh(mesh, num_points=1000000, method='uniform'):
    """Convert mesh to point cloud using trimesh."""
    # trimesh sample method
    points, face_indices = trimesh.sample.sample_surface(mesh, num_points)
    
    # Create Open3D point cloud for consistency
    if HAS_OPEN3D:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        return pcd
    else:
        # Return as numpy array if open3d not available
        return points


def process_single_file(input_path, output_path, num_points=1000000, method='uniform'):
    """Process a single mesh file."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        print(f"Loading mesh: {input_path.name}")
        mesh, loader = load_mesh(input_path)
        
        print(f"  Loader: {loader}, Sampling {num_points} points...")
        
        if loader == 'open3d':
            pcd = mesh_to_pointcloud_open3d(mesh, num_points, method)
        else:
            pcd = mesh_to_pointcloud_trimesh(mesh, num_points, method)
        
        # Save point cloud
        if isinstance(pcd, np.ndarray):
            # Save raw points using numpy
            np.save(str(output_path.with_suffix('.npy')), pcd)
            print(f"  ✓ Saved to {output_path.with_suffix('.npy')}")
        else:
            # Save using Open3D
            o3d.io.write_point_cloud(str(output_path), pcd)
            print(f"  ✓ Saved to {output_path}")
        
        return True
    
    except Exception as e:
        print(f"  ✗ Error processing {input_path.name}: {e}")
        import traceback
        traceback.print_exc()
        return False


def process_directory(input_dir, output_dir, num_points=1000000, method='uniform', formats=None):
    """Process all mesh files in a directory."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if formats is None:
        formats = ['obj', 'stl', 'ply']
    else:
        formats = [fmt.lower().strip() for fmt in formats.split(',')]
    
    # Find all mesh files
    mesh_files = []
    for fmt in formats:
        mesh_files.extend(sorted(input_dir.glob(f'*.{fmt}')))
        mesh_files.extend(sorted(input_dir.glob(f'*.{fmt.upper()}')))
    
    if not mesh_files:
        print(f"No mesh files found in {input_dir} with formats: {', '.join(formats)}")
        return 0
    
    print(f"Found {len(mesh_files)} mesh file(s)")
    print(f"Output directory: {output_dir}\n")
    
    success_count = 0
    for mesh_file in tqdm(mesh_files, desc="Processing"):
        output_file = output_dir / f"{mesh_file.stem}.ply"
        if process_single_file(mesh_file, output_file, num_points, method):
            success_count += 1
    
    print(f"\n{'='*50}")
    print(f"Completed: {success_count}/{len(mesh_files)} files processed successfully")
    return success_count


def main():
    parser = argparse.ArgumentParser(
        description='Batch convert mesh files to point clouds',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Single file or directory mode
    parser.add_argument('--input', type=str, help='Single input mesh file')
    parser.add_argument('--output', type=str, help='Single output point cloud file')
    parser.add_argument('--input_dir', type=str, help='Input directory with mesh files')
    parser.add_argument('--output_dir', type=str, help='Output directory for point clouds')
    
    # Processing parameters
    parser.add_argument('--num_points', type=int, default=1000000,
                       help='Number of points to sample from mesh (default: 1000000)')
    parser.add_argument('--method', type=str, choices=['uniform', 'poisson'], 
                       default='uniform',
                       help='Sampling method (default: uniform)')
    parser.add_argument('--formats', type=str, default='obj,stl,ply',
                       help='Input mesh formats to process, comma-separated (default: obj,stl,ply)')
    
    args = parser.parse_args()
    
    # Validate libraries
    if not HAS_OPEN3D and not HAS_TRIMESH:
        raise RuntimeError("Please install open3d or trimesh: pip install open3d trimesh")
    
    print("Mesh to Point Cloud Converter")
    print(f"Using libraries: open3d={HAS_OPEN3D}, trimesh={HAS_TRIMESH}\n")
    
    # Process single file or directory
    if args.input and args.output:
        process_single_file(args.input, args.output, args.num_points, args.method)
    elif args.input_dir and args.output_dir:
        process_directory(args.input_dir, args.output_dir, args.num_points, args.method, args.formats)
    else:
        print("Error: Specify either (--input and --output) or (--input_dir and --output_dir)")
        print("\nExample usage:")
        print("  python tools/mesh_to_pointcloud.py --input mesh.obj --output cloud.ply")
        print("  python tools/mesh_to_pointcloud.py --input_dir ./meshes --output_dir ./clouds")
        parser.print_help()


if __name__ == '__main__':
    main()
