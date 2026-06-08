#!/usr/bin/env python3
"""
从 pose_ground_truth.csv 提取位姿并生成 BundleSDF 可用的矩阵文件。

说明：
- BundleSDF 中的 cam_K.txt 是相机内参（3x3），本脚本可以输出一个模板，
  但你需要根据实际相机标定结果手动修改其中的 fx, fy, cx, cy。
- csv 中包含的是外参（位姿），脚本默认按帧输出 4x4 变换矩阵到 ob_in_cam/ 目录下，
  文件名与 rgb/ 下的图片名保持一致，这是 BundleSDF 读取初始位姿的标准格式。
- 如果需要相机在世界坐标系下的位姿，可通过 --mode cam_in_world 输出到 cam_pose/。
"""

import argparse
import csv
import os
import numpy as np
from pathlib import Path


def quat_to_rot_matrix(qw, qx, qy, qz):
    """四元数 (w, x, y, z) 转 3x3 旋转矩阵。"""
    R = np.array([
        [1 - 2 * (qy ** 2 + qz ** 2), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx ** 2 + qz ** 2), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx ** 2 + qy ** 2)]
    ], dtype=np.float64)
    return R


def build_transform(px, py, pz, qw, qx, qy, qz):
    """由平移和四元数构造 4x4 齐次变换矩阵。"""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rot_matrix(qw, qx, qy, qz)
    T[:3, 3] = [px, py, pz]
    return T


def write_pose(out_dir, timestamp, T):
    """将 4x4 矩阵写入 <out_dir>/<timestamp>.txt。"""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{timestamp}.txt")
    np.savetxt(out_path, T, fmt='%.6f')
    print(f"  {out_path}")


def write_cam_k_template(out_path, fx=1000.0, fy=1000.0, cx=512.0, cy=512.0):
    """输出 3x3 内参矩阵模板。注意：请根据实际相机标定参数修改！"""
    K = np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)
    np.savetxt(out_path, K, fmt='%.6f')
    print(f"[WARN] cam_K.txt 是内参矩阵模板，请根据实际标定结果手动修改其中的 fx/fy/cx/cy！")
    print(f"  已写入: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="从 csv 位姿真值生成 BundleSDF 矩阵文件")
    parser.add_argument("--csv", type=str,
                        default="/home/ywl/BundleSDF/data/orbit_xz/pose_ground_truth.csv",
                        help="输入的 csv 文件路径")
    parser.add_argument("--out-dir", type=str,
                        default="/home/ywl/BundleSDF/data/orbit_xz",
                        help="输出目录")
    parser.add_argument("--mode", type=str, default="target_in_cam",
                        choices=["target_in_cam", "cam_in_world", "world_to_cam", "cam_k"],
                        help=("target_in_cam: 目标在相机下的位姿 -> ob_in_cam/ (BundleSDF 初始位姿); "
                              "cam_in_world: 相机在世界下的位姿 -> cam_pose/; "
                              "world_to_cam: 世界到相机的变换 -> cam_pose_inv/; "
                              "cam_k: 仅输出内参模板 cam_K.txt"))
    parser.add_argument("--fx", type=float, default=1000.0, help="内参 fx 默认值")
    parser.add_argument("--fy", type=float, default=1000.0, help="内参 fy 默认值")
    parser.add_argument("--cx", type=float, default=512.0, help="内参 cx 默认值 (图像宽/2)")
    parser.add_argument("--cy", type=float, default=512.0, help="内参 cy 默认值 (图像高/2)")
    args = parser.parse_args()

    if args.mode == "cam_k":
        write_cam_k_template(os.path.join(args.out_dir, "cam_K.txt"), args.fx, args.fy, args.cx, args.cy)
        return

    # 先输出内参模板（如果用户没有单独指定 cam_k，也顺便提醒一下）
    cam_k_path = os.path.join(args.out_dir, "cam_K.txt")
    if not os.path.exists(cam_k_path):
        write_cam_k_template(cam_k_path, args.fx, args.fy, args.cx, args.cy)
    else:
        print(f"[INFO] 已存在 {cam_k_path}，跳过内参模板生成")

    csv_file = Path(args.csv)
    if not csv_file.exists():
        raise FileNotFoundError(f"csv 文件不存在: {csv_file}")

    mode_to_dir = {
        "target_in_cam": "ob_in_cam",
        "cam_in_world": "cam_pose",
        "world_to_cam": "cam_pose_inv",
    }
    out_subdir = os.path.join(args.out_dir, mode_to_dir[args.mode])
    os.makedirs(out_subdir, exist_ok=True)

    print(f"\n读取: {csv_file}")
    print(f"模式: {args.mode} -> 输出到: {out_subdir}/")

    with open(csv_file, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = row["timestamp"].strip('"')

            if args.mode == "target_in_cam":
                px = float(row["target_spacecraft_in_camera_pos_x(m)"])
                py = float(row["target_spacecraft_in_camera_pos_y(m)"])
                pz = float(row["target_spacecraft_in_camera_pos_z(m)"])
                qw = float(row["target_spacecraft_in_camera_quat_w"])
                qx = float(row["target_spacecraft_in_camera_quat_x"])
                qy = float(row["target_spacecraft_in_camera_quat_y"])
                qz = float(row["target_spacecraft_in_camera_quat_z"])
                T = build_transform(px, py, pz, qw, qx, qy, qz)

            elif args.mode == "cam_in_world":
                px = float(row["camera_in_world_x(m)"])
                py = float(row["camera_in_world_y(m)"])
                pz = float(row["camera_in_world_z(m)"])
                qw = float(row["camera_in_world_quat_w"])
                qx = float(row["camera_in_world_quat_x"])
                qy = float(row["camera_in_world_quat_y"])
                qz = float(row["camera_in_world_quat_z"])
                T = build_transform(px, py, pz, qw, qx, qy, qz)

            elif args.mode == "world_to_cam":
                px = float(row["camera_in_world_x(m)"])
                py = float(row["camera_in_world_y(m)"])
                pz = float(row["camera_in_world_z(m)"])
                qw = float(row["camera_in_world_quat_w"])
                qx = float(row["camera_in_world_quat_x"])
                qy = float(row["camera_in_world_quat_y"])
                qz = float(row["camera_in_world_quat_z"])
                T_world_cam = build_transform(px, py, pz, qw, qx, qy, qz)
                T = np.linalg.inv(T_world_cam)

            write_pose(out_subdir, ts, T)

    print("\n完成！")
    if args.mode == "target_in_cam":
        print("提示：ob_in_cam/ 下的位姿文件可直接作为 BundleSDF 的初始物体位姿使用。")
    elif args.mode == "world_to_cam":
        print("提示：cam_pose_inv/ 是世界->相机的经典外参矩阵。")


if __name__ == "__main__":
    main()
