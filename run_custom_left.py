# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.

from bundlesdf import *
import argparse
import os,sys
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(code_dir)
from segmentation_utils import Segmenter


class SimpleLeftReader:
  def __init__(self, left_dir, depth_dir, K_file=None, mask_dir=None, shorter_side=480, downscale=1):
    self.left_dir = left_dir
    self.depth_dir = depth_dir
    self.mask_dir = mask_dir
    self.left_files = sorted([os.path.join(left_dir,f) for f in os.listdir(left_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))])
    self.depth_files = sorted([os.path.join(depth_dir,f) for f in os.listdir(depth_dir) if f.lower().endswith(('.png','.jpg','.npy'))])
    # align by name where possible
    # if counts differ, pair by index
    self.color_files = self.left_files
    self.id_strs = [os.path.splitext(os.path.basename(x))[0] for x in self.color_files]
    self.shorter_side = shorter_side
    self.downscale = downscale
    self.K = np.eye(3)
    if K_file is not None and os.path.exists(K_file):
      try:
        self.K = np.loadtxt(K_file).reshape(3,3)
      except Exception:
        logging.warning(f'Failed to read K from {K_file}, using identity')

  def get_depth(self, idx):
    if idx < len(self.depth_files):
      depth_file = self.depth_files[idx]
    else:
      # fallback try matching by name
      base = os.path.basename(self.color_files[idx])
      depth_file = os.path.join(self.depth_dir, base)
    d = imageio.imread(depth_file)
    if d.dtype == np.uint16:
      d = d.astype(np.float32)/1000.0
    else:
      d = d.astype(np.float32)
    return d

  def get_mask(self, idx):
    if self.mask_dir is not None:
      mask_file = os.path.join(self.mask_dir, os.path.basename(self.color_files[idx]))
      if os.path.exists(mask_file):
        m = imageio.imread(mask_file)
        if m.ndim==3:
          m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
        return m
    # default mask: valid depth
    d = self.get_depth(idx)
    m = (d>0).astype(np.uint8)*255
    return m


def run_one_video_left(left_dir, depth_dir, K_file=None, mask_dir=None, out_folder='/tmp/bundlesdf_left', use_segmenter=False, use_gui=True, stride=1, video_dir=None):
  set_seed(0)

  os.system(f'rm -rf {out_folder} && mkdir -p {out_folder}')

  cfg_bundletrack = yaml.load(open(f"{code_dir}/BundleTrack/config_ho3d.yml",'r'))
  cfg_bundletrack['SPDLOG'] = int(args.debug_level)
  cfg_bundletrack['depth_processing']["percentile"] = 95
  cfg_bundletrack['erode_mask'] = 3
  cfg_bundletrack['depth_processing']['zfar'] = 10.0
  cfg_bundletrack['debug_dir'] = out_folder+'/'
  cfg_bundletrack['bundle']['max_BA_frames'] = 10
  cfg_bundletrack['bundle']['max_optimized_feature_loss'] = 0.03
  cfg_bundletrack['feature_corres']['max_dist_neighbor'] = 0.02
  cfg_bundletrack['feature_corres']['max_normal_neighbor'] = 30
  cfg_bundletrack['feature_corres']['max_dist_no_neighbor'] = 0.01
  cfg_bundletrack['feature_corres']['max_normal_no_neighbor'] = 20
  cfg_bundletrack['feature_corres']['map_points'] = True
  cfg_bundletrack['feature_corres']['resize'] = 400
  cfg_bundletrack['feature_corres']['rematch_after_nerf'] = True
  cfg_bundletrack['keyframe']['min_rot'] = 10
  # make keyframe selection more permissive when motion is small
  cfg_bundletrack['keyframe']['min_rot'] = 1
  cfg_bundletrack['ransac']['inlier_dist'] = 0.01
  cfg_bundletrack['ransac']['inlier_normal_angle'] = 20
  cfg_bundletrack['ransac']['max_trans_neighbor'] = 0.02
  cfg_bundletrack['ransac']['max_rot_deg_neighbor'] = 30
  cfg_bundletrack['ransac']['max_trans_no_neighbor'] = 0.01
  cfg_bundletrack['ransac']['max_rot_no_neighbor'] = 10
  cfg_bundletrack['p2p']['max_dist'] = 0.02
  cfg_bundletrack['p2p']['max_normal_angle'] = 45
  cfg_track_dir = f'{out_folder}/config_bundletrack.yml'
  yaml.dump(cfg_bundletrack, open(cfg_track_dir,'w'))

  cfg_nerf = yaml.load(open(f"{code_dir}/config.yml",'r'))
  cfg_nerf['continual'] = True
  cfg_nerf['trunc_start'] = 0.01
  cfg_nerf['trunc'] = 0.01
  cfg_nerf['mesh_resolution'] = 0.005
  cfg_nerf['down_scale_ratio'] = 1
  cfg_nerf['fs_sdf'] = 0.1
  cfg_nerf['far'] = cfg_bundletrack['depth_processing']["zfar"]
  cfg_nerf['datadir'] = f"{cfg_bundletrack['debug_dir']}/nerf_with_bundletrack_online"
  cfg_nerf['notes'] = ''
  cfg_nerf['expname'] = 'nerf_with_bundletrack_online'
  cfg_nerf['save_dir'] = cfg_nerf['datadir']
  cfg_nerf_dir = f'{out_folder}/config_nerf.yml'
  yaml.dump(cfg_nerf, open(cfg_nerf_dir,'w'))

  if use_segmenter:
    segmenter = Segmenter()

  tracker = BundleSdf(cfg_track_dir=cfg_track_dir, cfg_nerf_dir=cfg_nerf_dir, start_nerf_keyframes=5, use_gui=use_gui)

  reader = SimpleLeftReader(left_dir=left_dir, depth_dir=depth_dir, K_file=K_file, mask_dir=mask_dir, shorter_side=480)

  # runtime debug info to help diagnose missing keyframes/reconstruction
  logging.info(f"run_one_video_left: left_dir={left_dir}, depth_dir={depth_dir}, K_file={K_file}, mask_dir={mask_dir}")
  logging.info(f"Found {len(reader.color_files)} left images and {len(reader.depth_files)} depth files")
  if len(reader.color_files)==0:
    raise RuntimeError(f"No left images found in {left_dir}")
  try:
    logging.info(f"Camera K:\n{reader.K}")
  except Exception:
    logging.warning("Failed to print K")


  for i in range(0,len(reader.color_files),stride):
    color_file = reader.color_files[i]
    color_gray = cv2.imread(color_file, cv2.IMREAD_GRAYSCALE)
    # convert grayscale to BGR to keep downstream code unchanged
    color = cv2.cvtColor(color_gray, cv2.COLOR_GRAY2BGR)
    H0, W0 = color.shape[:2]
    depth = reader.get_depth(i)
    depth = depth.astype(np.float32)
    if i==0:
      logging.info(f"Depth sample stats min={np.nanmin(depth):.4f}, max={np.nanmax(depth):.4f}, mean={np.nanmean(depth):.4f}")
    H,W = depth.shape[:2]
    color = cv2.resize(color, (W,H), interpolation=cv2.INTER_NEAREST)
    depth = cv2.resize(depth, (W,H), interpolation=cv2.INTER_NEAREST)
    if i==0:
      mask = reader.get_mask(0)
      mask = cv2.resize(mask, (W,H), interpolation=cv2.INTER_NEAREST)
      if use_segmenter:
        mask = segmenter.run(color_file.replace('rgb','masks'))
        if mask.ndim == 3:
          mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        mask = cv2.resize(mask, (W,H), interpolation=cv2.INTER_NEAREST)
    else:
      if use_segmenter:
        mask = segmenter.run(color_file.replace('rgb','masks'))
        if mask.ndim == 3:
          mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        mask = cv2.resize(mask, (W,H), interpolation=cv2.INTER_NEAREST)
      else:
        mask = reader.get_mask(i)
        mask = cv2.resize(mask, (W,H), interpolation=cv2.INTER_NEAREST)

    if cfg_bundletrack['erode_mask']>0:
      kernel = np.ones((cfg_bundletrack['erode_mask'], cfg_bundletrack['erode_mask']), np.uint8)
      mask = cv2.erode(mask.astype(np.uint8), kernel)

    id_str = reader.id_strs[i]
    pose_in_model = np.eye(4)

    K = reader.K.copy()

    tracker.run(color, depth, K, id_str, mask=mask, occ_mask=None, pose_in_model=pose_in_model)

  tracker.on_finish()

  # pass original video_dir (root) to global nerf reader so it can find cam_K.txt and color images
  run_one_video_global_nerf(out_folder=out_folder, video_dir=(video_dir if video_dir is not None else os.path.dirname(left_dir)))


def run_one_video_global_nerf(out_folder='/home/bowen/debug/bundlesdf_scan_coffee_415', video_dir=None):
  set_seed(0)

  out_folder += '/'   #!NOTE there has to be a / in the end

  cfg_bundletrack = yaml.load(open(f"{out_folder}/config_bundletrack.yml",'r'))
  cfg_bundletrack['debug_dir'] = out_folder
  cfg_track_dir = f"{out_folder}/config_bundletrack.yml"
  yaml.dump(cfg_bundletrack, open(cfg_track_dir,'w'))

  cfg_nerf = yaml.load(open(f"{out_folder}/config_nerf.yml",'r'))
  cfg_nerf['n_step'] = 2000
  cfg_nerf['N_samples'] = 64
  cfg_nerf['N_samples_around_depth'] = 256
  cfg_nerf['first_frame_weight'] = 1
  cfg_nerf['down_scale_ratio'] = 1
  cfg_nerf['finest_res'] = 256
  cfg_nerf['num_levels'] = 16
  cfg_nerf['mesh_resolution'] = 0.002
  cfg_nerf['n_train_image'] = 500
  cfg_nerf['fs_sdf'] = 0.1
  cfg_nerf['frame_features'] = 2
  cfg_nerf['rgb_weight'] = 100

  cfg_nerf['i_img'] = np.inf
  cfg_nerf['i_mesh'] = cfg_nerf['i_img']
  cfg_nerf['i_nerf_normals'] = cfg_nerf['i_img']
  cfg_nerf['i_save_ray'] = cfg_nerf['i_img']

  cfg_nerf['datadir'] = f"{out_folder}/nerf_with_bundletrack_online"
  cfg_nerf['save_dir'] = copy.deepcopy(cfg_nerf['datadir'])

  os.makedirs(cfg_nerf['datadir'],exist_ok=True)

  cfg_nerf_dir = f"{cfg_nerf['datadir']}/config.yml"
  yaml.dump(cfg_nerf, open(cfg_nerf_dir,'w'))

  # prepare a video_dir that matches YcbineoatReader expectation (has an 'rgb' subfolder)
  use_root = (video_dir if video_dir is not None else args.video_dir)
  rgb_dir = os.path.join(use_root, 'rgb')
  tmp_dir = None
  if not (os.path.isdir(rgb_dir) and len(sorted(glob.glob(f"{rgb_dir}/*.png")))>0):
    # try to find any subdirectory with pngs under use_root
    found_dir = None
    for name in ['left','color','images','frames','rgb']:
      cand = os.path.join(use_root, name)
      if os.path.isdir(cand) and len(sorted(glob.glob(f"{cand}/*.png")))>0:
        found_dir = cand
        break
    # if not found, search immediate children for pngs
    if found_dir is None:
      for entry in sorted(os.listdir(use_root)):
        cand = os.path.join(use_root, entry)
        if os.path.isdir(cand) and len(sorted(glob.glob(f"{cand}/*.png")))>0:
          found_dir = cand
          break
    if found_dir is not None:
      # create temp dir with rgb symlink to found_dir and copy cam_K.txt if exists
      import tempfile, shutil
      tmp_dir = tempfile.mkdtemp(prefix='bundlesdf_tmp_')
      os.symlink(os.path.abspath(found_dir), os.path.join(tmp_dir, 'rgb'))
      src_k = os.path.join(use_root, 'cam_K.txt')
      if os.path.exists(src_k):
        try:
          shutil.copy(src_k, os.path.join(tmp_dir, 'cam_K.txt'))
        except Exception:
          pass
      # try to find a matching depth directory (share basenames with rgb)
      try:
        img_names = [os.path.basename(p) for p in sorted(glob.glob(f"{found_dir}/*.png"))]
        cand_dirs = [os.path.join(use_root, 'depth'), os.path.join(use_root, 'depths')]
        for entry in sorted(os.listdir(use_root)):
          cand = os.path.join(use_root, entry)
          if os.path.isdir(cand) and cand not in cand_dirs:
            cand_dirs.append(cand)
        best_depth = None
        best_count = 0
        for cand in cand_dirs:
          try:
            count = sum(1 for name in img_names if os.path.exists(os.path.join(cand, name)))
          except Exception:
            count = 0
          if count > best_count:
            best_count = count
            best_depth = cand
        if best_depth is not None and best_count > 0:
          try:
            os.symlink(os.path.abspath(best_depth), os.path.join(tmp_dir, 'depth'))
          except Exception:
            pass
      except Exception:
        pass
      use_root_for_reader = tmp_dir
    else:
      # fallback: use use_root directly
      use_root_for_reader = use_root
  else:
    use_root_for_reader = use_root

  reader = YcbineoatReader(video_dir=use_root_for_reader, downscale=1)

  tracker = BundleSdf(cfg_track_dir=cfg_track_dir, cfg_nerf_dir=cfg_nerf_dir, start_nerf_keyframes=5)
  tracker.cfg_nerf = cfg_nerf
  tracker.run_global_nerf(reader=reader, get_texture=True, tex_res=512)
  tracker.on_finish()

  print(f"Done")


def draw_pose():
  K = np.loadtxt(f'{args.out_folder}/cam_K.txt').reshape(3,3)
  color_files = sorted(glob.glob(f'{args.out_folder}/color/*'))
  mesh = trimesh.load(f'{args.out_folder}/textured_mesh.obj')
  to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
  bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)
  out_dir = f'{args.out_folder}/pose_vis'
  os.makedirs(out_dir, exist_ok=True)
  logging.info(f"Saving to {out_dir}")
  for color_file in color_files:
    color = imageio.imread(color_file)
    pose = np.loadtxt(color_file.replace('.png','.txt').replace('color','ob_in_cam'))
    pose = pose@np.linalg.inv(to_origin)
    vis = draw_posed_3d_box(K, color, ob_in_cam=pose, bbox=bbox, line_color=(255,255,0))
    id_str = os.path.basename(color_file).replace('.png','')
    imageio.imwrite(f'{out_dir}/{id_str}.png', vis)


if __name__=="__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument('--mode', type=str, default="run_video", help="run_video/global_refine/draw_pose")
  parser.add_argument('--video_dir', type=str, default="/home/ywl/3dcv/paper/xiaorong/sgbm/tiaocan/huojian/", help='root folder containing left/depth/K/masks')
  parser.add_argument('--left_dir', type=str, default=None, help='directory containing left-eye grayscale images (overrides video_dir)')
  parser.add_argument('--depth_dir', type=str, default=None, help='directory containing depth maps (overrides video_dir)')
  parser.add_argument('--K_file', type=str, default=None, help='text file containing 3x3 intrinsics')
  parser.add_argument('--mask_dir', type=str, default=None, help='optional masks directory')
  parser.add_argument('--out_folder', type=str, default="/home/ywl/3dcv/paper/xiaorong/sgbm/tiaocan/huojian/results")
  parser.add_argument('--use_segmenter', type=int, default=0)
  parser.add_argument('--use_gui', type=int, default=1)
  parser.add_argument('--stride', type=int, default=1, help='interval of frames to run; 1 means using every frame')
  parser.add_argument('--debug_level', type=int, default=2, help='higher means more logging')
  args = parser.parse_args()

  # derive left/depth/K/mask paths from video_dir when not provided
  video_dir = args.video_dir
  left_dir = args.left_dir if args.left_dir is not None else os.path.join(video_dir, 'left')
  if not os.path.exists(left_dir):
    alt = os.path.join(video_dir, 'rgb')
    if os.path.exists(alt):
      left_dir = alt
    elif os.path.exists(video_dir):
      # fallback to video_dir itself
      left_dir = video_dir

  depth_dir = args.depth_dir if args.depth_dir is not None else os.path.join(video_dir, 'depth')
  if not os.path.exists(depth_dir):
    alt = os.path.join(video_dir, 'depths')
    if os.path.exists(alt):
      depth_dir = alt

  K_file = args.K_file if args.K_file is not None else os.path.join(video_dir, 'cam_K.txt')
  if K_file is not None and not os.path.exists(K_file):
    K_file = None

  mask_dir = args.mask_dir if args.mask_dir is not None else os.path.join(video_dir, 'masks')
  if mask_dir is not None and not os.path.exists(mask_dir):
    mask_dir = None

  if args.mode=='run_video':
    run_one_video_left(left_dir=left_dir, depth_dir=depth_dir, K_file=K_file, mask_dir=mask_dir, out_folder=args.out_folder, use_segmenter=args.use_segmenter, use_gui=args.use_gui, stride=args.stride, video_dir=video_dir)
  elif args.mode=='global_refine':
    run_one_video_global_nerf(out_folder=args.out_folder)
  elif args.mode=='draw_pose':
    draw_pose()
  else:
    raise RuntimeError
