import os
from pathlib import Path
from PIL import Image
import numpy as np

def main():
    base_dir = Path('/home/ywl/BundleSDF/data/weixing')
    rgb_dir = base_dir / 'rgb'
    depth_dir = base_dir / 'depth'
    mask_dir = base_dir / 'masks'
    rgb_seg_dir = base_dir / 'rgb_seg'
    depth_seg_dir = base_dir / 'depth_seg'

    rgb_seg_dir.mkdir(exist_ok=True)
    depth_seg_dir.mkdir(exist_ok=True)

    mask_files = sorted(mask_dir.glob('*.png'))

    for mask_path in mask_files:
        stem = mask_path.stem
        rgb_path = rgb_dir / f'{stem}.png'
        depth_path = depth_dir / f'{stem}.png'

        if not rgb_path.exists():
            print(f'Warning: RGB not found for {stem}, skipping.')
            continue
        if not depth_path.exists():
            print(f'Warning: depth not found for {stem}, skipping.')
            continue

        mask = np.array(Image.open(mask_path).convert('L'))
        mask_bool = mask > 0

        # Process RGB
        rgb = np.array(Image.open(rgb_path).convert('RGB'))
        rgb_seg = rgb.copy()
        rgb_seg[~mask_bool] = 0
        Image.fromarray(rgb_seg).save(rgb_seg_dir / f'{stem}.png')

        # Process depth (16-bit grayscale)
        depth = np.array(Image.open(depth_path))
        depth_seg = depth.copy()
        depth_seg[~mask_bool] = 0
        Image.fromarray(depth_seg).save(depth_seg_dir / f'{stem}.png')

        print(f'Segmented: {stem}')

    print('Done.')

if __name__ == '__main__':
    main()
