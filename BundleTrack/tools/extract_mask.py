#!/usr/bin/env python3
"""
从 RGB 分割图中提取单通道二值 mask。
将 seg/ 下的彩色分割图转换为 mask/ 下的灰度 mask（0 为背景，255 为前景）。
"""

import os
import sys
import glob

SEG_DIR = "/home/ywl/BundleSDF/data/orbit_xz/seg"
OUT_DIR = "/home/ywl/BundleSDF/data/orbit_xz/mask"


def extract_mask_pil(img_path, out_path):
    from PIL import Image
    import numpy as np

    img = Image.open(img_path).convert("RGB")
    arr = np.array(img)
    # 非黑色像素视为前景
    mask = ((arr[:, :, 0] > 0) | (arr[:, :, 1] > 0) | (arr[:, :, 2] > 0)).astype(np.uint8) * 255
    Image.fromarray(mask, mode="L").save(out_path)


def extract_mask_cv2(img_path, out_path):
    import cv2
    import numpy as np

    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图片: {img_path}")
    # 非黑色像素视为前景
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)
    cv2.imwrite(out_path, mask)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 自动选择可用的图像库
    try:
        import cv2
        extract_fn = extract_mask_cv2
        print("使用 OpenCV (cv2)")
    except ImportError:
        try:
            from PIL import Image
            extract_fn = extract_mask_pil
            print("使用 Pillow (PIL)")
        except ImportError:
            print("错误：未找到 cv2 或 Pillow，请先安装其中之一。")
            print("  pip install opencv-python")
            print("  或")
            print("  pip install Pillow")
            sys.exit(1)

    pattern = os.path.join(SEG_DIR, "*.png")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"未找到图片: {pattern}")
        sys.exit(1)

    print(f"共找到 {len(files)} 张图片，开始提取 mask...")
    for f in files:
        basename = os.path.basename(f)
        out_path = os.path.join(OUT_DIR, basename)
        extract_fn(f, out_path)
        print(f"  {basename} -> {out_path}")

    print("完成！")


if __name__ == "__main__":
    main()
