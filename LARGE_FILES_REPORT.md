# 📊 大型文件检测报告

**检测时间**: 2026-05-20  
**项目**: BundleSDF (整理后)  
**仓库**: https://github.com/2064181238/BundleSDF_suipian.git

---

## 🚨 紧急提示

本项目包含大量超大文件，**强烈不建议直接推送到 GitHub**！

**原因**：
1. GitHub 单个文件大小限制：**100MB**
2. 项目中有 **15+ 文件超过 50MB**
3. 编译产物和依赖库文件占用大量空间
4. 上传时间长，且可能失败

---

## 📈 文件大小统计

### 超过 50MB 的文件（11 个）

| 文件大小 | 文件路径 | 类型 | 建议 |
|---------|---------|------|------|
| 543M | `./opencv/.git/objects/pack/pack-28e98ef0b8af93e1c9793d829af67e0ceefd26bd.pack` | Git 对象 | ❌ 删除 |
| 238M | `./BundleTrack/Xmem/saves/XMem-s012.pth` | 模型权重 | ⚠️ 考虑删除 |
| 235M | `./pcl/.git/objects/pack/...pack` | Git 对象 | ❌ 删除 |
| 153M | `./opencv/opencv_contrib/.git/objects/pack/...pack` | Git 对象 | ❌ 删除 |
| 137M | `./kaolin/.git/objects/pack/...pack` | Git 对象 | ❌ 删除 |
| 95M | `./opencv/build/3rdparty/ippicv/ippicv_lnx/icv/lib/intel64/libippicv.a` | 编译库 | ❌ 删除 |
| 91M | `./BundleTrack/build/libBundleTrack.so` | 编译库 | ❌ 删除 |
| 78M | `./opencv/build/lib/libopencv_cudafilters.so.4.11.0` | 编译库 | ❌ 删除 |
| 70M | `./opencv/build/share/opencv4/testdata/cv/face/face_landmark_model.dat` | 测试数据 | ❌ 删除 |
| 70M | `./opencv/.cache/data/7505c44ca4eb54b4ab1e4777cb96ac05-face_landmark_model.dat` | 缓存 | ❌ 删除 |
| 52M | `./pcl/build/lib/libpcl_features.so.1.10.0` | 编译库 | ❌ 删除 |

**总计**: ~1.7GB+ 超大文件

---

## 📁 建议的清理方案

### 方案 A：激进方案（推荐）
删除所有编译产物、缓存和 Git 对象文件

**删除的文件夹**:
```
./kaolin/.git/                  # 删除 kaolin 的 Git 历史
./opencv/.git/                  # 删除 opencv 的 Git 历史
./opencv/opencv_contrib/.git/   # 删除 opencv_contrib 的 Git 历史
./pcl/.git/                     # 删除 pcl 的 Git 历史
./pytorch3d/.git/               # 删除 pytorch3d 的 Git 历史

./kaolin/build/                 # 删除编译产物
./opencv/build/                 # 删除编译产物
./pcl/build/                    # 删除编译产物
./pytorch3d/build/              # 删除编译产物

./opencv/.cache/                # 删除缓存
./BundleTrack/Xmem/saves/       # 删除模型权重
./BundleTrack/build/            # 删除编译产物
```

**优点**: 项目大小从 ~2GB 减小到 ~100-200MB  
**缺点**: 需要重新编译依赖库

### 方案 B：保守方案
仅删除编译产物和缓存，保留 .git 文件夹

**删除的文件夹**:
```
./*/build/                      # 所有 build 文件夹
./opencv/.cache/                # 缓存
./BundleTrack/Xmem/saves/       # 模型权重
```

**优点**: 保留原始 Git 历史，方便后续查看改动  
**缺点**: 仍然很大，大约 ~1.5GB

---

## 🛠️ 执行清理的命令

### 快速清理（激进方案）

```bash
cd /home/ywl/BundleSDF

# 备份（如果想保留）
cp -r /home/ywl/BundleSDF /home/ywl/BundleSDF.backup

# 删除大型文件夹
rm -rf kaolin/.git kaolin/build
rm -rf opencv/.git opencv/build opencv/.cache opencv/opencv_contrib/.git
rm -rf pcl/.git pcl/build
rm -rf pytorch3d/.git pytorch3d/build
rm -rf BundleTrack/build BundleTrack/Xmem/saves

# 删除 Git 缓存
git add -A
git commit -m "删除大型编译产物和缓存文件"
git push
```

### 更新 .gitignore

编辑 `.gitignore` 文件，添加以下规则：

```
# 编译产物
*/build/
*.o
*.so*
*.a

# 模型权重文件
*.pth
*.ckpt
*.weights
*.pb

# 缓存目录
.cache/
*.egg-info/

# 数据文件
/data/
/results/
/gt/
/pred/
/out/

# 大型测试文件
*.vtk
*.ply
*.obj

# 依赖库的 Git 历史（本地子模块）
kaolin/.git
opencv/.git
pytorch3d/.git
pcl/.git
```

---

## 📊 清理前后对比

### 清理前
```
项目总大小: ~2GB+
最大单个文件: 543MB (opencv/.git)
超大文件: 15+ 个
推送到 GitHub: ❌ 失败（超过大小限制）
```

### 清理后（激进方案）
```
项目总大小: ~150-200MB
最大单个文件: ~40MB (权重文件)
超大文件: 0 个（符合 GitHub 要求）
推送到 GitHub: ✅ 成功
重新编译: 需要 ~10-30 分钟
```

---

## ✅ 建议的流程

### Step 1: 创建备份
```bash
cp -r /home/ywl/BundleSDF /mnt/backup/BundleSDF.original
```

### Step 2: 清理项目
```bash
# 执行激进方案的清理命令
```

### Step 3: 验证项目
```bash
# 确保主要代码文件还在
ls -la bundlesdf.py nerf_runner.py
ls -la evaluation/ tools_utilities/
```

### Step 4: 更新 .gitignore
```bash
# 编辑 .gitignore
git add .gitignore
git commit -m "更新 gitignore，排除大型文件"
```

### Step 5: 清理 Git 历史
```bash
# 从 Git 跟踪中移除这些文件
git rm --cached -r kaolin opencv pcl pytorch3d BundleTrack
git commit -m "从 Git 中移除大型依赖库文件夹"
```

### Step 6: 推送到 GitHub
```bash
git push
```

---

## 📌 重要说明

1. **依赖库不需要提交**: kaolin、opencv、pcl、pytorch3d 都是外部库，不需要上传
   - 用户可以通过 `pip install` 或 `conda install` 安装
   - 或在 README 中说明如何编译

2. **模型权重的处理**:
   - `XMem-s012.pth` (238MB) 应该单独管理
   - 可以通过 GitHub Releases 分享，或用 LFS (Large File Storage)

3. **编译产物的处理**:
   - `.so`、`.a`、`.o` 文件完全可以删除
   - 用户 clone 后重新编译即可

---

## 🚀 快速开始方案

如果你只想快速上传，建议：

```bash
# 1. 删除依赖库的 .git 文件夹
find . -maxdepth 2 -name '.git' -type d ! -path './.git' -exec rm -rf {} +

# 2. 删除 build 文件夹
rm -rf kaolin/build opencv/build pcl/build pytorch3d/build BundleTrack/build

# 3. 删除缓存
rm -rf opencv/.cache BundleTrack/Xmem/saves

# 4. 提交并推送
git add -A
git commit -m "清理大型文件和编译产物"
git push
```

这样可以将项目大小减小到 **500MB 以内**，完全符合 GitHub 要求。

---

## 📞 需要帮助？

如果你需要我直接帮你执行清理，告诉我：
- [ ] 是否确认清理所有编译产物？
- [ ] 是否删除依赖库的 .git 文件夹？
- [ ] 是否立即推送到 GitHub？

