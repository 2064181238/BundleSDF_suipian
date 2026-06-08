#!/bin/bash

# BundleSDF 清理大型文件脚本
# 用途: 删除编译产物和缓存，准备上传到 GitHub

set -e

echo "=========================================="
echo "BundleSDF 大型文件清理工具"
echo "=========================================="
echo ""
echo "⚠️  警告: 本脚本将删除以下内容:"
echo "  • 依赖库的 .git 文件夹"
echo "  • 编译产物 (build/ 文件夹)"
echo "  • 缓存文件"
echo ""
echo "清理后项目大小将从 ~2GB 减少到 ~500MB"
echo ""
read -p "确认继续？(y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "❌ 已取消"
    exit 1
fi

cd /home/ywl/BundleSDF

echo ""
echo "第 1 步：创建备份..."
if [ ! -d "/home/ywl/BundleSDF.backup" ]; then
    cp -r /home/ywl/BundleSDF /home/ywl/BundleSDF.backup
    echo "✓ 备份完成: /home/ywl/BundleSDF.backup"
else
    echo "✓ 备份已存在，跳过"
fi

echo ""
echo "第 2 步：删除依赖库的 .git 文件夹..."
find . -maxdepth 2 -name '.git' -type d ! -path './.git' -exec rm -rf {} + 2>/dev/null || true
echo "✓ 已删除子模块 .git 文件夹"

echo ""
echo "第 3 步：删除 build 文件夹..."
rm -rf kaolin/build 2>/dev/null || true
rm -rf opencv/build 2>/dev/null || true
rm -rf pcl/build 2>/dev/null || true
rm -rf pytorch3d/build 2>/dev/null || true
rm -rf BundleTrack/build 2>/dev/null || true
echo "✓ 已删除所有 build 文件夹"

echo ""
echo "第 4 步：删除缓存文件..."
rm -rf opencv/.cache 2>/dev/null || true
rm -rf BundleTrack/Xmem/saves 2>/dev/null || true
echo "✓ 已删除缓存文件"

echo ""
echo "第 5 步：验证主要文件..."
if [ -f "bundlesdf.py" ] && [ -d "evaluation/" ] && [ -d "tools_utilities/" ]; then
    echo "✓ 主要文件完整"
else
    echo "❌ 主要文件缺失！"
    exit 1
fi

echo ""
echo "第 6 步：检查项目大小..."
PROJECT_SIZE=$(du -sh . | cut -f1)
echo "✓ 清理后项目大小: $PROJECT_SIZE"

echo ""
echo "第 7 步：更新 Git 状态..."
git status --short | head -20
echo ""

echo "=========================================="
echo "✅ 清理完成！"
echo "=========================================="
echo ""
echo "后续步骤:"
echo "  1. 查看 LARGE_FILES_REPORT.md 了解详细信息"
echo "  2. 编辑 .gitignore 添加排除规则"
echo "  3. 执行 git add -A && git commit && git push"
echo ""
echo "命令:"
echo "  git add -A"
echo "  git commit -m '清理大型文件和编译产物'"
echo "  git push"
echo ""
