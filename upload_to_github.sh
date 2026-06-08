#!/bin/bash

# BundleSDF 上传到 GitHub 脚本
# 使用方法: bash upload_to_github.sh <github_username> <repo_name>

set -e  # 遇到错误立即退出

if [ $# -lt 2 ]; then
    echo "❌ 参数不足"
    echo ""
    echo "使用方法:"
    echo "  bash upload_to_github.sh <github_username> <repo_name>"
    echo ""
    echo "示例:"
    echo "  bash upload_to_github.sh myusername BundleSDF-customized"
    echo ""
    exit 1
fi

GITHUB_USER="$1"
REPO_NAME="$2"
REPO_URL="https://github.com/${GITHUB_USER}/${REPO_NAME}.git"

echo "=========================================="
echo "BundleSDF GitHub 上传工具"
echo "=========================================="
echo ""
echo "📝 配置信息:"
echo "   GitHub 用户: $GITHUB_USER"
echo "   仓库名称: $REPO_NAME"
echo "   仓库 URL: $REPO_URL"
echo ""

# 确认开始
read -p "按 Enter 继续，或按 Ctrl+C 取消..."

echo ""
echo "第 1 步：检查 Git 配置..."
if git config user.name | grep -q .; then
    echo "✓ 已配置用户: $(git config user.name)"
else
    echo "❌ 未配置 Git 用户信息"
    echo "请先配置:"
    echo "  git config --global user.name '你的名字'"
    echo "  git config --global user.email '你的邮箱'"
    exit 1
fi

echo ""
echo "第 2 步：修改远程仓库地址..."
git remote remove origin 2>/dev/null || true
git remote add origin "$REPO_URL"
echo "✓ 已添加远程仓库: origin -> $REPO_URL"

echo ""
echo "第 3 步：检查并暂存更改..."
git status
read -p "上面是否为你想要提交的更改？(y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "❌ 已取消"
    exit 1
fi

echo ""
echo "第 4 步：添加所有文件..."
git add -A
echo "✓ 已暂存所有更改"

echo ""
echo "第 5 步：提交更改..."
git commit -m "refactor: 优化项目结构

- 创建 evaluation/ 文件夹，集中所有点云评估脚本
- 创建 tools_utilities/ 文件夹，集中所有工具脚本  
- 删除冗余的 .md 说明文档
- 新增统一的 README.md 和 ORGANIZATION_SUMMARY.txt
- 文件整理完成，项目结构更清晰
"
echo "✓ 已提交更改"

echo ""
echo "第 6 步：推送到 GitHub..."
git push -u origin master
echo "✓ 已推送到 GitHub"

echo ""
echo "=========================================="
echo "✅ 上传完成！"
echo "=========================================="
echo ""
echo "📌 请访问以下链接查看你的仓库:"
echo "   https://github.com/${GITHUB_USER}/${REPO_NAME}"
echo ""
echo "如有问题，请查看 UPLOAD_TO_GITHUB.md 文件获取帮助"
echo ""
