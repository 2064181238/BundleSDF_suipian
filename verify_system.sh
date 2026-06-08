#!/bin/bash
# 快速测试脚本 - 验证点云评估系统是否正常工作

echo "=================================="
echo "点云评估系统 - 快速验证脚本"
echo "=================================="
echo ""

cd /home/ywl/BundleSDF

# 检查 Python 环境
echo "✓ 检查 Python 环境..."
python --version
echo ""

# 检查必要的库
echo "✓ 检查依赖库..."
python -c "import open3d; print(f'  Open3D: OK')" 2>/dev/null || echo "  Open3D: ❌ 需要安装"
python -c "import trimesh; print(f'  Trimesh: OK')" 2>/dev/null || echo "  Trimesh: ❌ 需要安装"
python -c "import numpy; print(f'  NumPy: OK')" 2>/dev/null || echo "  NumPy: ❌ 需要安装"
python -c "import scipy; print(f'  SciPy: OK')" 2>/dev/null || echo "  SciPy: ❌ 需要安装"
python -c "import matplotlib; print(f'  Matplotlib: OK')" 2>/dev/null || echo "  Matplotlib: ⚠️ 可选（用于绘图）"
echo ""

# 检查脚本文件
echo "✓ 检查脚本文件..."
[ -f "tools/evaluate_point_cloud.py" ] && echo "  evaluate_point_cloud.py: ✓" || echo "  evaluate_point_cloud.py: ❌"
[ -f "tools/plot_metrics.py" ] && echo "  plot_metrics.py: ✓" || echo "  plot_metrics.py: ❌"
[ -f "tools/evaluation_examples.py" ] && echo "  evaluation_examples.py: ✓" || echo "  evaluation_examples.py: ❌"
echo ""

# 检查文档
echo "✓ 检查文档..."
[ -f "EVALUATION_GUIDE.md" ] && echo "  EVALUATION_GUIDE.md: ✓" || echo "  EVALUATION_GUIDE.md: ❌"
[ -f "QUICK_REFERENCE.md" ] && echo "  QUICK_REFERENCE.md: ✓" || echo "  QUICK_REFERENCE.md: ❌"
[ -f "PAPER_VISUALIZATION_GUIDE.md" ] && echo "  PAPER_VISUALIZATION_GUIDE.md: ✓" || echo "  PAPER_VISUALIZATION_GUIDE.md: ❌"
[ -f "UPGRADE_SUMMARY.md" ] && echo "  UPGRADE_SUMMARY.md: ✓" || echo "  UPGRADE_SUMMARY.md: ❌"
echo ""

# 显示帮助信息
echo "=================================="
echo "👉 快速开始命令"
echo "=================================="
echo ""
echo "1️⃣  查看快速参考（必读，2分钟）:"
echo "    cat QUICK_REFERENCE.md"
echo ""
echo "2️⃣  运行基础评估："
echo "    python tools/evaluate_point_cloud.py --help"
echo ""
echo "3️⃣  示例评估命令："
echo "    python tools/evaluate_point_cloud.py \\"
echo "      --pred results/box/mesh_cleaned.obj \\"
echo "      --gt data/box/gt.ply \\"
echo "      --coarse fpfh_ransac \\"
echo "      --fine icp_p2plane \\"
echo "      --out evaluation_output"
echo ""
echo "4️⃣  查看评估结果："
echo "    cat evaluation_output/evaluation_report.txt"
echo ""
echo "5️⃣  可视化热力图（推荐用CloudCompare）："
echo "    cloudcompare evaluation_output/error_heatmap.ply"
echo ""
echo "6️⃣  生成论文用图表："
echo "    python tools/plot_metrics.py evaluation_output"
echo ""
echo "=================================="
echo "📚 文档目录"
echo "=================================="
echo "1. QUICK_REFERENCE.md"
echo "   - 一页纸快速参考，包含所有关键信息"
echo "   - 👉 推荐首先阅读这个"
echo ""
echo "2. EVALUATION_GUIDE.md"
echo "   - 完整的使用指南和详细解释"
echo "   - 适合深入学习"
echo ""
echo "3. PAPER_VISUALIZATION_GUIDE.md"
echo "   - 论文图表设计指南"
echo "   - 适合准备论文插图"
echo ""
echo "4. UPGRADE_SUMMARY.md"
echo "   - 系统升级的完整总结"
echo ""

echo "=================================="
echo "✨ 系统验证完成！"
echo "=================================="
