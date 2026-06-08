# 上传工程到你的 GitHub - 完整步骤

## 第一步：配置 Git 用户信息（第一次使用时）

```bash
# 设置你的 GitHub 用户名
git config --global user.name "你的GitHub用户名"

# 设置你的 GitHub 邮箱
git config --global user.email "你的邮箱@example.com"

# 验证配置
git config --list | grep user
```

## 第二步：在 GitHub 上创建新仓库

1. 访问 https://github.com/new
2. 填写仓库信息：
   - **Repository name**: 例如 `BundleSDF` 或 `BundleSDF-customized`
   - **Description**: 可选，例如 "3D Object Reconstruction and Tracking System"
   - **Public/Private**: 选择是否公开
3. 点击 "Create repository"
4. 复制新仓库的 HTTPS URL，格式为：`https://github.com/你的用户名/仓库名.git`

## 第三步：修改远程仓库地址

```bash
# 查看当前远程仓库
git remote -v

# 移除原来的 origin（指向 NVlabs）
git remote remove origin

# 添加你自己的远程仓库
git remote add origin https://github.com/你的用户名/仓库名.git

# 验证
git remote -v
```

## 第四步：处理文件更改

```bash
# 查看当前状态
git status

# 添加所有更改到暂存区
git add -A

# 如果你不想上传某些文件（如大型依赖库）
# 可以编辑 .gitignore，然后再次提交
git add .
```

## 第五步：提交更改

```bash
# 提交并写上提交信息
git commit -m "整理文件结构：创建 evaluation 和 tools_utilities 文件夹，统一文档"

# 或更详细的提交信息
git commit -m "refactor: 优化项目结构

- 创建 evaluation/ 文件夹，集中所有点云评估脚本
- 创建 tools_utilities/ 文件夹，集中所有工具脚本
- 删除冗余的 .md 说明文档
- 新增统一的 README.md 和 ORGANIZATION_SUMMARY.txt
"
```

## 第六步：推送到 GitHub

```bash
# 推送到远程仓库（第一次推送需要指定分支）
git push -u origin master

# 之后直接使用
git push
```

## 第七步：验证上传成功

1. 访问你的 GitHub 仓库页面：`https://github.com/你的用户名/仓库名`
2. 检查文件是否正确上传
3. 检查 README.md 是否正确显示

---

## 常见问题

### ❓ 如何处理大文件或不想上传的文件？

编辑 `.gitignore` 文件，添加规则：

```bash
# 不上传的大型文件夹
kaolin/
opencv/
pcl/
pytorch3d/
BundleTrack/

# 数据文件
data/
results/
*.pth
*.ply
*.obj
```

然后重新提交：
```bash
git add .gitignore
git add -u  # 移除之前跟踪的文件
git commit -m "更新 gitignore"
git push
```

### ❓ 如果忘记配置用户信息会怎样？

推送时会提示错误。按照第一步配置即可。

### ❓ 推送失败说没有权限？

1. 确保使用了正确的 GitHub 用户名和邮箱
2. 如果使用了 HTTPS，需要用 GitHub Personal Access Token 代替密码
3. 或者改用 SSH 方式：
   ```bash
   # 生成 SSH key（第一次时）
   ssh-keygen -t ed25519 -C "your_email@example.com"
   
   # 修改远程地址为 SSH
   git remote set-url origin git@github.com:你的用户名/仓库名.git
   ```

### ❓ 想保留原始的 NVlabs 仓库引用？

可以添加多个远程仓库：
```bash
# 保留原始仓库为 upstream
git remote add upstream https://github.com/NVlabs/BundleSDF.git

# 添加你自己的为 origin
git remote add origin https://github.com/你的用户名/仓库名.git

# 查看所有远程
git remote -v
```

---

## 快速命令总结

```bash
# 1. 配置用户信息
git config --global user.name "你的名字"
git config --global user.email "你的邮箱"

# 2. 修改远程仓库
git remote remove origin
git remote add origin https://github.com/你的用户名/新仓库名.git

# 3. 提交并推送
git add -A
git commit -m "整理文件结构"
git push -u origin master
```

---

**准备好了？选择下面一种方式继续：**

**方式 1**：告诉我你的 GitHub 用户名和新仓库名，我直接帮你执行命令

**方式 2**：按照上面的步骤自己操作
