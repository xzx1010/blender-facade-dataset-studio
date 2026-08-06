# 可复现的斜视街景楼层线数据集

本指南用于在另一台 Windows 电脑上从源码生成斜视建筑街景数据集。
生成结果包含 RGB、楼层分界线、屋顶线、地面线、可见楼层数、完整
metadata，以及实际可见的车辆和树木。脚本只接受通过硬性校验的样本，
失败种子会自动重试，并通过进度 Manifest 支持中断续跑。

## 输出规则

- 默认生成 100 个 Facade Sample；
- 前 50 个为 `light_medium_oblique`，后 50 个为 `strong_oblique`；
- 四种 Building Use 均衡轮换：`residential`、`office`、`commercial`、
  `mixed_use`；
- 每个样本必须有实际可见的车辆像素和树木像素；
- 每个样本必须通过 vegetation safety 和 combined occlusion 校验；
- 每个样本包含 floorline、roofline、groundline 热图与可见楼层数；
- 不允许 projection fallback。

## 环境要求

- Windows 10 或 Windows 11；
- WSL2；
- WSL 中的 Ubuntu，默认发行版名为 `Ubuntu-24.04`；
- Windows 主机 Python 3.11 或更高版本；
- WSL 中可执行的 BlenderProc。已验证环境为 BlenderProc 2.8.0 和
  Blender 4.2.1 LTS；
- 建议至少 16 GB 内存。默认配置可使用 CPU 渲染，但生成 100 张需要较长时间。

## 1. 克隆并安装主机依赖

在 PowerShell 中执行：

```powershell
git clone https://github.com/xzx1010/blender-facade-dataset-studio.git
Set-Location blender-facade-synthesis
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

如果收到的是专用分支链接，请在克隆后切换到发送者给出的分支或提交：

```powershell
git switch <branch-name>
git rev-parse HEAD
```

`git rev-parse HEAD` 应与发送者提供的完整提交号一致。

## 2. 在 WSL 中安装 BlenderProc

下面给出一种使用独立虚拟环境的方式。进入 Ubuntu WSL 后执行：

```bash
sudo apt update
sudo apt install -y python3-venv
python3 -m venv "$HOME/venvs/blender-facade-synthesis"
source "$HOME/venvs/blender-facade-synthesis/bin/activate"
python -m pip install --upgrade pip
python -m pip install blenderproc==2.8.0
blenderproc --version
```

首次运行 BlenderProc 时，它可能会下载或初始化兼容的 Blender 运行时。
如果使用其他已安装的 BlenderProc，也可以在启动时传入其 WSL 路径。

## 3. 先生成 1 张冒烟测试

在仓库根目录的 PowerShell 中执行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  ".\scripts\start_oblique_street_floorline_100.ps1" `
  -Count 1 `
  -Width 512 `
  -Height 384 `
  -RenderSamples 4
```

脚本会自动：

1. 使用仓库内 `.venv`，或者 PATH 中的 `python.exe`；
2. 使用 `wslpath` 映射当前仓库和输出路径；
3. 在 WSL 中搜索可执行的 `blenderproc`；
4. 生成、校验、制作 overlay 和 ZIP。

冒烟测试成功后的文件位于：

```text
outputs/oblique_street_floorline_1_share/
outputs/oblique_street_floorline_1_share.zip
```

## 4. 生成正式的 100 张数据集

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  ".\scripts\start_oblique_street_floorline_100.ps1"
```

完成后的主要交付文件是：

```text
outputs/oblique_street_floorline_100_share.zip
outputs/oblique_street_floorline_100_share/contact_sheet.png
outputs/oblique_street_floorline_100_share/manifest.jsonl
outputs/oblique_street_floorline_100_share/labels.csv
```

如果生成过程被中断，重新执行同一条命令即可。脚本从
`manifest.progress.jsonl` 中已完整写入并通过硬校验的样本继续。

## 自定义 WSL 和 BlenderProc 路径

如果 WSL 发行版不是 `Ubuntu-24.04`：

```powershell
.\scripts\start_oblique_street_floorline_100.ps1 `
  -WslDistro Ubuntu-22.04
```

如果 BlenderProc 无法自动发现：

```powershell
.\scripts\start_oblique_street_floorline_100.ps1 `
  -BlenderProcPath "/home/your-user/venvs/blender-facade-synthesis/bin/blenderproc"
```

也可以通过环境变量设置：

```powershell
$env:FACADE_WSL_DISTRO = "Ubuntu-24.04"
$env:FACADE_BLENDERPROC = "/home/your-user/venvs/blender-facade-synthesis/bin/blenderproc"
$env:FACADE_HOST_PYTHON = "C:\path\to\python.exe"
```

## 输出目录

```text
outputs/oblique_street_showcase_<count>_raw/
    每次种子尝试的完整 BlenderProc 原始输出

outputs/oblique_street_floorline_<count>_share/
    images/          RGB
    overlays/        楼层线、屋顶线、地面线可视化
    labels/          三类像素级热图
    metadata/        完整场景真值
    attempt_logs/    接受与拒绝种子的校验证据
    manifest.jsonl   机器可读索引
    labels.csv       表格索引
    contact_sheet.png
    SHA256SUMS.txt
```

`outputs/` 已被 Git 忽略，不应提交到源码仓库。

## 常见问题

### PowerShell 禁止运行脚本

使用本指南给出的 `powershell.exe -ExecutionPolicy Bypass -File ...` 命令；
它只为本次子进程绕过策略，不修改系统的永久执行策略。

### 找不到 BlenderProc

确认以下命令在对应 WSL 中有输出：

```powershell
wsl.exe -d Ubuntu-24.04 -- bash -lc "command -v blenderproc"
```

若无输出，使用 `-BlenderProcPath` 指定完整 WSL 路径。

### 生成中途停止

检查：

```text
outputs/oblique_street_floorline_<count>_share/attempt_logs/
```

修复环境问题后运行完全相同的命令。通过硬校验的样本不会重复生成。

### 同学如何确认代码版本一致

双方在仓库根目录运行：

```powershell
git rev-parse HEAD
git status --short
```

第一条输出应完全相同；接收方第二条通常应无输出。
