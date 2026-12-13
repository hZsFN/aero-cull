# AeroCull

面向索尼 `.ARW` 航空摄影（航展战机、编队飞行、特技表演）的高速本地 AI 初筛工具，通过标准 `.xmp` 侧车文件与 **FastRawViewer** 无缝衔接。

> Fast local AI culling workbench for Sony `.ARW` aviation photography with non-destructive **FastRawViewer** `.xmp` sidecar integration.

---

## 核心特性

- **极速两阶段 RAW 处理**：直接从 `.ARW` 二进制头解析全尺寸内嵌 JPEG 预览 + 毫秒级 EXIF（针对索尼 A7V 等自带 33MP 全尺寸预览机型跳过重复解码），必要时自动回退至 LibRaw 半尺寸精算，GPU 批推理流畅运行。
- **轮廓优先的对焦峰值评估（Contour-First Focus Peaking）**：基于 `YOLO11s-seg` 飞机实例分割掩码，模拟 FastRawViewer 绿色对焦峰值，沿机身/机翼外轮廓与内部纹理联合测锐，兼顾暗色哑光隐身战机、高感噪底抑制以及前景/背景跑焦检测。
- **机翼水汽涡 / 拉水汽检测与对焦补偿**：内置 OpenAI `CLIP ViT-B-32` + 512 维 L2 线性探针，精准识别阴天/晴天机翼表面凝结水汽与边条涡（排除拉烟、涂装白条与纯大雾误判）；命中水汽时自动启用未遮挡高锐度部位补偿并可一键标蓝（`Blue`）。
- **正交「星级 × 颜色」双维度打标**（不重复编码）：
  - **星级（`xmp:Rating`）= 动作/连拍选片层级**：`3★` 同组动作精选、`2★` 焦稍软动作保底（支持每组动作至少保底 1 张，避免漏动作）、`1★` 同组对焦不错的备选、`0★` 未入选。
  - **颜色（`xmp:Label`）= 客观画面诊断 + 水汽专色**：`Blue` 机翼水汽涡、`Green` 合焦锐利且构图完整、`Yellow` 临界对焦、`Purple` 切边或飞机过小、`Red` 失焦/跑焦/无机。
- **安全非破坏式 `.xmp` 写入**：原子替换写入，完整保留 FastRawViewer / Lightroom 的 `libraw:*`、`crs:*`、`xmpMM:*` 字段，自动同步本机 FastRawViewer 注册表标签风格，并提供三种覆写保护策略：
  - `skip`（默认）：跳过一切已有 `.xmp`，绝不改动。
  - `upgrade_only`（保护手动仅升星）：识别 `x:xmptk`，对 FastRawViewer/Lightroom 手动改过的 `.xmp` 严格只升星不降星；对 AeroCull 自身生成的旧 `.xmp` 允许随新预设刷新对齐。
  - `overwrite`：强制覆写星级与颜色（仍保留修图参数）。
- **个人选片偏好微调模型**：可读取你在 FastRawViewer 中手工评过星的文件夹，一键训练轻量级个人偏好模型融入同组排序。
- **暗房风 PySide6 桌面工作台（AeroCull Studio）**：支持实时拖滑块秒级重算 SQLite 特征缓存、6,000+ 张虚拟表格零卡顿筛选/排序、原片预览、磁盘 `.xmp` 保护状态提示、自定义参数方案保存以及 Windows 文件夹右键菜单集成。

---

## 环境要求

- Python `3.11` 或 `3.12`
- 推荐 NVIDIA GPU + CUDA（4GB 显存如 RTX 3050 Ti 即可流畅运行；无独显时自动回退至 CPU）
- Windows（支持自动读取 FastRawViewer 注册表与右键菜单；核心 CLI 逻辑跨平台）

---

## 安装

建议使用 [`uv`](https://docs.astral.sh/uv/) 或 `venv` 创建 Python 3.11 虚拟环境：

```powershell
# 1. 创建 Python 3.11 虚拟环境
uv venv .venv --python 3.11

# 2. 安装带 CUDA 支持的 PyTorch（按本机驱动选择 cu124 / cu126）
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 3. 安装 AeroCull 及开发依赖
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

> 首次扫描时会自动下载 `yolo11s-seg.pt` 与 `CLIP ViT-B-32` 权重并缓存至 `%LOCALAPPDATA%\AeroCull\models\`。

---

## 快速开始

### 1. 启动图形界面（推荐）

Windows 直接双击 [`launch_gui.bat`](launch_gui.bat)，或在命令行运行：

```powershell
.venv\Scripts\python.exe -m aero_cull.gui
# 或直接指定目录打开
.venv\Scripts\python.exe -m aero_cull.gui "F:\Photos\Airshow"
```

### 2. 命令行模式（CLI）

```powershell
# 扫描目录并写入 .xmp（默认 skip 模式不覆写已有 .xmp）
aero-cull scan "F:\Photos\Airshow" --preset balanced

# 试跑统计（不写入磁盘 .xmp）
aero-cull scan "F:\Photos\Airshow" --dry-run

# 基于本地缓存秒级重算（保护手动仅升星）
aero-cull rescore "F:\Photos\Airshow" --preset strict --xmp-mode upgrade_only

# 从已在 FastRawViewer 手工评星的目录训练个人偏好模型
aero-cull train "F:\Photos\ManualRated"

# 安装 / 卸载 Windows 文件夹右键菜单
aero-cull register-menu
aero-cull unregister-menu
```

---

## 目录结构

```text
aero-cull/
├── aero_cull/
│   ├── arw_reader.py       # .ARW 极速内嵌预览/EXIF 提取与 LibRaw Stage-2 解码
│   ├── detector.py         # GPU 批推理 YOLO11-seg 飞机实例分割
│   ├── focus_peaking.py    # 轮廓优先对焦峰值、噪底与跑焦检测
│   ├── framing.py          # 切边接触度与主体跨度/面积分析
│   ├── vapor.py            # CLIP ViT-B-32 机翼水汽涡检测器
│   ├── burst.py            # 毫秒级 EXIF 连拍动作分组
│   ├── scorer.py           # 正交星级 × 颜色打分、连拍保底与水汽补偿
│   ├── personal_model.py   # 个人选片偏好 L2 逻辑回归模型
│   ├── xmp_writer.py       # 原子非破坏式 FastRawViewer XMP 读写器
│   ├── cache.py            # 本地 SQLite 特征缓存（支持秒级重算与断点续扫）
│   ├── pipeline.py         # 异步预读 + GPU/CPU 混合流水线
│   ├── config.py           # 参数配置、预设、FRV 注册表同步与方案持久化
│   ├── gui.py              # AeroCull Studio PySide6 暗房工作台
│   ├── cli.py              # 命令行入口与右键菜单管理
│   └── data/
│       └── vapor_probe.json # 512 维机翼水汽线性探针权重
├── tests/                  # Pytest 单元测试套件
├── launch_gui.bat          # Windows 一键启动脚本
└── pyproject.toml
```

---

## 运行测试

```powershell
.venv\Scripts\python.exe -m pytest -v
```
