# BR-00 当前基线报告

## 1. 报告范围

本报告记录城市环境真实化开发开始前的功能、数据、标签、渲染和性能基线。BR-00 未修改生产逻辑、数据契约、公开标签、训练目标或遮挡限制，也未进入 BR-01。

相关决策与计划：

- [ADR-0023：生成可复现的城市环境与真实语义遮挡](../adr/0023-reproducible-urban-context-and-realistic-occlusion.md)
- [城市环境真实化实施方案](../specs/2026-07-31-urban-context-realism-implementation-plan.md)
- [城市环境真实化分支开发执行计划](../plans/2026-07-31-urban-context-realism-branch-execution-plan.md)

## 2. Git 与工作区基线

| 项目 | 当前值 |
| --- | --- |
| Windows 仓库 | `C:\Users\thinkpad\blender-facade-synthesis\blender-facade-synthesis` |
| WSL 映射 | `/mnt/c/Users/thinkpad/blender-facade-synthesis/blender-facade-synthesis` |
| 当前分支 | `main` |
| 当前提交 | `e1aae81d94b6b31d0662d2cd089d49fb446ad6be` |
| 上游状态 | `main...origin/main`，未显示领先或落后 |
| 已跟踪未提交修改 | 无 |
| 暂存修改 | 无 |

检查时存在以下已知未跟踪内容，BR-00 未修改或删除它们：

- `Blender-Facade-Synthesis-日常数据集生成操作手册.docx`
- `docs/adr/0023-reproducible-urban-context-and-realistic-occlusion.md`
- `docs/plans/2026-07-31-urban-context-realism-branch-execution-plan.md`
- `docs/specs/2026-07-31-urban-context-realism-implementation-plan.md`
- `outputs/`

由于工作区包含未跟踪内容，端到端发布基线中的 `code_revision` 被记录为：

```text
e1aae81d94b6b31d0662d2cd089d49fb446ad6be+dirty:8765800045441b7d
```

正式生成可发布数据集前，应先将应受版本控制的 ADR、方案和计划纳入明确提交，以避免数据集收据长期使用 `dirty` 修订标识。

## 3. 开发与运行环境

项目采用双环境工作模式：

- Windows：修改代码、Git 分支、提交、推送和后续 PR；
- WSL：Python 环境、自动测试、BlenderProc/Blender 和真实数据生成。

### 3.1 WSL 运行时

| 项目 | 当前值 |
| --- | --- |
| WSL 发行版 | `Ubuntu-24.04`，WSL2 |
| WSL 用户 | `xzx` |
| 系统 Python | Python 3.12.3，`/usr/bin/python3` |
| 项目虚拟环境 | `/home/xzx/venvs/blender-facade-synthesis` |
| 虚拟环境 Python | Python 3.12.3 |
| BlenderProc | 2.8.0 |
| Blender | 4.2.1 LTS，构建哈希 `396f546c9d82` |
| Blender 内嵌 NumPy | 1.24.3 |
| Blender 路径 | `/home/xzx/blender/blender-4.2.1-linux-x64/blender` |
| BlenderProc 路径 | `/home/xzx/venvs/blender-facade-synthesis/bin/blenderproc` |
| 渲染设备 | 仅 CPU |

BlenderProc preflight 成功确认：

```json
{
  "blender_version": "4.2.1 LTS",
  "blenderproc_version": "2.8.0",
  "numpy_version": "1.24.3",
  "runtime": "blenderproc_blender"
}
```

preflight 外部总耗时为 7.109 秒。

### 3.2 WSL 可见硬件

| 项目 | 当前值 |
| --- | --- |
| CPU | 13th Gen Intel Core i7-13700H |
| WSL 可见逻辑 CPU | 20 |
| WSL 可见核心 | 10 核，2 线程/核 |
| WSL 内存 | 15 GiB |
| WSL Swap | 4 GiB |

WSL 启动时会输出一条 localhost/NAT 相关警告，但本次 preflight、单样本生成和楼层线端到端发布均能完成。

检查期间发现一个用户已有的长期 Web Studio 进程：

```text
python -m facade_synth --workspace /home/xzx/facade-synthesis-data
```

BR-00 未停止、重启或修改该进程。

## 4. 当前架构

### 4.1 数据生成入口

主要生产链路不是 `web.py`。Web 层负责接收配置和调用服务，实际数据生成主链路如下：

```text
Web Studio / 调用方
  -> StudioService
  -> BlenderProcRenderer
  -> BlenderProcRuntime
  -> blenderproc_entry.py
  -> seed_v31/blenderproc_facade_v3.py
  -> structure_scene.py
  -> blender_scene_v3.py
  -> render_outputs.py + render_outputs_v3.py
  -> validate_dataset.py
  -> packages.py
```

关键入口：

- `src/facade_synth/studio.py`：生成作业生命周期、简报确认、队列运行、复核和发布；
- `src/facade_synth/packages.py`：样本规划、逐样本 Worker 调用、任务数据包构建和发布校验；
- `src/facade_synth/runtime.py`：唯一允许生成可训练数据包的 BlenderProc 进程边界；
- `src/facade_synth/blenderproc_entry.py`：先初始化 BlenderProc，再加载 NumPy 和本地生成器；
- `src/facade_synth/seed_v31/blenderproc_facade_v3.py`：V3 场景生成与数据写出入口。

### 4.2 Blender 入口

`BlenderProcRuntime.run_generator()` 执行：

```text
blenderproc run blenderproc_entry.py -- <生成参数>
```

`blenderproc_entry.py` 的执行顺序为：

1. 导入 `blenderproc`；
2. 调用 `bproc.init()`；
3. 恢复项目 `src` 路径；
4. 再导入 NumPy、`bpy` 或 V3.1 本地生成器；
5. preflight 或转发到 `blenderproc_facade_v3.main()`。

该顺序符合 ADR-0022，避免宿主 Python NumPy 与 Blender 内嵌 NumPy 的 ABI 冲突。

### 4.3 场景构建流程

```text
sample_structure_scene_spec()
  -> 采样建筑体量、楼层、窗户、阳台、裙房、相机、材质和光照变体
  -> build_blender_structure_scene()
  -> 创建建筑体、楼层带、窗户零件、阳台、裙房、女儿墙
  -> 创建简化人行道与道路条带
  -> 创建光照和相机
  -> 创建可选前景遮挡物
  -> Cycles RGB 渲染
  -> Blender 对象索引通道生成可见构件场景真值
```

### 4.4 标签生成流程

当前标签采用混合来源：

- RGB：真实 Blender/Cycles 渲染；
- 构件语义掩码：Blender 对象索引通道；
- 窗口实例、立面区域、楼层区域和完整楼层边界：三维场景规范投影；
- 可见窗口、构件、楼层线：使用构件对象索引掩码裁剪投影标签；
- 楼层线热力图：由投影楼层边界生成，再用可见 `floor_band` 像素裁剪；
- 楼层线折线：将投影楼层边界按可见 `floor_band` 掩码切分为可见片段；
- 深度：由目标立面平面和相机射线计算，不是 Blender 深度渲染通道；
- 法线：由目标立面平面法向计算，不是 Blender 法线渲染通道。

数据流如下：

```text
FacadeStructureSpec
  -> Blender RGB + 对象索引场景真值
  -> build_projected_sample() 生成投影标签、深度和法线
  -> build_projected_structure_sample()
  -> 使用可见构件掩码裁剪窗口、楼层线和可见楼层
  -> write_sample()
  -> images / masks / heatmaps / depth / normal / metadata
  -> manifest.jsonl + run_summary.json
```

### 4.5 Dataset package 流程

```text
GenerationBrief
  -> StudioService.create_job()
  -> confirm_brief()
  -> plan_samples()
  -> 按建筑配方固定 Dataset Split 和完整 View Family
  -> BlenderProcRenderer.render()
  -> 每个计划样本单独调用真实 BlenderProc
  -> build_task_record()
  -> 写入任务原生标签与 Package Manifest
  -> write_contact_sheet()
  -> write_qa_summary()
  -> ready_for_review
  -> record_review()
  -> publish()
  -> receipt.json
```

当前支持五种 `TaskKind`：

- 窗口实例与派生计数；
- 楼层线热力图；
- 可见楼层数；
- 建筑用途；
- 立面构件分割。

### 4.6 Validation 流程

校验分为多层：

1. BlenderProc preflight：确认真实 Blender、BlenderProc 和内嵌 NumPy；
2. Worker 运行摘要：只接受 `blenderproc_blender`、零 fallback 和完整样本数；
3. 种子数据集校验：文件存在、尺寸、模式和元数据一致；
4. 任务记录校验：任务、划分、视角、场景真值、光照和遮挡符合简报；
5. 任务原生标签校验：窗口 COCO/掩码、楼层线热力图与折线、分类标签或构件掩码有效；
6. 逐样本 `validated_record.json`：绑定不可变简报、计划样本和 Worker 输出；
7. 发布前冻结校验：Manifest 和任务标签不能在样本校验后被篡改；
8. 数据包校验：目标数量、质量摘要、联系表和资产指纹完整；
9. 人工复核与发布确认；
10. 数据集收据：绑定简报、代码、运行时、资产、参数、验证和人工决定。

## 5. 当前能力基线

当前系统已经具备：

- 本地 Web Studio 和串行 BlenderProc Worker；
- 不可变生成简报；
- 建筑配方级数据集划分；
- 正视、轻/中斜视和强斜视完整视角族；
- 四类建筑用途；
- 两类日光配置和实际 Blender 光照配方记录；
- 清晰、轻度和中度 0～30% 前景遮挡校验；
- 窗户实例、楼层线、可见楼层数、建筑用途和构件分割任务数据包；
- RGB、Mask、Heatmap、Polyline、Depth、Normal 和 Metadata 输出；
- 可选本地 PBR/HDRI 指纹；
- 逐样本校验缓存、取消和恢复；
- 联系表、QA 摘要、人工复核和数据集收据；
- 投影 fallback 封闭失败。

## 6. 自动测试基线

### 6.1 单元测试

命令：

```powershell
wsl -d Ubuntu-24.04 -- /usr/bin/env `
  PYTHONPATH=/mnt/c/Users/thinkpad/blender-facade-synthesis/blender-facade-synthesis/src `
  /home/xzx/venvs/blender-facade-synthesis/bin/python `
  -m unittest discover `
  -s /mnt/c/Users/thinkpad/blender-facade-synthesis/blender-facade-synthesis/tests `
  -v
```

结果：

| 项目 | 结果 |
| --- | --- |
| 发现测试 | 32 |
| 通过 | 31 |
| 失败 | 0 |
| 错误 | 0 |
| 跳过 | 1 |
| 外部总耗时 | 5.330 秒 |
| unittest 内部耗时 | 0.331 秒 |

跳过项为真实 BlenderProc 发布验收，因为常规单元测试未设置 `BLENDERPROC_ACCEPTANCE=1`。

### 6.2 静态检查

| 命令 | 当前结果 |
| --- | --- |
| `python -m ruff check ...` | 无法执行：项目 WSL 虚拟环境未安装 `ruff` |
| `python -m mypy ...` | 无法执行：项目 WSL 虚拟环境未安装 `mypy` |

BR-00 只记录环境基线，没有安装依赖或修改项目配置。

### 6.3 全任务真实发布验收

运行了仓库现有的 `test_blenderproc_publication_acceptance.py`，该测试计划串行生成五类任务，每类三个真实 BlenderProc 视角样本。

结果：在 904.057 秒工具上限内未完成，进程因外部超时终止。该结果为“未确认”，不能记为通过或测试失败。超时后检查 WSL 进程，没有残留本次启动的 Blender 或 BlenderProc 进程。

## 7. 固定 seed=1001 单样本基线

### 7.1 生成参数

| 参数 | 当前值 |
| --- | --- |
| seed | `1001` |
| 数量 | 1 |
| 分辨率 | 1024×768 |
| 渲染采样 | 64 |
| 遮挡档 | `clear` |
| 外部资产 | 无 |
| fallback | 禁止 |
| 渲染设备 | CPU |
| 临时输出 | `/tmp/facade-synth-br00-seed1001` |

### 7.2 生成结果

| 项目 | 结果 |
| --- | --- |
| 命令退出码 | 0 |
| 外部总耗时 | 54.843 秒 |
| 成功样本 | 1 |
| 失败样本 | 0 |
| Blender 渲染样本 | 1 |
| projection fallback | 0 |
| `used_projection_fallback` | `false` |
| 后端 | `blenderproc_blender` |
| 数据集校验 | 通过 |

### 7.3 场景与标签摘要

| 项目 | 当前值 |
| --- | --- |
| 结构变体 | `residential_recessed` |
| 基础原型 | `slab_flat_roof` |
| 真实楼层数 | 3 |
| 可见楼层数 | 3 |
| 统一层高 | 4.008 m |
| 建筑宽度 | 37.205 m |
| 建筑深度 | 8.730 m |
| 窗口实例数 | 31 |
| 可见楼层线折线片段数 | 15 |
| 遮挡率 | 0.0 |
| 材质变体 | `painted_panel` |
| 光照变体 | `morning_side` |
| 相机方位角 | -4.479° |
| 相机仰角 | 9.119° |
| 相机距离 | 44.279 m |
| 焦距 | 35.494 mm |

楼层可见比例为：

```text
0.993051, 0.999188, 0.998938
```

实际光照配方：

```json
{
  "colour_temperature_k": 6500.0,
  "energy": 2.6,
  "exposure_ev": 0.0,
  "intensity_scale": 1.0,
  "relative_azimuth_deg": -35.0,
  "sun_elevation_deg": 52.0,
  "world_strength": 1.0
}
```

### 7.4 输出文件与标签统计

| 输出 | 形状 | 非零元素 | SHA-256 |
| --- | --- | ---: | --- |
| RGB | 768×1024×3 | 2,358,327 | `e8110ef1857c76d44fbf29f0cdf2b6609cd3b69356c3b320944a9471b8058059` |
| 立面 Mask | 768×1024 | 233,546 | `fe58a69bf1cfe38f6331697fca7d4bb93efab930ccb270dd5020452c19c7e9c9` |
| 窗口语义 Mask | 768×1024 | 38,893 | `89793ec9d5bc16c3073757e6d8d615be183449b8cb123bf2cc6255e0695d92d8` |
| 窗口实例 Mask | 768×1024 | 38,458 | `ead5dcc45c82d5d77cb55bdb9f9ecd415cc967ebc86193b9885ffd8aeb0e1b9c` |
| 构件语义 Mask | 768×1024 | 627,369 | `c5c8769436ae84d9b6adcd2950ecfeb27fa73ae698625799b9055357b71bf7de` |
| 楼层线 Heatmap | 768×1024 | 2,490 | `d0e35d29e9232d51619d96581376b1e9491d041e5d72b71e961459ac0a423ea6` |
| 屋顶线 Heatmap | 768×1024 | 7,000 | `2ae8c0150e7cb4bcc57d903780dfae4f50b39d07efb972f5446f4ba563ded585` |
| 地面线 Heatmap | 768×1024 | 9,169 | `818ae6262bc7d7186488bf0e597fd0898ee2de7863ae2258f11a8ff2c994225c` |
| Depth | 768×1024 | 786,432 | `5e22aca8138d10ea8f91ce2ec217dce5990460abf8dba13c00df49f4bd31914b` |
| Normal | 768×1024×3 | 1,239,790 | `4215c1eb65ec1b84d3c5adc068d1c0646ef0ce6641213d5baf82929b6807b907` |
| Metadata | JSON | 71,142 字节 | `a2c0ab9ae345a09d1fa32748604470c069b6c612669f1b7b81751b7ed829e974` |
| Run summary | JSON | 374 字节 | `6998b341bd82df15c3ef1d66197a88dc56a3f7664bbe6a4009df18f637ca5fb2` |

### 7.5 视觉检查

已人工检查：

- RGB 能正常显示建筑、窗户、地面、简化人行道和道路；
- 楼层线热力图叠加位置与建筑层间边界对齐；
- 构件掩码与 RGB 中的墙面、玻璃、窗框、楼层带和女儿墙对齐；
- 当前视觉仍是孤立、规则、低肌理立面，缺少真实城市环境，适合作为真实化前基线。

可视化副本位于 Codex 可视化目录，不属于源码仓库和训练数据包：

- `br00-seed1001-rgb.png`
- `br00-seed1001-floorline-overlay.png`
- `br00-seed1001-component-mask-color.png`

## 8. seed=1001 楼层线端到端发布基线

为验证 Dataset package、Validation、人工复核和数据集收据流程，运行了一个最小楼层线任务数据包：

| 参数 | 当前值 |
| --- | --- |
| 任务 | `floorline_heatmap` |
| seed | `1001` |
| 输出目标 | 3，覆盖完整 View Family |
| 分辨率 | 192×144 |
| Cycles 采样 | 1 |
| 建筑用途 | 100% `residential` |
| 数据集划分 | 100% `train` |
| 光照强度 | 固定 1.0 |

结果：

| 项目 | 结果 |
| --- | --- |
| 作业最终状态 | `published` |
| 有效样本 | 3 |
| 内部渲染与校验耗时 | 83.504 秒 |
| 内部总发布耗时 | 83.523 秒 |
| 外部总耗时 | 89.557 秒 |
| 样本失败 | 0 |
| projection fallback | 0/3 |
| 数据集验证 | `passed` |
| 人工复核要求 | 已执行测试用复核确认 |
| `receipt.json` | 已生成 |

三个样本属于同一 `recipe_1001` 和同一 `train` 划分：

| View Band | 楼层线折线片段数 | 后端 | fallback |
| --- | ---: | --- | --- |
| `frontal` | 1 | `blenderproc_blender` | 0 |
| `light_medium_oblique` | 14 | `blenderproc_blender` | 0 |
| `strong_oblique` | 25 | `blenderproc_blender` | 0 |

数据集收据成功绑定：

- Brief hash；
- Git 修订；
- Blender 4.2.1 LTS；
- BlenderProc 2.8.0；
- seed `1001`；
- 三个样本的实际渲染参数；
- Manifest、联系表和 QA 摘要 SHA；
- 验证状态和人工发布决定。

临时工作区：

```text
/tmp/facade-synth-br00-floorline-seed1001-kk052t8f
```

该路径位于 WSL `/tmp`，不能作为长期归档位置。

## 9. 已知问题

### 9.1 视觉域差距明显

当前建筑具有规则重复的窗户和简单平整体量，材质主要是基础颜色与程序化噪声。环境只有地面、人行道和道路条带，没有车辆、树木、相邻建筑和街道设施。当前 RGB 结构清晰，但与真实手机街拍和车载街景仍有显著视觉域差距。

### 9.2 楼层线折线存在视角相关碎片化

固定 seed `1001` 的三层建筑在不同运行和视角下产生 1、14、15 或 25 个楼层线折线片段，而 RGB/Heatmap 中主要可辨识的是两条层间边界。

原因是当前 `_visible_floorline_segments()` 根据可见 `floor_band` 像素逐点切分投影折线，投影取整、斜视和掩码栅格化会将一条结构边界切成多个短片段。

该行为当前能通过现有校验，但会影响：

- 折线 QA 和匹配统计；
- 强斜视样本的标签稳定性；
- 后续可见长度和最长连续片段门槛。

该问题应在 BR-03 和 BR-04 的既定范围内处理，BR-00 不修改。

### 9.3 Depth 与 Normal 不是 Blender 渲染通道

当前 Depth 和 Normal 来自目标立面平面的解析投影计算。加入窗洞、阳台、车辆、树木和相邻建筑后，它们无法自然表达完整场景的真实深度与法线。

这不影响当前首要楼层线训练契约，但会成为后续真实遮挡、对象接触和完整城市环境 QA 的风险。若后续需要改变公开数据包中的 Depth/Normal 定义，必须明确版本和兼容策略。

### 9.4 当前只使用 CPU 渲染

BlenderProc 日志显示 `Using only the CPU for rendering`。1024×768、64 samples 单样本外部总耗时约 54.843 秒。城市环境真实化会增加几何、阴影、反射和对象索引通道成本，CPU 模式下吞吐量可能显著下降。

### 9.5 静态检查工具未安装

WSL 项目虚拟环境当前缺少 `ruff` 和 `mypy`，无法建立完整 T1 静态检查基线。后续如需安装依赖，应在独立、明确授权的环境配置步骤完成，不应混入生产逻辑 BR。

### 9.6 全任务真实发布验收时间过长

现有全任务验收在 CPU 环境中 15 分钟内未完成。它为每个任务串行生成三视角样本，并频繁启动 BlenderProc。后续需要区分快速 PR 门禁和较慢的完整真实发布验收，但 BR-00 不修改测试结构。

### 9.7 WSL 启动警告与路径迁移提示

WSL 每次启动会输出 localhost/NAT 警告；BlenderProc 还报告安装路径从 `/home_local/xzx` 变为 `/home/xzx`。本次运行成功，但环境迁移提示应保留在后续故障排查基线中。

## 10. 后续 BR 风险

### BR-01：数据契约

- 当前 Manifest、Receipt 和 `generation_params` 已被多层校验与冻结哈希绑定；新增字段必须具有默认值并保持旧接口可读。
- 工作区 `dirty` 修订会削弱正式收据的清晰性。

### BR-02：逐层楼层结构

- 当前 `story_height_m` 是单一标量，并被建筑高度、窗户布局、楼层区域和元数据多处直接使用。
- 修改逐层结构时容易造成 Blender 几何、投影标签和可见楼层数不一致。

### BR-03/BR-04：楼层线真值和可见门槛

- 当前折线片段数量随视角显著变化，是最直接的标签风险。
- 当前校验只要求存在非空 Heatmap 和 Polyline，没有可见长度、连续片段和结构边界级身份。

### BR-05～BR-08：建筑细节、材质与成像

- `blender_scene_v3.py` 同时承担场景装配、材质、环境、遮挡和对象索引渲染，后续改动冲突风险较高。
- 对象索引掩码与公开九类标签紧密耦合，新增视觉对象必须避免污染训练标签。
- 当前光照配方中面光源会被记录为太阳高度和方位均为 0，需要注意字段语义。

### BR-09～BR-13：城市环境与真实遮挡

- 当前环境只有固定尺寸条带，尚无道路拓扑和内部环境对象分类。
- 当前 Depth/Normal 无法表达完整环境。
- 当前遮挡物是面向相机的规则几何，真实语义遮挡需要新的对象类别通道和逐类别统计，但不得改变公开标签或 30% 上限。

### BR-14/BR-15：Studio 与发布契约

- 所有新增请求参数都必须在确认前校验，并在确认后保持不可变。
- 样本缓存、恢复、Manifest 冻结和 Receipt SHA 会放大任何字段不稳定问题。
- CPU 环境下完整端到端验收时间可能成为 PR 反馈瓶颈。

## 11. 架构冲突判断

BR-00 未发现必须立即改变冻结数据契约、训练目标、九类标签体系或 30% 遮挡限制的架构冲突。

当前架构可以通过增量方式继续后续 BR，但存在以下结构性约束：

- 生成逻辑集中在 `seed_v31` 场景与投影模块，不能把真实化主要实现放在 `web.py`；
- `blender_scene_v3.py` 职责较多，后续应按已确认方案逐步提取专用模块，但不能一次性重写；
- 投影标签与 Blender 可见通道混合使用，任何几何扩展都必须同时验证 RGB、场景真值和任务标签；
- 数据包发布链路严格冻结样本记录，契约扩展必须先于复杂场景实现。

## 12. BR-00 完成结论

BR-00 已建立：

- Git 与双环境开发基线；
- Python、BlenderProc、Blender 和硬件基线；
- 当前生成、标签、数据包和校验架构基线；
- 31 通过、1 跳过、0 失败的单元测试基线；
- 静态检查工具缺失基线；
- seed `1001` 的 1024×768、64 samples 单样本数据与性能基线；
- seed `1001` 的完整三视角楼层线发布基线；
- 当前视觉、楼层线折线碎片化、CPU 性能和 Depth/Normal 来源等已知问题。

本工作包完成后停止，不进入 BR-01。
