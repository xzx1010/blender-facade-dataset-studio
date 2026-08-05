# BR-13 完成报告：城市设施与组合遮挡

日期：2026-08-04
范围：仅执行 BR-13；未进入 BR-14；未提交代码、未推送、未创建 PR。

## 1. 完成结论

BR-13 已完成。系统现已具备可复现的程序化城市设施生成能力，并建立了车辆、植被和街道设施共同参与的真实 Blender 组合遮挡链路。

街道设施支持 `lamp`、`sign`、`pole`、`barrier` 和 `utility_box`。所有设施均有稳定 ID、三维包围盒、宿主人行道、布置区域、位置、旋转、尺寸、目标距离和材质记录；对象必须接地，不得进入建筑、道路、相机安全区、目标入口，且不得与车辆、植被或其他设施重叠。

组合遮挡由 Blender 对象索引渲染通道真实测量，不根据对象数量或预估面积判定。每个遮挡来源和每个对象都有唯一归因，输出 `scenario_id`、实际立面遮挡、楼层线遮挡、可见比例、来源贡献、尝试序号、失败原因和训练/诊断判定。

系统保持九类公开构件词表不变。车辆、植被和街道设施在公开 Mask 中均为 `background`；Heatmap 继续来自最终可见楼层线；超过冻结 30% 总前景立面遮挡上限或不满足等级证据的样本只能保留为 diagnostic，不能进入训练包。

## 2. 修改文件

### 新增文件

- `src/facade_synth/street_furniture.py`
  - 新增不可变的 `StreetObjectSpec`、`StreetFurnitureLayout` 和确定性的 `StreetFurnitureGenerator`。
  - 支持五类程序化街道设施、密度控制、稳定 ID、接地及碰撞避让。
- `src/facade_synth/occlusion_scenario.py`
  - 新增 `OcclusionScenario`、`OcclusionScenarioController` 及四级组合遮挡冻结规则。
  - 记录车辆、植被、街道设施的逐来源和逐对象贡献。
- `tests/test_br13_street_furniture.py`
  - 覆盖类型、密度、seed、接地、宿主面、碰撞、保留包围盒、非法输入和无建筑用途固定绑定。
- `tests/test_br13_occlusion_scenario.py`
  - 覆盖 Level0～Level3、来源归因、相机来源一致性、30% 上限、边界失败和最大尝试耗尽。
- `tests/test_br13_schema.py`
  - 覆盖 Generation Brief、Metadata、Manifest 1.7、非法输入和 BR-12 兼容读取。
- `tests/test_br13_blender_acceptance.py`
  - 覆盖真实 Blender 设施几何、接地、稳定 ID、公开 background Mask 和组合遮挡可追踪性。
- `tests/test_br13_statistics_scripts.py`
  - 覆盖 100 场景统计合并、每级 25 条约束和重复 `(level, seed)` 失败关闭。
- `scripts/run_br13_blender_acceptance.py`
  - BR-13 WSL BlenderProc/Blender 对象级验收入口。
- `scripts/run_br13_100_scene_statistics.py`
  - 100 场景批量统计入口；支持 `--levels` 和 `--start-index` 等价分片，不改变样本配置。
- `scripts/merge_br13_statistics.py`
  - 按 `(level, seed)` 唯一键合并统计，强制每级 25 条、总计 100 条并重新计算摘要。

### 修改文件

- `src/facade_synth/__init__.py`
  - 保留旧导出并公开街道设施与组合遮挡数据结构。
- `src/facade_synth/contracts.py`
  - 向后兼容扩展 `UrbanContextSpec`：增加街道设施密度和遮挡场景分布。
  - 增加 BR-12 已确认 Brief 哈希兼容路径；非默认 BR-13 字段不得借用旧哈希授权。
- `src/facade_synth/packages.py`
  - Manifest 扩展至 1.7，记录设施布局、组合遮挡和 `scenario_id`。
  - 拒绝 diagnostic、超过 30% 上限或证据不一致的样本进入训练包。
- `src/facade_synth/studio.py`
  - 兼容读取仅使用 BR-13 默认字段的旧任务。
- `src/facade_synth/seed_v31/blender_scene_v3.py`
  - 创建五类设施的真实 Blender 几何、对象索引和 background 语义。
  - 建立三类来源逐对象测量、组合场景判定和 Metadata 证据。
- `src/facade_synth/seed_v31/blenderproc_facade_v3.py`
  - 接入设施布局、组合遮挡等级、确定性尝试和失败关闭。
  - Level1 使用程序化道路指示牌；Level2 使用一至两辆合理车辆；Level3 使用车辆、紧凑树和指示牌组合。
- `src/facade_synth/seed_v31/render_outputs_v3.py`
  - 写出设施布局、`scenario_id`、组合遮挡及来源贡献。
- `src/facade_synth/seed_v31/schema.py`
  - 验证设施类型、稳定 ID、宿主引用、遮挡贡献、等级规则、相机来源和交叉字段一致性。
- `src/facade_synth/seed_v31/material_library.py`
  - 设施复用已追踪的程序化金属和铝板材质，不引入外部资产。

## 3. 新增能力

### 3.1 城市设施

| 类型 | 主要几何语义 | 基础材质 | 公开标签 |
| --- | --- | --- | --- |
| `lamp` | 灯杆、灯臂、灯头 | `metal_v1` | `background` |
| `sign` | 立柱、标志面板 | `aluminum_panel_v1` | `background` |
| `pole` | 细长城市杆件 | `metal_v1` | `background` |
| `barrier` | 道路/人行道隔离设施 | `metal_v1` | `background` |
| `utility_box` | 接地设备箱代理结构 | `aluminum_panel_v1` | `background` |

密度为 0 时显式生成空布局；正密度按确定性候选排序放置。生成器不接受 `building_use` 参数，因此住宅、办公、商业和混合用途不会与某类设施形成固定绑定。

### 3.2 遮挡等级

| 等级 | 冻结含义 | 训练判定条件 |
| --- | --- | --- |
| Level0 | 无前景遮挡 | 组合楼层线遮挡接近 0，且无有效来源 |
| Level1 | 轻微遮挡 | 楼层线遮挡位于 0.1%～15%，至少一个有效来源 |
| Level2 | 中度遮挡 | 楼层线遮挡位于 15%～30%，一至两个有效来源 |
| Level3 | 复杂组合遮挡 | 楼层线遮挡位于 15%～30%，车辆、植被、设施三类均至少贡献 0.1% |

此外，任意训练等级只要总前景立面遮挡超过 30%，即记录 `combined_facade_occlusion_above_training_limit` 并强制转为 diagnostic。阈值没有自动降低或放宽。

### 3.3 可解释性

每个 `OcclusionScenario` 至少记录：

- `scenario_id`、等级、seed、尝试序号和来源布局 ID；
- 目标立面与楼层线的可见比例及组合遮挡比例；
- 车辆、植被、街道设施分别造成的立面和楼层线遮挡贡献；
- 每个真实遮挡对象的对象 ID、对象索引和独占前景贡献；
- `status`、`sample_kind` 和完整失败原因。

只统计相机方向上最前方对象索引，避免同一像素被多个来源重复计数。

## 4. 数据契约与兼容策略

### Generation Brief

`UrbanContextSpec` 新增：

```json
{
  "street_furniture_density": 0.5,
  "occlusion_scenario_distribution": {
    "Level0": 0.25,
    "Level1": 0.25,
    "Level2": 0.25,
    "Level3": 0.25
  }
}
```

- `street_furniture_density`：有限浮点数，范围 0～1，默认 `0.0`。
- `occlusion_scenario_distribution`：Level0～Level3 的归一化分布，默认空映射。
- Level3 需要非零植被和设施能力，否则 Brief 立即给出字段级错误。
- 四级场景映射到既有公开遮挡带：Level0=`clear`，Level1=`light_0_15`，Level2/3=`moderate_15_30`。

### Metadata 和 Scene Truth

新增：

- `scene_truth.street_furniture`
- `scene_truth.occlusion_scenario`
- `scene_truth.scenario_id`
- `building.street_object_facade_occlusion_ratio`
- `building.street_object_floorline_occlusion_ratio`

### Manifest

- 当前版本：1.7。
- 1.1～1.6 继续按各自契约读取。
- 1.7 要求 Manifest、Metadata 和 Scene Truth 中的设施布局、`scenario_id`、组合遮挡及目标建筑身份一致。
- BR-12 及更早的 Brief 只有在 BR-13 新字段均为默认值时才可沿用旧确认哈希。

## 5. 标签和训练目标影响

- 未修改九类公开构件词表。
- 街道设施、车辆、植被均为 `background`，没有新增分割类别或视觉任务。
- 未修改楼层线训练目标；Heatmap 仍由最终可见二维楼层线生成。
- 未修改 Heatmap 格式、Polyline 坐标含义或 `target_building_id`。
- RGB、Mask、Heatmap、Polyline 和遮挡测量使用同一 CameraRecipe。
- 不满足等级证据、超过 30% 立面遮挡、生成失败或使用 projection fallback 的样本不会进入训练集。

## 6. 测试结果

### BR-13 定向回归

命令：

```bash
PYTHONPATH=src /home/xzx/venvs/blender-facade-synthesis/bin/python \
  -m unittest \
  tests.test_br13_occlusion_scenario \
  tests.test_br13_schema \
  tests.test_br13_street_furniture \
  tests.test_br13_statistics_scripts -v
```

结果：22/22 通过。

### WSL BlenderProc/Blender 对象级验收

命令：

```bash
/home/xzx/venvs/blender-facade-synthesis/bin/blenderproc \
  run scripts/run_br13_blender_acceptance.py
```

结果：1/1 通过，测试耗时 21.872 秒；完整命令墙钟时间约 52.8 秒。
环境：Blender 4.2.1 LTS，BlenderProc 使用项目 WSL 虚拟环境，CPU 渲染。

验收覆盖：

- 五类设施真实 Blender 对象可生成；
- 稳定 ID 与布局记录一致；
- 所有设施接地且公开 pass index 为 `background`；
- 设施不拥有主建筑 `target_building_id`；
- 车辆、植被和街道设施的逐来源及逐对象贡献可追踪；
- Metadata 通过 Schema 校验。

### 全仓回归

命令：

```bash
PYTHONPATH=src /home/xzx/venvs/blender-facade-synthesis/bin/python \
  -m unittest discover -s tests -p 'test_*.py' -v
```

结果：共 175 项；167 项通过，8 项按 Blender 专用环境变量条件跳过，0 失败。

## 7. 100 场景真实 Blender 统计

统计条件：

- Level0～Level3 各 25 个，共 100 个场景；
- 四类建筑用途轮换：住宅、办公、商业、混合用途；
- 四类城市环境轮换；
- 车载相机：1.8 m、32 mm、距离 15.5 m、俯仰 -3°、视角 4°；
- `controlled_daylight + clear`；
- 分辨率 96×72，Cycles samples=1；
- 每个组合场景最多 4 次确定性布局尝试；
- 使用 Blender 对象索引真实测量；没有使用 projection fallback。

合并结果位于 `outputs/br13/statistics_100.json`。合并器按 `(level, seed)` 检查唯一性，并强制每级恰好 25 条。

| 等级 | 可训练 | Diagnostic | 生成失败 | 通过率 | 平均耗时 | 中位耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Level0 | 24 | 0 | 1 | 96% | 16.04 s | 14.54 s |
| Level1 | 21 | 3 | 1 | 84% | 43.42 s | 23.52 s |
| Level2 | 1 | 24 | 0 | 4% | 128.00 s | 120.71 s |
| Level3 | 2 | 23 | 0 | 8% | 213.57 s | 200.82 s |
| 合计 | 48 | 50 | 2 | 48% | 100.26 s/场景 | — |

总体：

- 100 条记录的累计样本耗时为 10025.85 秒，约 2.785 小时；分片并行仅缩短墙钟时间，不改变每个样本的记录耗时和结果。
- projection fallback：0/100。
- 生成失败：2/100，均为既有建筑入口生成异常 `ground floor has no wall bay wide enough for an entrance`，分别出现在 Level0 seed 1013 和 Level1 seed 2013；均保留为 diagnostic。
- 最大尝试耗尽：50/100；全部保留失败原因，未放宽阈值。

主要失败原因：

| 原因 | 数量 |
| --- | ---: |
| `maximum_attempts_exhausted` | 50 |
| `combined_floorline_occlusion_below_level2` | 22 |
| `combined_floorline_occlusion_below_level3` | 22 |
| `level3_requires_three_effective_sources` | 21 |
| `level2_requires_one_or_two_effective_sources` | 11 |
| `combined_facade_occlusion_above_training_limit` | 10 |

来源贡献统计：

| 来源 | 立面遮挡平均值 | 立面最大值 | 楼层线遮挡平均值 | 楼层线最大值 |
| --- | ---: | ---: | ---: | ---: |
| 车辆 | 10.6809% | 38.1268% | 2.2725% | 32.1669% |
| 植被 | 0.5624% | 3.1334% | 0.1309% | 2.7337% |
| 街道设施 | 1.1157% | 7.8071% | 0.5344% | 5.2077% |

Level3 中三类来源同时满足证据的两个可训练样本为 seed 4001 和 4025；实际总立面遮挡分别为 26.3238% 和 22.6751%，楼层线遮挡分别为 15.2462% 和 22.6432%，均未超过 30% 上限。

## 8. 性能变化

- Level0 不进行有效前景遮挡搜索，平均 16.04 秒。
- Level1 采用单个中央视线走廊指示牌，平均 43.42 秒。
- Level2 需要车辆布局和多通道真实测量，平均 128.00 秒。
- Level3 需要车辆、植被、设施三类独立贡献测量，平均 213.57 秒，最长 380.86 秒。
- 性能数字来自 96×72、1 sample 的几何和标签统计配置，不代表 1024×768、16/64 samples 的正式生产成本。

## 9. 风险

1. **Level2/Level3 可训练通过率偏低。** 当前车辆和组合遮挡几何在住宅低层边界上有效，但办公、商业和混合用途的高首层或双层高首层经常只遮挡立面、不遮挡楼层线。系统按冻结规则正确输出 diagnostic；不能通过降低 15% 下限解决。
2. **Level3 三来源同时有效较难。** 在 25 个样本中，车辆、植被、设施达到至少 0.1% 楼层线贡献的频次分别为 6、10、7；三类同时有效仅 2 个。后续若要提高生产效率，应优化可见走廊采样或按 FloorSpec 设计遮挡几何，而不是改变标签或阈值。
3. **30% 立面上限真实生效。** Level2/3 有 10 条样本因总前景立面遮挡超过 30% 被拒绝，说明仅根据楼层线区间不足以保证目标建筑证据；当前失败关闭必须保留。
4. **既有入口生成异常仍存在。** seed 1013/2013 在商业幕墙变体中因首层没有足够宽的入口墙段而失败。这不是 BR-13 新增设施导致，但会降低批量生成成功率，应在单独工作包处理建筑入口语法，不能在 BR-13 越界修复。
5. **严格真实测量成本较高。** 每个来源和对象都需要对象索引通道，组合等级越高耗时越明显。正式生产需要 Worker 级并行策略、缓存或更高效的对象贡献测量，但不得退回抽象遮挡板或投影估算。
6. **当前设施是低多边形程序化代理。** 能服务尺度、遮挡和标签一致性，但视觉细节低于受控本地资产；未来引入本地资产时必须记录资产指纹，且资产不得提供场景真值。

## 10. 未完成事项

- 未调整 Level2/Level3 的生产课程分布或提高其通过率；统计结果作为后续设计输入保留。
- 未修复既有商业幕墙入口墙段不足异常，因为它不属于 BR-13 范围。
- 未生成 1024×768、16/64 samples 的高质量 BR-13 视觉样本或正式性能基线。
- 未实现 Web Studio 对 Level0～Level3 的配置和复核界面；该工作属于后续 BR。
- 未新增任何视觉任务、公开标签或超过 30% 的训练遮挡区间。
- 未提交、未推送、未创建 PR。
- 未进入 BR-14。
