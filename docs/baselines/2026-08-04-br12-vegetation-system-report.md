# BR-12 完成报告：植被与绿化系统

日期：2026-08-04
范围：仅执行 BR-12；未进入 BR-13；未提交代码、未推送、未创建 PR。

## 1. 完成结论

BR-12 已完成。系统现已具备可复现的程序化树木、灌木和草地生成能力，并将植被作为真实 Blender 场景对象参与 RGB、深度、阴影和遮挡测量。植被不扩展公开九类构件词表，在公开构件 Mask 中始终属于 `background`。

植被生成不接收建筑用途参数，避免形成“住宅必有树木”等固定捷径。相同 seed、街区、道路、密度和尝试序号产生相同布局；不安全的布局最多重采样 12 次，耗尽后只保留为诊断样本，不会放宽遮挡门槛或进入训练数据包。

## 2. 修改文件

### 新增文件

- `src/facade_synth/vegetation_generator.py`
  - 新增不可变的 `VegetationSpec`、`VegetationLayout` 和确定性的 `VegetationGenerator`。
  - 支持 `tree`、`shrub`、`grass`，记录稳定 ID、位置、比例、高度、三维包围盒、距目标距离和布置区域。
- `src/facade_synth/vegetation_safety.py`
  - 根据 Blender 对象索引通道测量植被对立面、楼层线和主要窗口的真实遮挡贡献。
  - 实现固定安全门槛、失败原因、训练/诊断判定和失败关闭。
- `tests/test_br12_vegetation_generator.py`
  - 覆盖 seed 可复现、密度单调性、三类植被、接地、碰撞、视域相关布置和非法输入。
- `tests/test_br12_vegetation_schema.py`
  - 覆盖 Metadata、Manifest 1.6、非法输入和旧版简报兼容。
- `tests/test_br12_vegetation_safety.py`
  - 覆盖安全边界、严重失败、单窗口遮挡、逐实例贡献和最大尝试耗尽。
- `tests/test_br12_blender_vegetation.py`
  - 覆盖真实 Blender 几何、接地、稳定 ID、公开 Mask 和遮挡安全门槛。
- `scripts/run_br12_blender_acceptance.py`
  - 提供 WSL BlenderProc/Blender 对象级验收入口。
- `scripts/run_br12_vegetation_samples.py`
  - 提供低、中、高密度真实样本生成入口。

### 修改文件

- `src/facade_synth/contracts.py`
  - 向后兼容增加 `UrbanContextSpec.vegetation_density`，默认值为 `0.0`，范围为 0～1。
  - 增加 BR-12 之前已确认简报哈希的兼容校验。
- `src/facade_synth/studio.py`
  - 接受满足默认植被值条件的旧确认简报哈希，保持旧任务可读取。
- `src/facade_synth/__init__.py`
  - 保留旧导出并公开植被生成数据结构和生成器。
- `src/facade_synth/packages.py`
  - Manifest 扩展为 1.6，记录植被布局和安全测量证据。
  - 拒绝诊断植被样本和超过冻结阈值的样本进入训练包。
- `src/facade_synth/seed_v31/schema.py`
  - 增加植被布局、安全证据、类型、范围、稳定 ID 和交叉一致性校验。
- `src/facade_synth/seed_v31/material_library.py`
  - 新增 `tree_bark_v1`；叶片、灌木和草复用 `vegetation_base_v1`。
- `src/facade_synth/seed_v31/blender_scene_v3.py`
  - 建立低多边形实体树干、叶冠、灌木和草地几何及对象索引通道。
  - 植被共享 Mesh，公开构件 pass index 固定为 `background`。
- `src/facade_synth/seed_v31/blenderproc_facade_v3.py`
  - 接入植被布局、最多 12 次确定性重采样、安全测量和诊断失败关闭。
- `src/facade_synth/seed_v31/render_outputs_v3.py`
  - 写出植被布局、安全结果和建筑植被遮挡指标。
- `tests/test_material_library.py`
  - 增加树皮材质及植被材质绑定回归。

## 3. 实现能力

### 3.1 植被类型与几何

| 类型 | 程序化几何 | 基础材质 | 接地方式 |
| --- | --- | --- | --- |
| `tree` | 八边圆柱树干和两层低多边形实体叶冠 | `tree_bark_v1`、`vegetation_base_v1` | 树干根部 `z=0` |
| `shrub` | 两个重叠实体椭球叶冠 | `vegetation_base_v1` | 包围盒底部 `z=0` |
| `grass` | 低矮实体草簇/草地斑块 | `vegetation_base_v1` | 斑块底部 `z=0` |

未下载外部植被资产，未使用透明贴图或隐藏资产路径。

### 3.2 布局约束

植被可布置在以下空间语义区域：

- `building_side_green_strip`
- `opposite_side_green_strip`
- `branch_green_strip`

生成器检查：

- 植被不与任何建筑三维包围盒相交；
- 植被不进入道路或交叉口；
- 植被不包围或穿过相机；
- 植被实例之间不重叠；
- 根部接触地面；
- 优先选择相机朝向主建筑的前向视线走廊，并靠近立面两侧的安全区域。

实现收尾阶段发现原候选排序错误地优先选择距主建筑最远的位置，使低、中、高三档植被全部落在距主建筑约 90～122 米的道路端点，三档 RGB 完全相同。现已改为优先前向视线走廊及主建筑边缘安全位置，并新增 `test_positive_density_places_view_relevant_greenery_near_target_edges` 防止回归。

### 3.3 遮挡安全门槛

| 指标 | 训练样本上限 |
| --- | ---: |
| 植被目标立面遮挡 | 15% |
| 植被楼层线遮挡 | 15% |
| 面积至少 16 像素的单个主要窗口遮挡 | 30% |
| 全部非目标前景总立面遮挡 | 30% |

遮挡由 Blender 对象索引渲染结果测量，不根据植被数量、位置或估计面积推断。最多执行 12 次确定性布局尝试；失败样本写入原因并标记为 `diagnostic`，不得进入训练数据包。

## 4. 标签和训练目标影响

- 未修改九类公开构件词表。
- 所有植被在公开构件 Mask 中均为 `background`。
- 未新增植被分割、检测或分类训练目标。
- 未修改楼层线任务定义；Heatmap 仍来自最终可见楼层线折线。
- RGB、Mask、Heatmap、Polyline 和遮挡测量使用同一个 CameraRecipe。
- 植被会通过真实可见性影响场景，但不会改变主建筑 `target_building_id`、楼层结构或窗口所属 `FloorSpec`。

## 5. 数据契约与兼容策略

### Generation Brief

新增字段：

```json
{
  "urban_context": {
    "vegetation_density": 0.55
  }
}
```

- 类型：有限浮点数；
- 范围：0～1；
- 默认值：`0.0`；
- `0.0` 保持 BR-11 及更早版本行为；
- 旧简报缺少该字段时按 `0.0` 读取；
- 非默认植被密度不能借用旧版简报哈希授权。

### Metadata

新增证据：

- `scene_truth.vegetation`
- `scene_truth.vegetation_safety`
- `building.vegetation_facade_occlusion_ratio`
- `building.vegetation_floorline_occlusion_ratio`

每个植被实例至少记录：

- `vegetation_id`
- `species_type`
- `position`
- `scale`
- `height`
- `bbox3d`
- `distance_to_target`
- `placement_zone`

### Manifest

- 当前版本：1.6；
- 1.1～1.5 继续按各自原契约读取；
- 1.6 要求 Manifest、Metadata 和 Scene Truth 中的植被证据一致；
- `vegetation_density` 必须与已确认 Generation Brief 一致；
- `sample_kind=diagnostic` 或任何遮挡指标超过冻结上限时，发布门禁拒绝该样本进入训练包。

## 6. 测试结果

### BR-12 定向回归

命令：

```bash
PYTHONPATH=src /home/xzx/venvs/blender-facade-synthesis/bin/python \
  -m unittest \
  tests.test_br12_vegetation_generator \
  tests.test_br12_vegetation_schema \
  tests.test_br12_vegetation_safety -v
```

结果：13/13 通过。

### WSL BlenderProc/Blender 对象级验收

- Blender：4.2.1 LTS；
- 验收测试：1/1 通过；
- 测试耗时：8.478 秒；
- 验证通过：树、灌木、草生成，植被接地，稳定 ID 可追踪，公开 Mask 为 `background`，Metadata 合法，遮挡安全门槛满足。

### 全仓回归

命令：

```bash
PYTHONPATH=src /home/xzx/venvs/blender-facade-synthesis/bin/python \
  -m unittest discover -s tests -v
```

结果：共发现 152 项，其中 145 项通过，7 项按 Blender 专用环境变量条件跳过，无失败。BR-12 的 Blender 专用测试已通过上述独立真实验收执行。

### 数据集校验

对低、中、高三档分别执行：

```bash
PYTHONPATH=src /home/xzx/venvs/blender-facade-synthesis/bin/python \
  -m facade_synth.seed_v31.validate_dataset outputs/br12_samples/<profile>
```

三档均为 1 个样本、0 个数据错误。

## 7. 真实样本结果

固定条件：

- seed：1001；
- 分辨率：256×192；
- Cycles samples：1；
- 建筑：住宅 `residential_recessed`；
- 光照：`controlled_daylight + clear`；
- 相机：车载，1.8 米，32 mm，距离 15.5 米，俯仰 -3°，视角 4°；
- 无车辆、无抽象遮挡板；
- 最多 12 次植被安全尝试。

| 档位 | 密度 | 实例数 | 树/灌木/草 | 选中尝试 | 植被立面遮挡 | 楼层线遮挡 | 最大单窗遮挡 | 结果 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| low | 0.20 | 7 | 1/3/3 | 3 | 0.4036% | 0% | 0% | trainable |
| medium | 0.55 | 12 | 1/6/5 | 3 | 0.4036% | 0% | 0% | trainable |
| high | 0.90 | 17 | 2/8/7 | 3 | 0.4036% | 0% | 0% | trainable |

三档 RGB 的 SHA256 均不同，证明密度变化已真实进入成像。公开 Mask 保持九类语义，Heatmap 与可见楼层线对齐，植被未异常覆盖主要窗口。

样本位置：

- `outputs/br12_samples/low`
- `outputs/br12_samples/medium`
- `outputs/br12_samples/high`

## 8. 渲染性能变化

- 三档真实样本生成总耗时约 138.1 秒，即平均约 46.0 秒/最终样本。
- 每档最终都在第 3 次确定性尝试满足安全门槛；每次尝试需要重建植被布局并执行多次对象索引真值渲染，因此成本明显高于不带植被的单次场景渲染。
- 独立对象级验收耗时 8.478 秒。
- 当前性能数字来自 256×192、1 sample 的几何与标签验收配置，不代表 1024×768、16/64 samples 的正式生产成本。

## 9. 风险

- 当前低多边形植被用于场景真实性、尺度参照和可控遮挡，外观细节低于经过质量控制的本地树木资产。后续引入本地资产时必须记录资产指纹，且资产不得提供场景真值。
- 植被安全搜索会增加生成时间。高密度、近距离、窄街或强斜视场景可能需要更多重采样，甚至失败关闭为诊断样本。
- 本次三档样本为同一 seed、相机和建筑的对比验收，最终均选中 attempt 3；批量课程仍需统计不同 seed、建筑用途、道路宽度和相机来源下的通过率与分布覆盖。
- 256×192、1 sample 仅适合检查几何、标签和遮挡链路，不能评价正式训练数据的视觉噪声、叶片细节和边缘质量。
- 当前树种使用抽象 `species_type` 三类词汇，不表达具体植物学树种，也不应被解释为树种识别真值。

## 10. 未完成事项

- 未生成 1024×768、16/64 samples 的正式视觉质量样本或批量性能基准。
- 未执行跨四类建筑用途、手机/车载相机、窄/普通/宽街组合的植被分布统计；这属于后续批量验收，不改变 BR-12 已完成的能力。
- 未引入本地高质量树木资产、季节变化、风动画或植物学树种体系。
- 未新增任何植被训练目标或公开分割类别。
- 未提交、未推送、未创建 PR。
- 未进入 BR-13。
