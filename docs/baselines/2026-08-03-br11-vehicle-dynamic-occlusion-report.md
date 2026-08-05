# BR-11 完成报告：车辆与动态遮挡系统

日期：2026-08-03
范围：仅执行 BR-11；未进入 BR-12；未提交代码、未推送、未创建 PR。

## 1. 修改文件

### 新增文件

- `src/facade_synth/vehicle_generator.py`
  - 新增不可变的 `VehicleSpec`、`VehicleLayout` 和确定性的 `VehicleGenerator`。
  - 支持 `sedan`、`SUV`、`truck`、`bus`，以及 `parked`、`moving_proxy` 状态。
  - 支持 `lane`、`parking`、`intersection` 三类位置语义。
  - 记录稳定 `vehicle_id`、三维包围盒、位置、旋转和到目标建筑的距离。
- `src/facade_synth/occlusion_controller.py`
  - 新增 `OcclusionController`，根据 Blender 对象索引渲染结果测量车辆造成的立面和楼层线遮挡。
  - 支持 0%、10%、30%、50% 四档请求，逐次重采样车辆布局并失败关闭。
  - 记录每辆车对目标立面和楼层线的遮挡贡献。
- `tests/test_br11_vehicle_generator.py`
  - 覆盖车辆类型、状态、道路约束、碰撞约束、交叉分布和 seed 可复现。
- `tests/test_br11_occlusion_controller.py`
  - 覆盖无遮挡、轻度、中度、重度遮挡，冻结区间、失败关闭和诊断样本规则。
- `tests/test_br11_blender_vehicle.py`
  - 覆盖 Blender 车辆几何、接地、道路位置、对象身份和公开 Mask 映射。
- `scripts/run_br11_blender_acceptance.py`
  - 提供 WSL BlenderProc/Blender 对象级验收入口。
- `scripts/run_br11_occlusion_samples.py`
  - 提供可配置 seed、相机距离、遮挡目标和尝试次数的真实样本生成入口。

### 修改文件

- `src/facade_synth/__init__.py`
  - 保留旧导出并公开 BR-11 车辆与遮挡控制接口。
- `src/facade_synth/packages.py`
  - Manifest 扩展到 1.5，写入车辆和遮挡证据。
  - 50%遮挡及未命中冻结区间的样本禁止进入训练包。
  - 保持 Manifest 1.1～1.4 读取兼容。
- `src/facade_synth/seed_v31/blender_scene_v3.py`
  - 创建程序化车辆几何、车辆对象索引通道和目标建筑通道。
  - 依据真实渲染结果计算车辆遮挡，不使用车辆数量或预估面积代替。
- `src/facade_synth/seed_v31/blenderproc_facade_v3.py`
  - 接入车辆布局重采样、遮挡控制、诊断样本状态和命令行生成参数。
- `src/facade_synth/seed_v31/material_library.py`
  - 将既有城市基础材质绑定到程序化车辆几何；未下载或引用外部车辆资产。
- `src/facade_synth/seed_v31/render_outputs_v3.py`
  - 写出车辆布局、遮挡控制结果、分车辆贡献和训练资格元数据。
- `src/facade_synth/seed_v31/schema.py`
  - 增加车辆布局和车辆遮挡证据的类型、范围、必需字段及一致性校验。
- `tests/test_urban_schema_contracts.py`
  - 增加 Manifest 1.5、新 Metadata、非法输入及旧版本兼容测试。

## 2. 实现能力

### 车辆生成

车辆由可复现的程序化几何生成，不依赖外部资产。每辆车至少记录：

```json
{
  "vehicle_id": "br11_street_1001_vehicle_002_001",
  "vehicle_type": "sedan",
  "state": "parked",
  "placement": "parking",
  "bbox3d": {},
  "position": [0.0, 0.0, 0.0],
  "rotation": 0.0,
  "distance_to_target": 12.4
}
```

生成器约束车辆位于有效道路、车位或交叉口区域，并检查车辆之间、车辆与建筑以及车辆与相机的碰撞。相同输入 seed、道路拓扑、目标建筑和尝试序号会得到相同布局。

### 动态遮挡控制

遮挡控制采用真实 Blender 对象索引通道，建立以下链路：

```text
车辆布局
  -> Blender车辆几何
  -> 目标建筑与车辆对象索引渲染
  -> 目标立面实际遮挡像素
  -> 可见楼层线变化
  -> 分车辆遮挡贡献
  -> 训练/诊断判定
```

冻结区间如下：

| 请求档位 | 接受区间 | 样本用途 |
| --- | --- | --- |
| 0% | 0～0.1% | 训练候选 |
| 10% | 8～12% | 训练候选 |
| 30% | 27～30% | 训练候选 |
| 50% | 45～55% | 仅诊断 |

10%和30%训练候选还必须满足 BR-04 的任务可见性门槛，且全部非目标前景造成的总立面遮挡不得超过30%。控制器耗尽最大尝试次数仍未命中时，样本保留为诊断结果，不会自动放宽阈值。

## 3. 标签影响

- 未新增公开分割类别，九类构件词表保持不变。
- 所有车辆像素在公开构件 Mask 中均为 `background`。
- 车辆不作为训练目标，仅作为真实前景遮挡物和场景元数据对象。
- 楼层线训练目标仍为可见折线生成的 Heatmap，Heatmap 格式未改变。
- `building.occlusion_ratio` 继续表示全部非目标前景造成的目标立面总遮挡，不改变旧语义。
- 新增独立统计：
  - `vehicle_facade_occlusion_ratio`
  - `vehicle_floorline_occlusion_ratio`
  - `per_vehicle.occlusion_contribution`

RGB、Mask、Heatmap 和对象索引遮挡测量使用同一个 CameraRecipe，车辆只会通过真实可见性改变楼层线和 Heatmap，不会污染主建筑类别标签。

## 4. Metadata 与 Manifest 兼容策略

- 新车辆布局 Schema：`procedural_vehicles/v1`。
- 新遮挡控制记录：`vehicle_occlusion/v1`。
- Manifest 当前版本：1.5。
- Manifest 1.1、1.2、1.3、1.4 继续按原契约读取和校验。
- 旧 Metadata 不包含车辆字段时仍可读取；新字段存在时必须通过类型、范围、引用、稳定 ID 和遮挡一致性校验。
- 训练包发布门禁会读取遮挡状态、样本用途和失败原因；诊断样本以及控制失败样本不能进入训练包。

## 5. 测试结果

### Windows 回归

- BR-11 核心定向回归：68/68 通过。
- 除 FastAPI Web 测试外的全仓回归：135/135 通过。
- 其中6项 Blender 专用测试在普通 Python 进程中按设计跳过。
- FastAPI Web 测试未运行：Windows bundled Python 环境未安装 `fastapi`；本 BR 未修改 Web 生产逻辑。

### WSL BlenderProc/Blender 验收

- Blender：4.2.1。
- BR-11 对象级验收：1/1 通过。
- 车辆接地、道路约束、对象 ID、公开 Mask=`background` 和标签对齐检查通过。
- 四个遮挡档位的验收数据集均通过 `validate_dataset()`，无数据结构错误。

### 最终失败关闭复核

使用 seed 1025、相机距离9.5米、最大12次尝试重新生成10%样本：

- 楼层线车辆遮挡：8.7751%。
- 目标立面车辆遮挡：15.1508%。
- 控制状态：`failed`。
- 样本用途：`diagnostic`。
- 失败原因：`facade_occlusion_outside_frozen_band`、`maximum_attempts_exhausted`。
- `validate_dataset()`：1个样本，0个错误。

该结果证明数据结构合法与训练资格是两项独立检查：样本虽然可被完整读取和诊断，但因未同时满足冻结遮挡区间，不会进入训练数据集。

## 6. 真实样本结果

验收汇总：`outputs/br11_final_smoke/br11_acceptance_summary.json`。

| 样本 | seed | 请求遮挡 | 实际楼层线车辆遮挡 | 总立面遮挡 | 结果 | 尝试次数 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `clear_00` | 1001 | 0% | 0% | 0% | 训练候选 | 1 |
| `light_10_trainable` | 1025 | 10% | 8.2028% | 14.78% | 训练候选 | 6 |
| `moderate_30_trainable` | 1001 | 30% | 29.6610% | 16.09% | 训练候选 | 3 |
| `diagnostic_50` | 1001 | 50% | 53.7606% | 44.63% | 仅诊断 | 4 |

每个样本均输出 RGB、Mask、Heatmap 和 Metadata。10%与30%样本满足冻结区间及训练门禁；50%样本即使命中请求区间，也因超过首版训练遮挡上限而只能作为诊断样本。

## 7. 性能与风险

- 遮挡控制成本明显高于普通场景生成。每次布局尝试需要构建车辆并执行多次对象索引渲染，10%样本在验收中需要6次尝试，失败关闭复核需要12次尝试。
- 10%和30%档位并非对所有建筑高度、相机距离、焦距和道路横断面都可达。当前策略保留冻结阈值并失败关闭，不以放宽标签或遮挡限制换取通过率。
- 当前验收样本为256×192、1 render sample 的烟雾质量，适合验证几何、标签和遮挡链路，不代表正式数据视觉质量。
- 256×192下高层建筑的部分窗洞或窄楼层构件投影可能不足1像素。正式生产建议保持既定1024×768分辨率，并使用16 samples进行检查、64 samples生成最终数据。
- 程序化代理车辆满足遮挡、尺度和身份追踪目标，但外观精细度仍低于经过质量控制的本地车辆资产；引入本地资产时必须继续记录资产指纹，且不能让资产提供场景真值。

## 8. 未完成事项

- 未实现行人、植被、天气或其他后续环境系统。
- 未把车辆扩展为任何公开训练类别或训练任务。
- 未实现车辆真实动力学；`moving_proxy` 只表达可复现的场景状态，不包含运动模糊或时序模拟。
- 未执行正式1024×768、64 samples的批量性能基准；应在后续生产验收中单独记录。
- 未提交、未推送、未创建 PR。
- 未进入 BR-12。
