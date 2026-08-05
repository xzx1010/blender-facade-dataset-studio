# BR-06 完成报告：建立程序化材质库

日期：2026-08-02
范围：仅执行 BR-06；未进入 BR-07。

## 1. 修改文件

- `src/facade_synth/seed_v31/material_library.py`
  - 新增不可变、可序列化、可校验的程序化材质库。
  - 提供建筑材质、城市基础材质和植被基础材质共 11 个 `material_id`。
  - 以场景 seed 和材质 ID 通过 SHA-256 派生稳定材质 seed。
  - seed 只影响粗糙度、法线强度和米制尺度等微表面参数；基色固定。
  - 使用 Geometry Position 和 Mapping 节点，不依赖外部贴图或 UV。
  - 增加 Blender 材质创建与缺失/外部纹理检查。
- `src/facade_synth/seed_v31/blender_scene_v3.py`
  - V3 场景改用材质库，并把 `material_id`、版本、seed、参数写入 Blender 材质属性。
  - 同一 `material_id` 在一个场景中只创建一个 Blender Material，多个 binding 复用该材质。
  - 详细几何对象改为复用 unit-cube mesh，保持对象尺寸、变换、语义标签和稳定 ID 不变，避免大量 Blender operator 调用造成构建退化。
  - 场景记录 `material_library_json`。
- `src/facade_synth/seed_v31/render_outputs_v3.py`
  - 将可选材质库写入 `generation_params.material_library`。
- `src/facade_synth/seed_v31/schema.py`
  - 增加可选材质库字段的完整类型、版本、范围和引用校验。
  - 保持 `synthetic_facade_mvp/v1` 主 Schema 版本不变。
- `src/facade_synth/seed_v31/blender_scene.py`
  - `_create_ground()` 支持可选材质参数，保留旧调用方式。
- `tests/test_material_library.py`
  - 覆盖 seed 可复现、参数约束、不可变性和非法输入。
- `tests/test_br06_blender_materials.py`
  - 覆盖 Blender 材质属性、节点、无 missing texture、无 Image Texture 和 mask 稳定性。
- `tests/test_urban_schema_contracts.py`
  - 覆盖材质库 Metadata 合法、非法和旧数据兼容。

## 2. 新增材质类型

建筑：`exterior_paint_v1`、`face_tile_v1`、`stone_v1`、`concrete_v1`、`aluminum_panel_v1`、`glass_v1`。
城市基础：`road_v1`、`sidewalk_v1`、`curb_v1`、`metal_v1`。
植被基础：`vegetation_base_v1`。

每个材质包含：

```json
{
  "material_id": "concrete_v1",
  "version": "1.0.0",
  "seed": 123,
  "parameters": {
    "base_color": [0.68, 0.66, 0.60, 1.0],
    "roughness": 0.65,
    "normal_strength": 0.13,
    "scale_m": 0.55
  }
}
```

## 3. 公开数据契约与兼容策略

已按用户授权扩展公开 Metadata 契约：`generation_params.material_library` 为可选字段，不改变主 Schema 版本和既有必需字段。旧 Metadata 不包含该字段时继续读取和校验通过；新字段存在时必须完整、可追踪并通过范围校验。旧接口 `_create_material()`、`asset_paths` 和 `legacy_v3` 保留。

程序化材质不提供新训练标签，不改变九类构件词表、Mask、Heatmap、Polyline 或训练目标。道路、人行道和植被材质仅作为材质库能力声明，本 BR 未添加车辆、道路、植被几何，也未实现环境遮挡。

## 4. 渲染性能变化

- 早期详细场景构建在约 1466 个细节对象上出现严重退化。
- 根因是逐对象 Blender primitive operator 调用；材质重复创建不是唯一根因。
- 采用共享 unit-cube mesh 后，`legacy_v3` 和 `detailed_v1` 均成功构建；BR-06 96x72、1 sample 场景验收通过。
- 真实样本的 `run_summary.json` 记录 `render_backend=blenderproc_blender`、`projection_fallback_count=0`。

## 5. 测试结果

- Python unittest：64 项通过，2 项 Blender 专用测试在非 Blender 进程中按设计跳过。
- Blender 材质验收：1 项通过，18.749 秒；检查通过：无 missing texture、无外部 Image Texture、节点可追踪、材质属性完整、mask 稳定。
- Blender 仅构建验收：1 项通过，11.247 秒。
- 场景构建诊断：`legacy_v3`、`detailed_v1` 均通过。
- 真实训练样本包：1 个样本，RGB、Mask、Heatmap、Polyline、Metadata 全部写出；材质库包含 11 种材质，`material_library` schema 为 `procedural_materials/v1`，fallback 为 0。

## 6. 风险

- 程序化节点会增加 Cycles 首次 shader 编译和每帧材质评估成本；当前验收规模可接受，正式高分辨率批量生成仍需按 BR-00 基线持续监控。
- 共享 unit-cube mesh 改变 Blender 数据块组织，但不改变对象级 stable ID、尺寸、语义标签、instance ID 或 scene truth；如后续需要独立网格编辑，应单独设计并评估。
- `asset_paths` 的可选外部视觉资产接口仍保留；BR-06 正式样例使用空资产路径，未引入不可追踪贴图。

## 7. 未完成事项

- 未实现夜景、天气、严重破败效果。
- 未实现车辆、植被、道路环境几何或环境遮挡控制。
- 未进入 BR-07。
