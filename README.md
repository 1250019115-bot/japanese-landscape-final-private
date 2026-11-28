# Japanese Landscape Render Skill

本课程项目研究如何在固定 Rhino 视图与像素保护条件下合成日式自然景观，并以可核验的输入、运行记录和图像展示设计结果。当前课程展示版为 B 方案，采用暖白至浅暖灰建筑表面、复层植物和自然木石材质。

## 工具与依赖

使用 Rhino 导出的固定视图 PNG、Python 3、Pillow、NumPy 和 SciPy。运行 `python -m pip install -r requirements.txt` 安装依赖。当前证据可用已有素材核查，ImageGen 仅用于历史候选或独立素材。

## 使用步骤

1. 阅读 [Skill 正本](.agents/skills/japanese-landscape-render/SKILL.md)，检查 [Rhino 测试输入](inputs/axo_original_rhino.png) 和 [AXO 坐标变换](config/axo_transform.json)。
2. 为独立视图确认建筑、道路、边界、通行和有效编辑蒙版。原稿等比对齐，固定机位和画幅。首次提交范围与素材方案统一审阅。
3. 在已授权区域以透明图层合成。以 [T1 摆放配置](tests/evidence_course_01/placement.json) 为例，经课程共享确认的配套输入就绪后，可从根目录运行下面的命令，输出到新路径。
4. 重读输出，核对尺寸、RGBA、授权范围及保护区差分，统一视觉验收。正式 4K 材质和辅助线许可分别按最终画布核验。

```sh
python -B scripts/compose_landscape_assets.py --config tests/evidence_course_01/placement.json --asset-root outputs/assets/axo -o T1_replay.png
```

## 输入、输出与课程证据

- [Rhino AXO 原图](inputs/axo_original_rhino.png) 与 [标准工作底图](outputs/prepared/axo_v24_work_base.png)。
- [AXO 正式图](outputs/final/material_b_final/axo_b_3840x2160.png) · [Plan 正式图](outputs/final/material_b_final/plan_b_3840x2160.png) · [四张 4K PNG 原始 ZIP](Japanese_Landscape_B_4K_Art_PNGs.zip) · [4K 审计](outputs/final/material_b_final/audit.json)。
- [课程测试总表](tests/test-log.md)。
- **T1 正常输入** · [执行记录](tests/evidence_course_01/T1_run.json) · [实际测试 PNG](tests/evidence_course_01/T1_axo.png)。
- **T2 合理变化** · [G-05 底图](outputs/previews/axo_v25/deepening_g05_01/g05_axo_course_candidate.png) · [材质试验 PNG](outputs/previews/axo_v25/material_b_trial_01/axo_b_warm_light_material_preview.png) · [像素记录](outputs/previews/axo_v25/material_b_trial_01/pixel_review.json)。
- **T3 缺失硬保护蒙版** · [执行记录](tests/evidence_course_01/T3_run.json) · [历史候选配准失败记录](records/AXO_第二轮局部生成测试_v2.4.md)。

## 几何保护、失败处理与限制

硬保护优先于材质和景观层。检查建筑轮廓、道路、边界、基准和通行保留区域；授权外 RGBA 必须零变化。补充材质范围与彩色辅助线范围独立核验，避免放大工作图时侵入 4K 边界。缺少蒙版、指纹不符、画幅不匹配或保护像素变化时，停止当前输出并保留上一可用版本。

严格版与艺术版分别验收。艺术版的植物遮挡仅用于课程概念表达，树位、尺度、投影深度和实际通行条件需独立空间验证。课程展示图继承历史 2 倍放大底图，本轮材质与辅助线处理直接在 4K 画布完成。完整课程历史复演需要完整课程包和相应阶段输入；本仓库整理的是课程查阅与测试证据。

运行 JSON 的提交副本已去除机器绝对路径，临时目录改写为 `<T3_TEMP_ROOT>`，保留命令含义、输入关系、退出码与实际错误。原运行记录保留于课程工作区。
