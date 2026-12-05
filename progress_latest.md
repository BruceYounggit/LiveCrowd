# LiveCrowd 最新进度摘要（供网页端快速读取）

> 完整历史台账见 `progress.md`；本文件仅保留当前有效状态、最新实验结果与下一步计划。  
> 最后更新：2026-12-05

---

## 1. 项目定位与当前阶段

- **任务定义**：单张参考图 `I0`（Cam A 首帧）+ 目标 **SMPL-X 动作序列** + **相机内外参** → 驱动多人动态场景（4DGS 粗重建 + 扩散精修），输出同视角、跨视角与 360° 自由环绕视角视频。
- **当前阶段**：**Stage 0 & Stage 1 已完成**，待启动 **Stage 2（Baseline 与 2026 顶会方法对比，含 `CrowdGaussian`）**。
- **工程与实验规范**：见 `AGENTS.md`（`outputs/<dataset>/<YYYYMMDDHHMMSS>-<exp_name>/`、`3×9` 初/中/末三时刻诊断 Panel、零泄漏评测红线）。

---

## 2. 公共评测基准（Stage 0，已完成）

- **基准目录**：`outputs/multi_dataset/20261205082027-public_benchmark_v1/`
- **6 个零泄漏测试场景**（与 V4 训练集 666 对 / 325 序列交集严格为 0）：
  - Harmony4D：`harmony4d_01_hugging_001`、`harmony4d_01_hugging_002`、`harmony4d_08_ballroom2_007`、`harmony4d_08_ballroom2_008`、`harmony4d_06_sword3_001`
  - EgoHumans：`egohumans_02_legoassemble_001`
- **统一评测与诊断工具**：
  - `src/eval/unified_eval.py`：`832×480` 全画幅统一口径，计算 `FG-PSNR`、`FG-SSIM`、`FG-LPIPS`、`DINO-I`、`CLIP-I`、`E_warp (tOF)`、`Orbit DINO-I`。
  - `src/eval/make_diagnostic_panels.py`：生成 `init / mid / end` 三时刻 `3×9` 全模态诊断 Panel。

---

## 3. 最新实验结果：Stage 1 干净重跑（2026-12-05）

使用当前最新管线（`run_dynamic_clip.py` + `render_orbit_conditions.py` + 冻结 `V4` 自回归精修 `infer_autoregressive.py`）在 3 个代表性场景从头干净重跑（`Coarse 4DGS` → `V4 refined`）：

| 场景 | Same FG-PSNR↑ | Same DINO-I↑ | Same $E_{\text{warp}}$↓ | Cross FG-PSNR↑ | Cross DINO-I↑ | Cross CLIP-I↑ | Orbit DINO-I↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `harmony4d_01_hugging_001` | 18.76 → **18.61** | 0.6836 → **0.8558** | 2.86 → **5.30** | 19.07 → **18.97** | 0.6082 → **0.6888** | 0.7925 → **0.8494** | 0.5976 → **0.6700** |
| `harmony4d_08_ballroom2_007` | 16.52 → **15.93** | 0.7336 → **0.8006** | 6.94 → **11.69** | 16.42 → **16.53** | 0.6747 → **0.6706** | 0.7871 → **0.7750** | 0.6642 → **0.6472** |
| `egohumans_02_legoassemble_001` | 17.69 → **17.53** | 0.5792 → **0.6105** | 4.94 → **6.63** | 16.08 → **16.10** | 0.7971 → **0.8242** | 0.8575 → **0.8098** | 0.5462 → **0.5843** |

### 核心诊断结论（来自 `3×9` Panel 与指标）
1. **语义/身份一致性提升，但像素对齐与时序稳定性下降**：`V4 refined` 在同视角 `DINO-I` 全面提升（`+0.03` ~ `+0.17`），但 `FG-PSNR` 持平或略降，且时序光流误差 $E_{\text{warp}}$ 在 3 个场景均显著上升。
2. **ROI 回贴边界色差**：`Refined RGB` 回贴到统一灰底全画幅时，ROI 矩形框存在轻微色差边界。
3. **远距离小尺度人群退化**：`ballroom2_007`（前景占比仅 `1.3%–2.0%`）在跨视角与环绕视角下 `DINO-I` 未升反降。

---

## 4. 冻结权重与关键资产

- `outputs/liverefiner/v4_fg_roi_refiner/checkpoint_step1000.pt`（当前默认冻结精修权重）
- `outputs/liverefiner/v2_coarse_anchored/checkpoint_step1000.pt`
- `outputs/liverefiner/phase2/checkpoint_step1000.pt`
- `outputs/thuman21_refiner/checkpoints_v2/best.pt`
- `outputs/01_hugging_clip0/lorm_delivery/lorm_lora_step0128.pt`

---

## 5. 下一步计划

1. **Stage 2**：在统一公共基准上复现并评测对比方法（含 CVPR 2026 `CrowdGaussian` `/mnt/d/yunfei/dygsa/DCR` 及其他 2026 顶会方法）。
2. **Stage 3+**：针对 Stage 1 暴露的时序闪烁（$E_{\text{warp}}$ 上升）、ROI 回贴边界与远景小目标退化进行方法升级与消融实验。
3. **论文撰写**：在 `paper_out/` 下以 LaTeX 撰写，扩展部分说明可接入预训练 Text2Motion 模型支持文本驱动。
