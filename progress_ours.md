# LiveCrowd（本方法）最新进度

> 完整历史台账见 `progress.md`；对比方法进度见 `progress_baselines.md`。  
> 最后更新：2026-12-05

---

## 1. 任务定义与当前阶段

- **任务定义**：单张参考图 `I0`（Cam A 首帧）+ 目标 **SMPL-X 动作序列** + **相机内外参** → 4DGS 粗重建 + 扩散精修，输出同视角、跨视角与 360° 自由环绕视角视频。
- **当前阶段**：**Stage 0（公共基准）与 Stage 1（最新管线干净重跑）已完成**，待启动 Stage 2（对比方法评测）与 Stage 3+（方法升级）。

---

## 2. 公共评测基准（Stage 0，已完成）

- **基准目录**：`outputs/multi_dataset/20261205082027-public_benchmark_v1/`
- **6 个零泄漏测试场景**（与 V4 训练集 666 对 / 325 序列交集为 0）：
  - Harmony4D：`harmony4d_01_hugging_001`、`harmony4d_01_hugging_002`、`harmony4d_08_ballroom2_007`、`harmony4d_08_ballroom2_008`、`harmony4d_06_sword3_001`
  - EgoHumans：`egohumans_02_legoassemble_001`
- **统一评测脚本**：`src/eval/unified_eval.py`（`832×480` 全画幅统一口径）与 `src/eval/make_diagnostic_panels.py`（`init / mid / end` 三时刻 `3×9` 诊断 Panel）。

---

## 3. 最新实验结果：Stage 1 干净重跑（2026-12-05）

基于最新管线（`run_dynamic_clip.py` + `render_orbit_conditions.py` + 冻结 `V4` 自回归精修 `infer_autoregressive.py`）在 3 个代表性场景从头干净重跑（`Coarse 4DGS` → `V4 refined`）：

| 场景 | Same FG-PSNR↑ | Same DINO-I↑ | Same $E_{\text{warp}}$↓ | Cross FG-PSNR↑ | Cross DINO-I↑ | Cross CLIP-I↑ | Orbit DINO-I↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `harmony4d_01_hugging_001` | 18.76 → **18.61** | 0.6836 → **0.8558** | 2.86 → **5.30** | 19.07 → **18.97** | 0.6082 → **0.6888** | 0.7925 → **0.8494** | 0.5976 → **0.6700** |
| `harmony4d_08_ballroom2_007` | 16.52 → **15.93** | 0.7336 → **0.8006** | 6.94 → **11.69** | 16.42 → **16.53** | 0.6747 → **0.6706** | 0.7871 → **0.7750** | 0.6642 → **0.6472** |
| `egohumans_02_legoassemble_001` | 17.69 → **17.53** | 0.5792 → **0.6105** | 4.94 → **6.63** | 16.08 → **16.10** | 0.7971 → **0.8242** | 0.8575 → **0.8098** | 0.5462 → **0.5843** |

### 核心诊断结论（来自 `3×9` Panel 与指标）
1. **语义/身份一致性提升，但像素对齐与时序稳定性下降**：`V4 refined` 同视角 `DINO-I` 全面提升（`+0.03` ~ `+0.17`），但 `FG-PSNR` 持平或略降，且时序光流误差 $E_{\text{warp}}$ 在 3 个场景均显著上升。
2. **ROI 回贴边界色差**：`Refined RGB` 回贴到统一灰底全画幅时，ROI 矩形框存在轻微色差边界。
3. **远距离小尺度人群退化**：`ballroom2_007`（前景占比仅 `1.3%–2.0%`）在跨视角与环绕视角下 `DINO-I` 未升反降。

---

## 4. 冻结权重与下一步

- **冻结权重**：`outputs/liverefiner/v4_fg_roi_refiner/checkpoint_step1000.pt`（默认精修）、`v2_coarse_anchored/checkpoint_step1000.pt`、`phase2/checkpoint_step1000.pt`、`thuman21_refiner/checkpoints_v2/best.pt`、`lorm_lora_step0128.pt`。
- **下一步**：针对 Stage 1 暴露的时序闪烁（$E_{\text{warp}}$）、ROI 回贴边界与远景小目标退化进行方法升级与消融（Stage 3+），并在 `paper_out/` 撰写 LaTeX 论文。
