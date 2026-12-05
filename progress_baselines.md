# LiveCrowd 对比方法（Baselines）最新进度

> 本方法进度见 `progress_ours.md`；完整对比矩阵与实验规划见 `guidance/02_benchmark_and_baselines.md`。  
> 最后更新：2026-12-05

---

## 1. 统一评测契约（所有对比方法强制遵守）

- **输入限制**：推理期仅允许读取 **Cam A 首帧 `I0`** + **目标 SMPL-X 动作序列** + **相机内外参**；严禁读取目标视角（Cam B/C/D）的 GT 图像或 GT mask。
- **评测口径**：统一在 `outputs/multi_dataset/20261205082027-public_benchmark_v1/` 的 6 个零泄漏场景上，使用 `src/eval/unified_eval.py`（`832×480` 全画幅 + 统一 `eval_masks/`）计算指标。

---

## 2. 对比方法清单与当前状态

| 方法 | 年份/来源 | 类别 | 当前状态 | 备注 / 本地位置 |
|---|---|---|---|---|
| **Coarse 4DGS (LHM++ baseline)** | 内部基线 | 单图 4DGS 重建 | **已完成 (Stage 1)** | 3 代表性场景已跑通并入表 |
| **CrowdGaussian** | CVPR 2026 | 多人单图/稀疏视角 3DGS | **待复现核验 (Stage 2a)** | 本地已有初步复现 `/mnt/d/yunfei/dygsa/DCR`，需核验正确性与充分性并接入统一评测 |
| **其余 2026 顶会方法** | CVPR/ICCV/ECCV/SIGGRAPH 2026 | 单图/少视角人体与视频驱动 | **待接入 (Stage 2b)** | 面向 2027 投稿，逐步替换早期 2025 基线 |

---

## 3. 下一步计划（Stage 2）

1. **Stage 2a（`CrowdGaussian` 核验与评测）**：检查 `/mnt/d/yunfei/dygsa/DCR` 的输入契约、训练/推理设置是否充分正确，跑通公共基准 6 场景并输出 `metrics.json` 与 `3×9` 诊断 Panel。
2. **Stage 2b（补充 2026 顶会对比方法）**：按 `guidance/02_benchmark_and_baselines.md` 逐一接入并统一口径评测。
