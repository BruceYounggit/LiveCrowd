# 03 · 全新出发重跑诊断、消融设计与分阶段执行手册（面向 2027 投稿）

本文件按你的要求**彻底清空历史包袱，重新出发**：不再预设此前的任何旧实验结论或局部瓶颈，而是**先用当前最新的 Pipeline 代码从头干净跑通端到端结果，输出初/中/末三时刻 `3×9` 全模态诊断 Panel，亲眼看清当前最新管线在三个视角与各个模态上的真实表现与问题，再据此决定方法改进方向**。

---

## 1. 重新出发的核心原则（Clean-Slate First, Evidence-Driven Next）

1. **只信最新代码的一手实测产物**：历史存量目录仅作权重与只读数据参考，一切问题判断必须建立在本次全新重跑产出的 `metrics.json` 与 `panels/` 之上。
2. **全模态透明诊断（不黑盒看总分）**：任何指标波动或视觉瑕疵都必须通过标准 `3×9` 诊断图精准归因到具体环节——究竟是：
   - **相机/SMPL-X 对齐偏差**（对比 `Depth` / `Normal` / `FG Mask` 与 `GT RGB` 轮廓）；
   - **多人遮挡分割或实例归属错误**（检查 `FG Mask` 与 `Instance Map` 在拥抱/交错处是否吞背景、漏肢体或串 ID）；
   - **Stage-1 4DGS 粗渲染退化**（观察 `Coarse RGB` 在跨视角/自由视角的几何完整度、拉伸形变、色彩与盲区质量）；
   - **Stage-2 视频扩散精修问题**（对比 `Coarse RGB`、`Refined RGB`、`GT RGB` 与 `Error / Diff` 列，看精修器是在恢复真实纹理，还是在引入色偏、模糊、闪烁或跨窗跳变）。
3. **先诊断，经你审片确认后再改模型**：Stage 1 只跑最新现有代码并出齐诊断报告，绝不提前盲目改架构或启动大训练。

---

## 2. Stage 1 全新重跑与诊断规范（第一步立即执行的核心任务）

### 2.1 当前最新 Pipeline 代码链路梳理
重跑将直接串联仓库内当前最新的主干模块，不掺杂单场景手工补丁：
1. **数据与相机标准化**：去畸变针孔相机参数（米制刚体归一化 `w2c`）+ SMPL→SMPL-X 序列驱动准备（`src/step0_*`, `src/step1_*`, `src/liverefiner/prepare_dynamic_clip.py`）。
2. **Stage-1 遮挡感知多人 4DGS 重建与四模态光栅化**：
   - 首帧 `I0` 逐人可见性掩码（`SAM2 ∩ SMPL-X Z-buffer`）→ LHM++ 单图逐人 3DGS 重建（`src/liverefiner/run_dynamic_clip.py`）；
   - 第 0 帧相对 LBS 驱动 + Open3D/gsplat 统一光栅化，针对 **同视角（Cam A, 81f）**、**评测跨视角（Cam B, 81f）** 与 **自由环绕视角（Cam C Orbit, 48f/81f）** 同步输出：`coarse_rgb`、`fg_mask (alpha)`、`instance_id`、`depth`、`normal`（`src/liverefiner/render_dynamic_conditions.py`, `src/liverefiner/render_orbit_conditions.py`）。
3. **Stage-2 LiveRefiner 视频精修推理**：
   - 加载当前最新冻结权重 `outputs/liverefiner/v4_fg_roi_refiner/checkpoint_step1000.pt`（按其最新契约参数推理，并将结果映射回统一 `832×480` 全画幅以便与 GT 和各模态逐像素对齐）。
4. **标准诊断 Panel 与定量表生成**：
   - 统一调用新增的标准面板工具 `src/eval/make_diagnostic_panels.py` 与评测脚本 `src/eval/unified_eval.py`。

### 2.2 每个重跑场景的强制交付物结构
以双人紧密交互代表场景 `Harmony4D 01_hugging/001`、大幅运动场景 `08_ballroom2/007` 与三人协作场景 `EgoHumans 02_legoassemble/001` 为首批全新重跑对象，按 [AGENTS.md](../AGENTS.md) 规范独立落盘：

```text
outputs/<dataset>/<YYYYMMDDHHMMSS>-clean_rerun_<scene>/
├── config.json                  # 完整推理命令、代码路径、输入路径与权重 SHA-256
├── status.json                  # 运行状态、GPU、各子步骤耗时与显存峰值
├── metrics.json                 # 同视角 / 跨视角 / 自由视角定量指标（Coarse vs Refined）
├── metrics.md                   # 可读汇总表 + 初始/中间/结尾帧分时刻指标拆解
├── panels/
│   ├── panel_t000_init.jpg      # 【初始帧 f=000】3 行(同视角/评测视角/自由视角) × 9 列全模态图
│   ├── panel_t040_mid.jpg       # 【中间帧 f=040】3 行 × 9 列全模态图
│   └── panel_t080_end.jpg       # 【结尾帧 f=080】3 行 × 9 列全模态图
├── videos/
│   ├── trilogy_3views_sync.mp4  # 同视角 / 评测视角 / 自由视角三行同步对比视频（ffprobe 校验）
│   └── modalities_overview.mp4  # 多模态动态演化预览视频
└── logs/
    └── pipeline.log
```

### 2.3 `3×9` 诊断 Panel 逐列核查表（Stage 1 跑完后据此诊断）
每张 `panel_t{init,mid,end}.jpg` 固定包含以下 **3 行 × 9 列**：
- **3 行**：`Row 1: Same-View (Cam A)` | `Row 2: Eval Cross-View (Cam B)` | `Row 3: Free-View (Cam C)`
- **9 列**：
  1. `Input I0`（参考首帧及目标相机夹角标注）
  2. `Coarse RGB`（4DGS 粗渲染图）
  3. `FG Mask`（前景不透明度二值/灰度图）
  4. `Instance Map`（逐人固定色板可视化，背景置黑）
  5. `Depth`（米制前景深度伪彩图，标注近/远米数范围）
  6. `Normal`（相机系/世界系表面法线 RGB 图）
  7. `Refined RGB`（LiveRefiner 精修输出图）
  8. `GT RGB`（Row 1–2 为真实图像；Row 3 自由视角标注 `Free-View (No GT)`）
  9. `Error / Diff`（Row 1–2 为 $|I_{\text{refined}} - I_{\text{GT}}|$ 误差热力图并叠印当前帧 FG-PSNR；Row 3 为 $|I_{\text{refined}} - I_{\text{coarse}}|$ 精修残差图）

---

## 3. 论文主表与消融表框架（全 2026 顶会对比版，空表待填）

所有单元格保留 `—`（LaTeX 用 `\emptycell`），待实测完成后由 `metrics.json` 自动回填。

### Table 1: Quantitative Comparison with 2026 State-of-the-Art Methods (Harmony4D & EgoHumans, 81 Frames)

| Method | Venue | Paradigm | Same-View FG-PSNR↑ | FG-SSIM↑ | FG-LPIPS↓ | DINO-I↑ | $E_{\text{warp}}$↓ | Cross-View FG-PSNR↑ | FG-SSIM↑ | FG-LPIPS↓ | DINO-I↑ | CLIP-I↑ | Orbit DINO-I↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LHM++ (Naive) | 2026 | 3DGS Avatar | — | — | — | — | — | — | — | — | — | — | — |
| FastAvatar *(or DiGS-Avatar)* | ICLR'26 *(ECCV'26)* | 3DGS Avatar | — | — | — | — | — | — | — | — | — | — | — |
| **CrowdGaussian (+ rel-LBS)** | **CVPR'26** | **Crowd 3DGS** | — | — | — | — | — | — | — | — | — | — | — |
| **GSFixer** | **ICML'26** | **3DGS+VideoDiff** | — | — | — | — | — | — | — | — | — | — | — |
| **DanceTogether** | **ICLR'26** | **Multi-Human Video** | — | — | — | — | — | — | — | — | — | — | — |
| **MultiAnimate** | **CVPR'26** | **Multi-Human DiT** | — | — | — | — | — | — | — | — | — | — | — |
| LiveCrowd-Coarse | Ours-S1 | 4DGS Scaffold | — | — | — | — | — | — | — | — | — | — | — |
| **LiveCrowd (Ours)** | **Ours** | **4DGS+CrowdDiT** | — | — | — | — | — | — | — | — | — | — | — |

### Table 2: Paradigm & Module Ablation Study

| Variant | Same FG-PSNR↑ | Same FG-LPIPS↓ | Cross FG-PSNR↑ | Cross FG-LPIPS↓ | Cross DINO-I↑ | $E_{\text{warp}}$↓ |
|---|---:|---:|---:|---:|---:|---:|
| Stage-1 Coarse 4DGS Scaffold | — | — | — | — | — | — |
| + Static 2D Back-Distillation (CrowdGaussian-style) | — | — | — | — | — | — |
| + Per-Frame 2D Refiner (w/o Temporal Attention) | — | — | — | — | — | — |
| LiveRefiner w/o `instance_id` Conditioning | — | — | — | — | — | — |
| LiveRefiner w/o Reference $I_0$ Guidance | — | — | — | — | — | — |
| LiveRefiner w/o Internal Dynamic Crowd-ROI | — | — | — | — | — | — |
| *[Stage 3 Targeted Upgrade Ablation — 待 Stage 1 诊断后确定]* | — | — | — | — | — | — |
| **LiveCrowd (Full)** | — | — | — | — | — | — |

---

## 4. 分阶段执行手册（Stage 0 → Stage 5）

### Stage 0：构建极简公共评测包与标准 `3×9` Panel / 评测工具（预计 0.5 天）
- 整理 6 个零泄漏测试场景的标准输入包（`ref_camA_f0.png`, `smplx_seq.npz`, `cameras.json`, `gt/`, `eval_masks/`）。
- 编写通用全模态三时刻面板生成器 `src/eval/make_diagnostic_panels.py`（严格输出 `init / mid / end` 三个 `3×9` Panel）与统一全画幅评测器 `src/eval/unified_eval.py`。
- **落盘**：`outputs/multi_dataset/<YYYYMMDDHHMMSS>-public_benchmark_v1/`

### Stage 1：最新 Pipeline 代码端到端全新重跑与一手问题诊断（预计 0.5–1 天）
- 在代表性测试场景（`01_hugging/001`, `08_ballroom2/007`, `02_legoassemble/001`，通过后再推满 6 场景）上用当前最新代码完整重跑 Stage-1 4DGS + 四模态渲染 + Stage-2 LiveRefiner 推理。
- 逐场景生成 `panel_t000_init.jpg`、`panel_t040_mid.jpg`、`panel_t080_end.jpg`、同步对比视频与定量指标。
- **落盘**：
  - `outputs/harmony4d/<YYYYMMDDHHMMSS>-clean_rerun_01_hugging_001/`
  - `outputs/harmony4d/<YYYYMMDDHHMMSS>-clean_rerun_08_ballroom2_007/`
  - `outputs/egohumans/<YYYYMMDDHHMMSS>-clean_rerun_02_legoassemble_001/`
- **人工会诊节点（必停确认）**：将三时刻 `3×9` 诊断图与指标呈交给你一起审片，明确列出当前最新代码暴露的真实问题清单与优先级，确认后再进入 Stage 3 方法改进。

### Stage 2：2026 顶会对比方法复现与统一评测（预计 3–4 天，可与 Stage 3 并行）
- **Stage 2A**：闭环核验本地 `/mnt/d/yunfei/dygsa/DCR/crowdgaussian` 复现（`TORCHDYNAMO_DISABLE=1` LORM + THuman2.1 10k 步可训练 UNet SCL CrowdRefiner + DBSCAN 反蒸馏 + 统一 `rel-LBS` 驱动），落盘 `outputs/multi_dataset/<YYYYMMDDHHMMSS>-baseline_crowdgaussian_cvpr26/`。
- **Stage 2B**：部署并跑通其余 2026 顶会对比方法：`LHM++ (2026)`、`FastAvatar (ICLR'26)`（或 `DiGS-Avatar, ECCV'26`）、`GSFixer (ICML'26)`、`DanceTogether (ICLR'26)`、`MultiAnimate (CVPR'26)`，统一经 `unified_eval.py` 算分并同样产出初/中/末对比 Panel。

### Stage 3：基于 Stage 1 实测诊断的靶向方法迭代（经你确认方案后执行）
- 针对 Stage 1 三时刻 `3×9` Panel 实际暴露的短板（无论在几何边界、跨视角纹理传递、色度一致性还是初→中→末帧时序演变），制定最小且高收益的改进实验并在全 6 场景验证超越全部 2026 基线。

### Stage 4：系统消融、360° 自由视角与 Text-to-4D 零重训扩展展示（预计 1–2 天）
- 完成 Table 2 全部消融变体与单卡推理效率统计。
- **Text-Driven 4D Crowd 应用展示**：复用本地预训练 `MDM` / `InterGen` 将自然语言指令编译为多人 SMPL-X 动作序列，接入 LiveCrowd 推理管线生成同视角 + 360° 环绕视频（落盘 `outputs/multi_dataset/<YYYYMMDDHHMMSS>-app_text2crowd_demo/`，用于论文扩展应用章节与 Teaser）。

### Stage 5：`paper_out/` 2027 顶会 LaTeX 论文撰写
- 在 `paper_out/` 下建立标准 LaTeX 工程，所有图表与数字严格溯源至 `outputs/` 实测产物，完成全文撰写与编译核验。
