# 02 · 极简公共评测契约、标准诊断 Panel 与 2026 顶会对比矩阵

面向 **2027 年投稿**，本文件做两件核心升级：
1. 建立所有方法零门槛共用的**极简全画幅公共评测协议**与强制 **初/中/末三时刻 `3×9` 全模态诊断 Panel 规范**；
2. 将主表外部对比方法**全面升级为 2026 顶会方法**（ICLR 2026 / CVPR 2026 / ICML 2026 / ECCV 2026），替换掉过旧的 2025 基线。

---

## 1. 极简公共评测契约与标准诊断 Panel

### 1.1 最小公共测试输入（全方法完全一致）
每个留出测试场景统一打包为只读标准目录，彻底剥离任何特定方法的定制预处理：

```text
benchmark_clip/
├── ref_camA_f0.png          # 推理唯一允许读取的视觉输入：Cam A 首帧去畸变针孔图
├── smplx_seq.npz            # N 人 × T 帧（T=81）SMPL-X 参数与米制世界系顶点
├── cameras.json             # Cam A（同视角）、Cam B/C/D（跨视角）及 48f 360° 自由环绕相机参数
├── gt/                      # 【仅限算分与生成对比图，推理脚本禁止读取】
│   └── cam{A,B,C,D}/00000..00080.png
└── eval_masks/              # 【仅限最终算分，由 GT 一次性提取并冻结】
    └── cam{A,B,C,D}/00000..00080.png
```

- **统一输出画幅**：所有方法内部不论是否使用聚类、逐人裁剪或灰底 ROI，最终必须输出标准 **`832×480` 全画幅视频序列**，交由单一脚本 `src/eval/unified_eval.py` 在同一套 `eval_masks/` 下算分。

### 1.2 标准全模态诊断 Panel 规范（已写入 `AGENTS.md` §1.4 永久执行）
每个场景运行完后，必须在实验目录 `panels/` 下按 **初始帧（`init`, $f=0$）、中间帧（`mid`, $f=40$）、结尾帧（`end`, $f=80$；自由视角对应其首/中/末帧）** 分别输出 3 张大图：
- `panels/panel_t000_init.jpg`
- `panels/panel_t040_mid.jpg`
- `panels/panel_t080_end.jpg`

每张 Panel 固定采用 **3 行（三类视角） × 9 列（全模态与误差对照）** 网格：

| 行 \ 列 | Col 1 | Col 2 | Col 3 | Col 4 | Col 5 | Col 6 | Col 7 | Col 8 | Col 9 |
|---|---|---|---|---|---|---|---|---|---|
| **Row 1: 同视角 (`Same-View`, Cam A)** | `Input I0` | `Coarse RGB` | `FG Mask` | `Instance Map` | `Depth` | `Normal` | `Refined RGB` | `GT RGB` | `Error \|Pred-GT\|` |
| **Row 2: 评测视角 (`Eval Cross-View`, Cam B)** | `Input I0` *(标夹角)* | `Coarse RGB` | `FG Mask` | `Instance Map` | `Depth` | `Normal` | `Refined RGB` | `GT RGB` | `Error \|Pred-GT\|` |
| **Row 3: 自由视角 (`Free-View`, Cam C)** | `Input I0` *(标环绕角)* | `Coarse RGB` | `FG Mask` | `Instance Map` | `Depth` | `Normal` | `Refined RGB` | `No GT` | `Diff \|Refined-Coarse\|` |

> **设计作用**：一张图即可同时核查几何对齐（Depth/Normal vs GT）、遮挡归属（FG Mask / Instance Map 是否漏人或串号）、粗渲染质量（Coarse RGB）、扩散精修增益或副作用（Refined RGB 与 Diff 图），并在初/中/末三帧直接暴露长序列随时间的任何漂移或退化。

---

## 2. 零泄漏测试集清单（Harmony4D + EgoHumans）

全部来自 `AGENTS.md` §2.2 永久隔离序列（与已有训练缓存交集为 **0**）：

| 数据集 | 场景路径 | 人数 | 核心运动与遮挡特征 | 评测视角 |
|---|---|---:|---|---|
| **Harmony4D** | `train/01_hugging/001_hugging` | 2 | 近身拥抱、重度互遮挡、一人背对参考相机 | Cam A + 跨视角 Cam B/C/D + 48f Free Orbit |
| **Harmony4D** | `test/01_hugging/002_hugging` | 2 | 不同主体与服饰的紧密拥抱泛化 | Cam A + 跨视角 Cam B/C/D + 48f Free Orbit |
| **Harmony4D** | `test/08_ballroom2/007_ballroom2` | 2 | 双人高速旋转社交舞、宽松衣摆动态与频繁遮挡交换 | Cam A + 跨视角 Cam B/C/D + 48f Free Orbit |
| **Harmony4D** | `test/06_sword3/001_sword3` | 2 | 大跨步挥剑交互、剧烈肢体形变与运动幅度 | Cam A + 跨视角 Cam B/C/D + 48f Free Orbit |
| **EgoHumans** | `02_legoassemble/001_legoassemble` | 3 | 三人围坐/站立近距协作、下蹲姿态与桌面交互 | Cam A + 跨视角 Cam B/C/D + 48f Free Orbit |
| **EgoHumans** | `01_tagging/001_tagging` *(若本地缺标注则替补 `08_ballroom2/008_ballroom2`)* | 3–4 | 多人大范围追逐跑动、显著近远尺度变化 | Cam A + 跨视角 Cam B/C/D + 48f Free Orbit |

---

## 3. 面向 2027 投稿的对比方法矩阵（全 2026 顶会阵容）

已按要求剔除偏旧的 2025 单人/多人基线（如 IDOL CVPR'25、Multi-HumanVid ICCV'25），全面升级为 **2026 顶会开源方法**，覆盖全部四大相关技术维度：

| 类别 | 方法名称 | 发表会议 / 年份 | 开源仓库 / 本地状态 | 在统一基准上的公平适配方式 | 核心对比目的 |
|---|---|---|---|---|---|
| **I. 单图前馈可动画 3DGS（2026 SOTA）** | **LHM++ (Naive Multi-Person)** | **2026** (`aigc3d/LHM-plusplus`, 2026.03 开源) | **本地已有** (`/mnt/d/yunfei/dygsa/LHM-plusplus`) | 逐人裁切 `I0` → LHM++ 前馈重建 → 相对 LBS + 统一光栅化 | 最强前馈大模型的朴素多人基线（暴露遮挡串色与单图模糊） |
| | **FastAvatar** *(备选：**DiGS-Avatar**, ECCV'26)* | **ICLR 2026** (`TyrionWuYue/FastAvatar`) / **ECCV 2026** (`KLMAV-CUC/DiGS-Avatar`) | GitHub 已开源 | 逐人裁切 `I0` → 单图前馈 3DGS Avatar → 相对 LBS + 统一光栅化 | 替代 2025 IDOL：代表 2026 最新单图 Gaussian Avatar 路线 |
| **II. 单图静态人群 3DGS（头号 3D 对手）** | **CrowdGaussian (+ rel-LBS)** | **CVPR 2026** (Song et al.) | **本地已有复现** (`/mnt/d/yunfei/dygsa/DCR/crowdgaussian`) | `I0` 经 LORM + DBSCAN 聚类 2D CrowdRefiner (SCL) + 式(6) 反蒸馏得到精修静态人群 $G_0^*$，再用**完全一致的相对 LBS** 驱动 81 帧 | 最直接的 3D 人群对手：验证静态人群反蒸馏在 4D 运动下的真实表现 |
| **III. 参考引导 3DGS 视频扩散修复** | **GSFixer** | **ICML 2026** (`GSFixer`) | GitHub 已开源 | 将本文 Stage-1 4DGS 粗渲染视频 + 参考图 `I0` 送入 GSFixer 做参考引导视频扩散修复 | **新增 2026 关键对手**：证明通用静态 3DGS 视频修复器因缺乏人体法线/逐人实例解耦而在交互人群上失效 |
| **IV. 2D 多人姿态/交互视频生成（2026 SOTA）** | **DanceTogether** | **ICLR 2026** (`yisuanwang/DanceTog`) | GitHub 已开源 | 输入 `I0` + 独立多人姿态/掩码流生成多人交互视频（测同视角 + 跨视角投影姿态） | 替代 2025 Multi-HumanVid：ICLR'26 多人防串色交互视频生成代表 |
| | **MultiAnimate** *(备选：`UniAnimate-DiT` / `Wan2.2-Control`)* | **CVPR 2026** (`hyc001/MultiAnimate`) | GitHub 已发布（基于 Wan-DiT） | 输入 `I0` + 多角色姿态引导生成视频（测同视角 + 跨视角投影姿态） | CVPR'26 最新 DiT 多角色动画代表：同视角强对手，并验证纯 2D 范式无法跨 90°/360° 视角 |
| **V. 本文阶段下界** | **LiveCrowd-Coarse** | 本文 Stage-1 几何骨架 | 本地已有 | 遮挡感知可见像素 LHM++ + 相对 LBS 统一光栅化 | 剥离上游 4DGS 几何骨架与下游时空视频精修各自的净收益 |

### 本地 CrowdGaussian (CVPR'26) 复现核验要点（Stage 2A）
针对 `/mnt/d/yunfei/dygsa/DCR/crowdgaussian`，在正式上表前完成 4 项标准化收口：
1. 固定 `TORCHDYNAMO_DISABLE=1` 与绝对路径核验 Stage-1 LORM 抗遮挡增益；
2. 核验严格对齐论文 THuman2.1 多人合成设定的 10,000 步 `train_unet=True + SCL (ρ=0.2) + subdiv=2 稠密法线` CrowdRefiner 权重；
3. 跑通首帧 `LORM → DBSCAN → CrowdRefiner → 式(6) 可微反蒸馏` 得到 $G_0^*$；
4. 接入与本文完全相同的公共 SMPL-X 序列与相对 LBS 驱动 81 帧，同时按 §1.2 输出相同的 `3×9` 初/中/末诊断 Panel。

---

## 4. 统一评价指标体系

全部在 `832×480` 全画幅与冻结 `eval_masks/` 口径下统一统计：
- **像素与结构保真**：`FG-PSNR ↑`、`FG-SSIM ↑`（Cam A 另附全图 PSNR/SSIM）
- **局部细节与感知锐度**：`FG-LPIPS ↓`
- **跨视角身份与服饰一致性**：`DINO-I ↑`、`CLIP-I ↑`
- **时序平滑与运动连贯性**：`E_warp (tOF) ↓`、`FVD ↓`（及长序列窗口交界跳变监控）
- **自由环绕与推理效率**：`Orbit DINO-I / CLIP-I ↑`、单卡 `Time (s/81f) ↓`、`Peak VRAM (GB) ↓`
