# LiveCrowd · 单图可动画 4D 人群 Demo — 进度与实验台账

> 本文件是**唯一进度真相源**。每轮讨论/每个实验完成后更新，不另开新文档。
> 协作与存储规范：`AGENTS.md`（新实验统一按 `outputs/<dataset>/<YYYYMMDDHHMMSS>-<exp_name>/` 落盘）。
> 规范来源：`F:\Deepseek-Harness\LiveCrowd\harmony4d_01_hugging_4d_crowd_demo_pipeline_guide.md`（下称「手册」）。
> 最后更新：2026-12-05（Stage 0 完成：6 场景零泄漏公共评测基准 `public_benchmark_v1`、`3×9` 初/中/末全模态诊断 Panel 生成器与 `unified_eval.py` 全部验收通过）

---

## 0. 维护规则与红线

- 每次阶段推进：更新对应小节、第 8 节看板与第 10 节变更日志；不另开文档。
- 每个 Gate 只写事实（数值 / 产物路径 / 过没过），不写「看起来不错」。
- 每个阶段至少产出一张 panel；每个实验步骤在 `outputs/.../runs/run_*` 保存 status.json、指标 JSON、panel 与 MP4；失败步骤也留痕，未产出可视化不得标记完成。
- 新增/复用权重先登记 §4，脚本只引用不硬编码；与手册冲突写 §5.3 并给处理决定。

**长期红线（必须继续遵守）**

- 严禁覆盖冻结资产：`outputs/liverefiner/v4_fg_roi_refiner/checkpoint_step1000.pt`（含 `freeze_manifest.json`）、`outputs/liverefiner/v2_coarse_anchored/checkpoint_step1000.pt`、`phase2/checkpoint_step1000.pt`、`phase3/gate/`、`gate_v2/`、`gate_v2_1/`、`gate_v2_2/`、`gate_v3/`、`outputs/thuman21_refiner/checkpoints_v2/best.pt`、LORM step0128、`src/baseline/`。（原 `v3_lowpass_balanced/` 及 `v2_coarse_anchored/` 非 step1000 文件已于 2026-12-04 经人工确认清理）
- 永久隔离：Harmony4D `01_hugging`（train+test）、`08_ballroom2`（train+test）、`06_sword3`（test）、EgoHumans `01_tagging`、`02_legoassemble`；THuman2.1 的 10 个 Refiner v2 val 主体（含 `0000`）。隔离集只用于评测。
- 跨视角推理严禁读取 Cam B/C/D 的任何 GT 帧；GT 只用于解码后的指标与 review panel。
- 磁盘可用 < 150 GB 时暂停并报告（当前 `/mnt/d` 约 1.6 TiB 可用，93% 已用）。
- 全程使用本地已有数据；唯一例外是已授权的 EgoHumans `04_basketball`、`05_volleyball` 增量下载（2026-12-02 批准，8 序列 21.4 GiB 已完成）。
- V4 训练或合并 EgoHumans 增量包前须人工确认（已获批并执行）；冻结新的 V4 推理契约仍需确认。

---

## 1. 任务目标（MVP）

不采新数据、不训大模型，仅用 **Harmony4D `01_hugging/001_hugging`** + **LHM++** + **Wan 2.2**，打通：

```
单帧 I0 + 双人 SMPL-X 81 帧 → 逐人掩码 → LHM++ 逐人 3DGS + 静态背景
  → LBS 驱动 + 统一光栅化（Cam A / Cam B）→ coarse_rgb / normal / depth / instance_mask
  → Wan 2.2 低噪段精修 → 对 GT 做同视角 + 跨视角定量评测
```

**DoD**：手册 4.1 五条（Gate 0–4 全过、SMPL→SMPL-X < 1.5 cm、单帧初始化双人可驱动 3DGS+背景、两视角 81 帧四模态齐全、双视角定量表）。

---

## 2. 输入 / 输出契约

### 2.1 输入（只读）

| 项 | 路径 | 状态 |
|---|---|---|
| Harmony4D 场景 | `/mnt/d/Datasets/Harmony4D/train/01_hugging/001_hugging` | ✅ |
| SMPL / SMPL-X 中性模型 | `…/human_model_files/{smpl/SMPL_NEUTRAL.pkl, smplx/SMPLX_NEUTRAL.npz}` | ✅ |
| 相机参数 | `…/001_hugging/colmap/workplace/{cameras.txt, images.txt, *_transforms.pkl}` | ✅ |
| Wan2.2-Fun-5B-Control | `/mnt/d/yunfei/models/Wan2.2-Fun-5B-Control` | ✅ |

### 2.2 输出（`/mnt/d/yunfei/LiveCrowd/outputs/`）

- `01_hugging_clip0/`：`gt/cam{A,B}`（各 81 帧）、`smplx/`、`masks/`、`assets_3dgs/`、`occlusion_ab/final*`、`coarse_renders*`、`visualization/final*`、`eval/`、`runs/`。
- `thuman21_refiner/`：`checkpoints_v2/best.pt`（冻结）、`split_manifest.json`、`freeze_manifest.json`。
- `liverefiner/`：`phase0/`、`phase2/`（step1000 冻结）、`v2_coarse_anchored/`、`v2_1_asymmetric/`、`v2_2_asym_zerocoarse/`、`v3_lowpass_balanced/`、`phase3/gate*/`、`phase3/video_*`、`v4_fg_roi_refiner/`、`v4_dataset_fg_roi/`、`v4_gate_*`、`v4_sweep_step1000/`。
- `ego_legoassemble_clip0/`、`ego_humans_*`（三人场景与 v2 写回）。

---

## 3. 环境与硬件事实

| 项 | 实测值 |
|---|---|
| 主机 | `root@172.31.233.174:12222`，工作区 `/mnt/d/yunfei/LiveCrowd` |
| **网络** | 必须走代理：`http_proxy=http://172.31.227.211:10808`；非交互 shell 不加载 `.bashrc` |
| GPU | 8 × RTX 6000 Ada 49,140 MiB；按空闲情况选卡（历史常用 0/1/2/3/6/7） |
| 磁盘 | `/mnt/d` 22 TB，约 93% 已用 |
| `lhmpp` env | py3.10 / torch 2.3.0+cu121 / gsplat 1.4.0 / pytorch3d 0.7.6 / open3d 0.19 / smplx / lpips / torchmetrics / rtree |
| `sam2` env | py3.10 / torch 2.5.1+cu124 / SAM-2（`SAM2_BUILD_CUDA=0`） |
| `depthsplat_ff` env | diffusers 0.33.1（SD-Turbo 精修器 v1/v2 训练） |
| ffmpeg | 系统版无 libx264，用 `imageio_ffmpeg` 自带二进制 |
| 光栅化 | pytorch3d 相机约定与真实 K 不符（IoU ≤ 0.40）→ 改用 open3d Embree 射线投射 |
| CUDA/nvcc | gsplat 需 CUDA 12.1/12.4 nvcc（`compute_89`）；THuman orbit 固定 `CUDA_HOME=/usr/local/cuda-12.4 TORCH_CUDA_ARCH_LIST=8.9` |
| VAE 导入 | 门禁/解码脚本必须 `PYTHONPATH=third_party/videox_fun`，先 `load_transformer_class()` 注入 stub，再 `from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8` |

---

## 4. 资产与冻结权重

### 4.1 可复用资产（禁止重复下载）

| # | 组件 | 路径 | 用途 |
|---|---|---|---|
| A1 | LHM++ 700M PixelShuffle | `…/LHMPP-700M-PixelShuffle/…/model.safetensors`（5.2 GB） | 单图 → 3DGS |
| A2 | LHM++ 代码 | `/mnt/d/yunfei/dygsa/LHM-plusplus` | 主重建 |
| A3 | LHM++ 先验包 | `…/LHM-plusplus/pretrained_models/`（~5 GB） | canonical 先验 |
| A4 | SMPL/SMPL-X/MANO/FLAME | `…/human_model_files/` | Step1/3 |
| A5 | SMPL↔SMPL-X 对应 | `smplx2smpl.pkl`（578 MB） | Step1 + 顶点距离 |
| A6 | Wan2.2-TI2V-5B | `/mnt/d/yunfei/models/Wan2.2-TI2V-5B`（23 GB） | Path 4B |
| A7 | Wan2.2 VAE | `…/Wan2.2_VAE.pth` | 编解码 |
| A8 | VGGT-1B / DA3 | HF 缓存 | 背景深度 |
| A9 | SD inpainting / SDXL / CLIP ViT-L | HF 缓存 | 背景修复 / CLIP-I |
| A10 | BiRefNet + ArcFace | LHM++ pretrained | 抠图 / 人脸 ID |
| A11 | SAM2 代码 + 4 档权重 | `third_party/sam2/` | 逐人掩码 |
| A12 | harmony4d 官方代码 | `third_party/harmony4d` | 相机/SMPL 约定 |
| A13 | HuGe100K | `/mnt/d/Datasets/HuGe100K` | LORM 训练 |
| A14 | THuman2.1 | `/mnt/d/Datasets/THuman2.1` + `THuman2.1_smplx/extract` | 精修器 / 环绕 |
| A15 | Harmony4D 全量 | `/mnt/d/Datasets/Harmony4D` | 训练/测试 |
| A16 | EgoHumans | `/mnt/d/Datasets/EgoHumans` | 多人场景 |
| A17 | 基线代码快照 | `src/baseline/`（与源文件 `cmp` 一致） | 可复现备份 |
| A18 | 数据划分 | `configs/dataset_splits.yaml` | 防泄漏登记 |

### 4.2 冻结权重与哈希

| 资产 | 位置 | 哈希 / 说明 |
|---|---|---|
| THuman 精修器 v2 | `outputs/thuman21_refiner/checkpoints_v2/best.pt`（step 3000） | SHA-256 `b0d0b50d2e730ea97b6b3f4b5b16781f0bf1b3b1b0144ab807f189943a8ce629` |
| LORM step0128 | `lorm_delivery/lorm_lora_step0128.pt` | SHA-256 `7b5c13ac65bc3a74587d22bde1575857b2d396f37f5b3a00d29501b759740db4` |
| LiveRefiner Phase 2 | `liverefiner/phase2/checkpoint_step1000.pt` | SHA-256 `8841343338314091df75f8a5c068db449e5d50eea52693566d08ce2a14eee4e7` |
| LiveRefiner v2（MD/AR 使用） | `liverefiner/v2_coarse_anchored/checkpoint_step1000.pt` | v2 契约 `y_rgb_mode=coarse_anchored`、`zero_conv_inputs=normal_inst` |
| LiveCrowd-ZS | `baselines/livecrowd_zs_01_hugging/` | 冻结 `s=0.55 / 21 帧 / stride16 / 20 steps` |
| V4 Refiner | `liverefiner/v4_fg_roi_refiner/checkpoint_step{500,1000}.pt` | `coarse_anchored` + `coarse_normal_inst`；step1000 414.6 MB |

### 4.3 缺口

G1/G2 已满足；`env_wan` 未再使用（改 LiveRefiner 直接加载 Wan2.2-Fun-5B-Control）；VideoX-Fun 与 Wan2.2-Fun-Control 已接入；LaMa 用 SD inpainting 替代；insightface 未装，仅报 CLIP-I。

---

## 5. 数据集事实

### 5.1 `01_hugging` 结构（2.4 GB / 28,912 文件）

`exo/cam01…cam22`（各 301 帧 JPEG，3840×2160）；`ego/aria01,aria02`；`colmap/workplace`（24 台 `OPENCV_FISHEYE`）；`processed_data/smpl/<t>.npy`（参数 + `vertices(6890,3)` + `joints(45,3)`）；`poses3d/poses2d/bbox`。

### 5.2 关键观测

1. 存储的 `vertices` 与 SMPL 参数逐点完全一致（mean|Δ|=0.0000），参数可直接驱动。
2. 世界系 = aria01 设备系，垂直轴 = z（脚底 z≈−1.5，头顶 z≈0.2）；`betas` 全序列恒定。
3. `body_pose` 为 69 维（SMPL 24 关节）。
4. exo 内参 `fx≈fy≈1754, cx=1920, cy=1080`，水平 FOV≈100°，22 台环绕；外参静态。
5. 动作段：t≈45–150 拥抱。

### 5.3 与手册的偏差（已处理）

| # | 实测 | 处理 |
|---|---|---|
| D0-1 | 全 `OPENCV_FISHEYE` | `initUndistortRectifyMap` 转针孔 + 裁剪 |
| D0-2 | 标定只在 COLMAP | `eff_w2c = [R\|t]_colmap @ colmap_from_aria['aria01']` |
| D0-3 | 301 帧 | `t0=25, stride=2, T=81` |
| D0-4 | poses2d/bbox 按视角分目录 | Step1/2 时对齐 |
| D0-5 | 系统 ffmpeg 无 libx264 | 用 imageio_ffmpeg |
| **D0-6** | `colmap_from_aria` 含尺度 ≈1.84 | w2c 归一化为刚体（`scale_normalized`），否则米制深度错 |
| D0-7 | 拥抱时必有一人背对相机 | 用 LHM++ 先验补全，评测如实反映 |

### 5.4 相机/世界系约定

世界系 = aria01；exo 外参 `[R|t]_colmap @ primary` 后归一化尺度；鱼眼投影 `r_d=f·θ(1+k1θ²+…+k4θ⁸)`，与官方逐行一致；22 视角重投影验证通过。

---

## 6. 实验计划（P0–P6）

| 阶段 | 状态 | 产物 / Gate |
|---|---|---|
| P0 就位 | ✅ | 代码 / 配置 / 环境 |
| P1 = Step0 | ✅ | `gt/cam{A,B}`、`cameras.json`、`qc_step0_smpl_overlay.mp4` |
| P2 = Step1 | ✅ | SMPL→SMPL-X：p0 0.92 cm / p1 0.83 cm（阈值 1.5） |
| P3 = Step2A | ✅ | 掩码覆盖率 1.000，重叠 0 px |
| P3b = Step2B（LHM++） | ✅ | 遮挡感知版 160k 高斯；Cam A/B 81 帧 PSNR 提升 |
| P3c 光栅化 | ✅ | `coarse_renders/` 双视角四模态 81 帧 |
| P4 = Step3（自由视角） | ✅ | Cam C 81 帧、48 视角 orbit、三视角视频 |
| P5 = Step4 Wan | ✅ | Path 4A 分块自回归；CamB 旧数字后判定 oracle |
| P6 = Step5 评测 | ✅ | 全图 + FG + ID + 时序指标表 |

---

## 7. 决策记录（Decision Log）

| # | 决策 | 状态 |
|---|---|---|
| D1 | Step0–3/5 统一用 `lhmpp` | 已定 |
| D2 | 先 Path 4B（TI2V-5B 纯 V2V SDEdit） | 已定 |
| D3 | 背景默认 `oracle_bg_plate`，再切 `single_image_3d` | 已定 |
| D4 | 逐人掩码用 SAM2（large） | 已定 |
| D5 | 脚本间只走磁盘（lhmpp / sam2 解耦） | 已定 |
| D6 | 跑 GPU1 / GPU6（按空闲调整） | 已定 |
| D7 | Cam A = cam18（正面）、Cam B = cam01（夹角 90.9°） | 已定 |
| D8 | 窗口 t0=25, stride=2, T=81 | 已定 |
| D9 | 鱼眼→针孔一次 `initUndistortRectifyMap` | 已定 |
| D10 | GPU 脚本显式 `CUDA_VISIBLE_DEVICES`，网络脚本显式代理 | 已定 |
| D11 | 每阶段产出 `panels/panel_step{N}.jpg` | 已定 |
| D12 | 掩码 = SAM2 ∩ 几何 owner（米制 Z-buffer） | 已定 |
| D13 | 旧 LHM++ 参考图含遮挡者像素（已弃用） | 被 D15 取代 |
| D14 | 光栅化用 open3d Embree | 已定 |
| D15 | 遮挡感知输入只保留真实可见像素，遮挡区留白 | 已定 |
| D16 | 外观适配只监督 Cam A 可见像素与 SMPL-X silhouette；Cam B 仅评测 | 已定 |
| D17 | z 轴向上，地面由 81 帧脚部包络估计并做脚底接触校正 | 已定 |
| D18 | `step3_render` 默认 `occlusion_ab/final`，旧资产可回退 | 已定 |
| D19 | 严格单图：唯一视觉输入为 Cam A I0 + 目标 SMPL-X/相机；Cam B/C GT 只用于评测 | 已审计 |
| D20 | R1/R2 序列外观适配只作诊断上界；正式主方法必须外部训练 + I0-only | 已定 |
| D21 | 每步骤在 `runs/run_*` 留痕（失败也留） | 已定 |
| D22 | `01_hugging` 永久 Held-out；测试场景不进训练池 | 已定 |
| D23 | 背景分视角：Cam A 用 I0 单图修复报全图+FG；Cam B 灰底只报 FG；Cam C 地面网格定性 | 已定 |

---

## 8. 进度看板（2026-12-03）

| 阶段 | 状态 | 关键产物 / 结论 |
|---|---|---|
| MVP P0–P6 | ✅ | 双视角 81 帧 + Cam C + 定量表；Path 4A 分块自回归跑通 |
| 遮挡感知 LHM++ | ✅ | 160k 高斯 `occlusion_ab/final*`；可见-only 输入 |
| LiveCrowd-ZS | ✅ 冻结 | MultiDiffusion `s=0.55`；Cam B 边缘干净 |
| LORM step128 | ✅ 冻结 | SHA `7b5c13ac…740db4`；无实质回归，无显著提升 |
| THuman 精修器 v1 → v2 | ✅ v2 冻结 | v2 伪真值锐度 p0 1.49× / p1 0.854×（人工豁免）；反蒸馏去噪、边缘更清晰 |
| Patched v2 4DGS | ✅ 冻结 | 衣物轮廓 + 亮度校准 + 统一 SAM2 评测；CamB 仍偏亮 |
| LiveRefiner Phase 0 | ✅ | LoRA r32 + ZeroConv；48 GB smoke 通过 |
| LiveRefiner Phase 1 | ✅ | 102 Train / 8 Val / 4 Test；114 缓存审计通过 |
| LiveRefiner Phase 2 | ✅ | 2,250 步；选定 step1000（Val same 27.04 > coarse 26.17） |
| Phase 3 v1 | ⛔ | CamA 通过；CamB 身份漂移（跨视角 mask 全 0 → 纯噪声生成） |
| Phase 3 v2 | ✅ CamB 修复 | `z_mask=1`、`y_rgb=z_coarse`；s=0.80 CamB 追平/略超 coarse；CamA 腰部肉斑残留 |
| v2.1 非对称 | ⛔ | 肉斑 → 手部幻影；CamB 保持 v2 水平 |
| v2.2 ZeroConv 恢复 | ⛔ | 幻影仍在；证明污染源是 coarse 烘焙肉斑 |
| v3 低频契约 | ⛔ 部分通过 | CamA 残影消失；CamA hugging FG 24.20 < 25.0 硬线 |
| 81 帧 MD 预览 | ✅ 待审片 | v2 step1000、s=0.80；接缝融合稳定 |
| AR-FG 预览 | ✅ 待审片 | 灰底 + 4 窗干净帧续接；FG-PSNR 低于 MD ~0.5 dB，接缝更稳 |
| V4 数据集 | ✅ | train 666 / val 7 / test 8；全量审计 pass |
| V4 训练 | ✅ step1000 | loss 0.246→0.16–0.19；same_view +6.5/+6.9 dB |
| V4 推理契约 | ✅ 冻结 12-03 | same=1.0 / cross=0.7；`coarse_normal_inst`；`freeze_manifest.json`；与 v2 同 case FG-PSNR 持平（cross −0.1 dB 内） |
| V4 留出测试评测 | ✅ 12-03 | test 8 真实留出：V4 overall FG-PSNR 16.90 > v2 16.55；LPIPS 0.1405 < 0.1433；CLIP-I 0.8348 > 0.8213；锐度比 0.514 < 0.734（v2 高锐度伴随衣裤伪影） |
| V4 ROI AR-FG 预览 | ✅ 待审片 | hugging/lego 81 帧双机位 + 48 帧环绕；6 个 MP4 + 1 张跨场景拼图；CamA FG-PSNR 18.76/17.07 |
| AR mask 审计 | ✅ 12-03 | camA/B mask ≈ GT 非灰区域外扩（零漏检），含 lego 塔/背景墙/截断人体；camC 贴合；panel 见 `mask_audit/` |
| SAM2 人体 mask v2 | ⚠️ 已被 v3 替代 | lego camA f000 右侧人物背后背景仍被外环扩张纳入；保留作对照 |
| SAM2 人体 mask v3 | ✅ 待审 12-03 | instance 几何为轮廓权威；SAM2 仅在本人 instance 内补支持；仅填 ≤256px 小洞；324 帧在 instance+3 外新增 0；camC 不变 |
| 人体语义清洗 + 物挡人 Ignore | ✅ 待审 12-03 | `clean_human_mask.py`（SegFormer-B2 逐人竖裁解析 + instance 几何权威）；lego 162 帧：语义非人体在 `filtered` 中残留 0；camA alpha 外像素 −88.3%；`M_ignore` 只含几何外冲突区，camA 6.9% / camB 13.6%；15% 门禁 8 个 21 帧窗口全部通过 |
| Stage 0 公共评测基准 v1 | ✅ 12-05 | 6 零泄漏场景 × 4 机位 × 81f (`1,944` 帧) + 48f 360° 环绕；闭式质心 SMPL→SMPL-X 全过；`make_diagnostic_panels.py` (`3×9` 初/中/末) 与 `unified_eval.py` 烟雾验收通过 |

---

## 9. 未决问题

| # | 问题 | 状态 |
|---|---|---|
| Q1 | 是否补 Wan2.2-Fun-Control 走 4A | ✅ 已定（已接入） |
| Q2 | Cam A/B | ✅ A=cam18 / B=cam01 |
| Q3 | 窗口 | ✅ t0=25, stride=2 |
| Q4 | `env_wan` diffusers 版本 | 已废弃（LiveRefiner 直接加载） |
| Q5 | 人脸 ID 指标 | 仅报 CLIP-I |
| Q6 | LHM++ SMPL-X JSON 约定 | ✅ 已验证 |
| Q7 | 拥抱帧背对相机 | 接受并说明 |
| Q8 | V4 cross_view 操作点 | ✅ 已定：0.7（12-03 冻结）；留出 test 8 上 cross FG-PSNR 14.71 > v2 14.51，契约维持 |
| Q9 | CamA coarse 腰部肉斑 | 待决策：上游清理 / 双权重 |

---

## 10. 变更日志（压缩）

| 轮次 | 日期 | 变更 |
|---|---|---|
| 1–3 | 11-25 | 建台账；P0；Gate 1（0.92/0.83 cm）；w2c 尺度 1.84 bug；open3d 光栅化；SAM2 掩码 |
| 4–7 | 11-25/26 | Step2B 双人 3DGS + LBS；Step3 四模态；Step4 Wan SDEdit 跑通（s=0.9 量纲对照）；Step5 首次定量 |
| 8–10 | 11-26 | rel-LBS 根因修复 +3 dB；背景板 +1.2 dB；强度消融；ROI-only 甜点 |
| 11–13 | 11-26 | 交付补齐与共享噪声自我更正；Path 4A 大幅超粗渲染；81 帧漂移定位；分块自回归解决；CamB 跨视角 |
| 14–16 | 11-26 | 遮挡感知 LHM++；Ground/Cam C；三视角五列；R0–R5（R2 失败 → 外部训练）；A0 CamB oracle 审计 |
| 17–19 | 11-26/27 | HuGe100K split；严格单图背景；LORM/Base 白底根因；LHMPP-700M；step128 冻结；`/runs` 6.3 GB→1.36 GiB |
| 20–30 | 11-27/29 | 主线重启；CamB 泄漏审计；ZS 冻结；Phase 1 接口审计；THuman SMPL-X 门禁（参数→网格 0.0319 mm，LHM++ IoU 0.8646） |
| 31 | 11-29/30 | THuman 精修器 v1→v2 与 `01_hugging` 反蒸馏；CamA 背景 BGR 修复 |
| 31.18–31.20 | 11-30 | EgoHumans 三人 clip；N 人泛化；Patched v2（衣物轮廓/亮度/SAM2 评测）冻结 |
| 32–33 | 11-30 | LiveRefiner Phase 0/1：契约、LoRA+ZeroConv、102/8/4 数据与审计 |
| 34–39 | 11-30 | Phase 2：mask 反转与首帧损失修复；2,250 步；选 step1000 |
| 40–42 | 11-30/12-01 | Phase 3 v1 门禁失败；SDEdit 探针；v2 coarse-anchored 修复 CamB 漂移 |
| 43–46 | 12-01 | v2.1 手部幻影；v2.2 确认 coarse 肉斑为污染源；v3 低频+均衡（CamA FG 24.20 未达 25.0） |
| 47–48 | 12-01 | v2 冻结回退：81 帧 MD + 48 帧环绕；AR-FG 灰底 + 干净帧续接 |
| 49 | 12-02 | V4 分辨率/ROI 探针；灰底 + 紧裁管线；2 新序列 smoke；THuman 几何修正 |
| 50.1–50.9 | 12-02/03 | V4 数据扩量：554→666 train、val 7、test 8；全量审计 pass；EgoHumans 04/05 增量 112 对 |
| 50.10–50.12 | 12-03 | V4 训练 1,000 步；step500/1000 门禁；strength sweep，cross 取 0.7 |
| 50.13 | 12-03 | V4 推理契约冻结（`freeze_manifest.json`）；修 v4_val_gate strength 记录 bug；与 v2 step1000 同 case 对照（PSNR 持平） |
| 51 | 12-03 | V4 真实留出 test 8 五指标评测（PSNR/SSIM/LPIPS/CLIP-I/锐度）；81 帧 ROI AR-FG 双机位 + 48 帧环绕预览；未动冻结资产 |
| 52 | 12-03 | AR mask 审计与修复：确认「SAM2 ∩ 现有非灰 mask ∩ instance+12」；camA/B 81 帧重做，剔除道具/背景；待审后重跑 AR |
| 53 | 12-03 | 按审片反馈重做 SAM2 mask v2：逐人外轮廓 + instance 几何补全、个人内部填洞、边界平滑；最终约束非灰前景 ∩ instance+20，324 帧背景残留 0；待审后写回并重跑 AR |
| 54–57 | 12-03/04 | SAM2 mask v3；SegFormer-B2 语义清洗 + 物挡人 Ignore；542 对重训 Clean V4 与四方同口径评测（与 Frozen V4 实质持平；15% 门禁 91% 误杀 4DGS 胖边） |
| 58 | 12-04 | 经确认执行 `outputs/` A+B+C 清理：79.2 GB → 12 GB（释放 ~67.5 GB）；保留 5 个核心冻结权重、V4 `cache_{train,val,test}`、两大留出测试场景及各阶段代表性 panel/MP4 |
| 59 | 12-05 | 完成 `guidance/`（面向 2027 投稿、对标 CrowdGaussian CVPR'26 及全 2026 顶会对比矩阵）与 **Stage 0**：落盘 `outputs/multi_dataset/20261205082027-public_benchmark_v1/`（6 场景零泄漏审计 PASS、闭式质心 SMPL→SMPL-X Gate1 全 PASS、四周零框防溢出 SAM2 `eval_masks`、`make_diagnostic_panels.py` 三时刻 `3×9` 面板与 `unified_eval.py` 验证通过） |

---

## 11. 历史轮次（压缩）

### 11.1 基础管线（原 §11–§17，第 4–10 轮）

- **Step2B**：LHM++ 单图 → 双人 canonical 3DGS；LBS 驱动与合并光栅化打通。
- **Step3**：四模态（RGB/depth/normal/instance）渲染打通，但粗渲染几何偏差明显；修正两个会静默毁结果的坑（浮点未乘 255、深度/法线通道）。
- **Step4**：Wan2.2 TI2V-5B SDEdit 端到端；s=0.9 对照证明管线量纲正确，强度仍需扫描。
- **Step5**：首次定量评测（832×480），数字偏低，瓶颈锁定在粗渲染。
- **rel-LBS**：根因是规范空间姿态歧义；改为从第 0 帧出发的相对 LBS，前景 **+3 dB**。
- **背景板**：修复后全图 **+1.2 dB**；Wan 强度消融结论明确。
- **ROI-only + 共享噪声**：找到 Path 4B 可用甜点；第 11 轮自我更正了「共享噪声」的功劳归属。

### 11.2 Path 4A 与 MVP 收尾（原 §18–§22，第 11–14 轮）

- 交付物补齐；Path 4A（VideoX-Fun Wan2.2-Fun-Control，control=depth、start=GT f0）指标大幅超过粗渲染。
- 81 帧出现漂移；改 21/20 分块自回归后解决。
- CamB 跨视角 + 块长消融完成 MVP 对照；旧 CamB Path4A 数字后被判定包含 GT 首帧，属 Oracle upper bound（D19/A0 审计）。

### 11.3 遮挡感知重建、外观诊断与严格单图（原 §23–§26，第 14–17 轮）

- 遮挡感知 LHM++（visible-only + 10% margin）验证通过；ground 平面与 Cam C 自由视角接入；Cam A/B PSNR 均提升。
- R0–R5 外观诊断：R1 同帧 pilot **+1.425 dB**；R2 时间留出仅 **+0.041 dB**（CamB −0.008），Gate 失败 → 正式主方法改为外部训练 + I0-only。
- 严格单图背景：CamA I0-only SD、CamB 中性灰底；建立 HuGe100K 训练与 2,000 遮挡样本。

### 11.4 LORM / 700M 与 step128 冻结（原 §27–§28、§23.7–§23.16）

- Base 衣物纹理丢失根因是白底遮挡涂白；改为 DCR 同款逐连通域随机颜色遮挡。
- 切换到 LHMPP-700M-PixelShuffle；step128 轻量权重完成诊断：
  - Teacher 伪真值本身偏软（clean source FG-PSNR 约 11.45 dB），提升分辨率主要改善 LPIPS 而非 PSNR。
  - 官方推理不合成 Alpha 白底；修复后 Teacher **+1.5333 dB / −0.02538 LPIPS**。
  - Student 相对 Base 遮挡恢复增益成立（severe20 +1.35 dB），但受 Teacher 上限约束。
- step128 冻结交付（SHA `7b5c13ac…740db4`）；`/runs` 6.3 GB→1.36 GiB。

### 11.5 主线重启、ZS 冻结与 THuman 门禁（原 §26–§30 第二次编号）

- 审计确认旧 CamB Path4A 24.35 dB 使用 CamB GT 首帧，仅作 Oracle；显式 `bg_mode` 收口。
- LiveCrowd-ZS 冻结为 `s=0.55` MultiDiffusion 对照基线；EgoHumans 全场景盘点，锁定多人候选。
- Wan2.2-Fun-5B-Control 条件契约审计：`ref=I0`、`start` 仅同视角、跨视角零 GT 可泄漏。
- THuman2.1 官方 SMPL-X：参数→网格 mean 0.0319 mm / max 0.8514 mm；Scan↔SMPL-X IoU 0.7997（裸网格 vs 带衣扫描），LHM++ 0.8646；批准为身体先验与精修器数据源。

### 11.6 THuman 精修器 v1/v2 与反向蒸馏（原 §31.1–§31.17）

- 数据：150 train + 10 val 主体，16 视角 512×512 灰底；2,400/160 对；train 遮挡 30%。
- v1（SD-Turbo + LoRA + ZeroConv 注入 normal）：step3000 best；反蒸馏写回有效（边缘更清晰、无绿斑），但伪真值过平滑是核心瓶颈。
- v2：高频损失 + PatchGAN 防模糊；step3000 为 `best.pt`；p0 锐度比 1.492×、p1 0.854×，人工豁免 p1 自动门禁后冻结（§31.14）。
- 写回 A/B：Variant B（scale 限幅解冻 `exp(±0.1)` + 薄片正则）胜出；81 帧 v2 LPIPS/FG-LPIPS/CLIP-I 最佳。
- CamA 全图 PSNR 3.83 dB 差距是 **BGR 背景通道错误**造成的口径假象；修复后 v2 22.408 vs ZS 22.436（差 0.028 dB），LPIPS/CLIP-I 仍优。

### 11.7 EgoHumans 三人 clip 与 Patched v2（原 §31.18–§31.20）

- `02_legoassemble` 三人、Cam A/B；管线泛化为动态 N 人；SMPL-X silhouette mean IoU 0.8781。
- v2 三人验收：感知指标改善（LPIPS/FG-LPIPS/CLIP-I macro 上升），像素指标混合；CamB 亮度偏差大。
- mask 口径：面板 GT mask 是 SMPL-X 投影，不保证与衣物轮廓重合；改用 SAM2 统一评测。
- p1 体型缩小根因：alpha 监督用 SMPL-X silhouette 而非 SAM2 衣物轮廓 → 改为 SAM2 occlusion-safe 监督 + 限幅全局衣物 scale（+0.312）+ 2.5 cm 平滑径向位移；面积残差由约 −25% 收窄到 −11.0/−7.4/−14.1%（f000/040/080）。
- 伪真值亮度零训练校准；Patched v2 冻结。

### 11.8 LiveRefiner Phase 0–2（原 §32–§39）

- Phase 0：`Wan2.2-Fun-5B-Control` 独立包；LoRA r32/α32 + 零初始化 3D `Conv3d(144→48)`；`y=48+4+48=100`；48 GB smoke 通过（ZeroConv 初始 0，LoRA 240 张量有梯度，峰值 11.16/11.84 GiB）。
- Phase 1：30 THuman orbit + 72 动态 = **102 对**；Pilot Val 8、隔离 Test 4；114 缓存审计通过。修复逐帧 mask 静态化与 degenerate bbox。
- Phase 2：修复同视角 `z_mask` 反转与首帧损失污染后重训 2,250 步；每 500 步 CFG=6 评测。
  - step1000 选定：Val same 27.04（coarse 26.17）、Test same 22.77（coarse 22.36）；Test same FG 22.27 > coarse 21.64；cross 仍低于 coarse。
  - 记录：FG-PSNR 随步数下降，全图收益主要来自背景/亮度；锐度在 1500 后过锐。

### 11.9 Phase 3 v1 / v2（原 §40–§42）

- **v1（step1000，s=1.0）21 帧四列门禁**（full/FG PSNR）：

| 用例 | coarse | ZS | v1 |
|---|---|---|---|
| hugging CamA | 23.70/24.06 | 23.73/25.09 | 23.82/25.05 |
| lego CamA | 21.02/19.21 | 21.03/19.22 | 21.71/19.49 |
| hugging CamB | 22.66/18.47 | 22.43/19.04 | 19.94/13.34 |
| lego CamB | 20.54/15.41 | 20.67/15.38 | 18.23/11.48 |

- CamA 通过；CamB 系统性身份/服饰替换。根因：跨视角缓存 `z_mask≡0`、masked video≡0，模型从纯噪声生成。
- SDEdit 探针（s=0.65/0.75/0.85）保住 coarse 身份但前景不升。
- **v2 契约**：跨视角 `z_mask≡1`、`y_rgb=z_coarse`；CamA f0=I0、f1..=z_coarse；ZeroConv 96→48。1,500 步，step1000 最佳。
- v2 s=0.80：hugging CamB **23.54/18.69**（coarse 22.66/18.47）、lego CamB 20.30/14.79（coarse 20.54/15.41）；CamA 24.34/24.30、22.17/20.31。CamB 身份漂移消失；CamA 腰部肉斑残留。

### 11.10 v2.1 / v2.2 / v3（原 §43–§46）

- v2.1（CamA `y_rgb[1:]=0`）：肉斑消失但生成**重复手部幻影**；CamB 保持 v2 水平（step500 23.32/18.47、20.32/14.95）。
- v2.2（ZeroConv 恢复 144→48）：step500 s=1.0 灰化（step1000 自愈）；手部幻影仍在，位置贴合 coarse 肉斑而非 GT → 污染源是 patched 4DGS 烘焙。
- v3（cross `y_rgb=lowpass²(z_coarse)` + 50/50 采样 + 全 s=1.0）：CamA 残影彻底消失、动作贴近 GT；CamB 身份/裤色锁定（色偏 8.2/31.7 vs v1 26.7/47.7），锐度 2–3× coarse。
  - 未过：CamA hugging FG 24.20 < 25.0（低于 v1 0.85 dB）；CamB lego 色偏仍高于 coarse。
  - 人工中止 v3 与单场景补丁。

### 11.11 81 帧 MD 与 AR-FG（原 §47–§48）

- **MD（v2 step1000，s=0.80，21 帧窗潜空间 MultiDiffusion）**：hugging CamA 22.42/19.61（coarse 22.41/19.31）、CamB FG 17.39（17.52）；lego CamA 20.81/17.79（20.75/17.88）、CamB FG 13.76（13.87）。81 帧段 122–126 s，环绕 65 s；交付 12 个 MP4（ffprobe 核验）。
- **AR-FG**：纯 128 灰底 + 4 窗口干净帧自回归（CamA W0 锚 I0_fg，W1+ 硬锚上一窗边界帧；跨视角无锚）。
  - FG-PSNR（81 帧，coarse/MD/AR）：hugging camA 18.938/19.527/18.946；lego camA 17.406/17.577/17.112；FG-LPIPS 分别为 0.147/0.126/0.133、0.151/0.133/0.145。
  - AR 比 MD 低约 0.5 dB，但接缝更稳：lego camA MD 相邻差比最高 **1.55**（过冲），AR ≤**1.22**；CamB review 与 coarse 持平。
  - 交付 6 个对比 MP4 + panel；81 帧段 128–137 s。

### 11.12 V4 数据域与扩量（原 §49、§50.1–§50.10）

- 底座：本地仅有 `Wan2.2-Fun-5B-Control`（9.4G）与 `Wan2.2-TI2V-5B`，无 14B 控制模型；回落到 5B + 高分辨率/ROI。
- 分辨率探针（单窗 21 帧、50 步、s=0.80）：832×480 `[48,6,30,52]` 18.52 s / 21.73 GiB；1024×576 `[48,6,36,64]` 28.79 s / 26.31 GiB；1152×640 37.99 s / 29.86 GiB。训练最终选用 **ROI 紧裁 832×480**（`v4_gray128_roi_832x480`），单窗显存余量更大；1024/1152 保留为推理档。
- ROI 有效像素增益（相对 832×480 整帧）：hugging 1.71×（1024）/2.14×（1152）；lego 2.03×/2.54×。
- 统一域：GT 与 coarse 都合成到纯 128 灰底（alpha≥1 + 3×3 闭运算 mask；camA 用 `coarse+(1−α)(128−bg_plate)`），按 clip 联合 bbox 紧裁；同视角 f0 硬锚、跨视角全 mask=1 且 `y_rgb=z_coarse`。
- 新序列 smoke：`03_grappling2/001` 与 `07_tennis/001` 各 13.1/13.2 min、4 对、脏帧 0/21；修复 THuman `render_mesh/intrinsics` 首参 height（竖幅拉伸），输出横幅 832×480 全身。
- 数据集重整断点（Harmony4D 路径变化）与机位轮换角度校验修复；EgoHumans 增量下载被 Drive 配额阻断，后恢复。
- Step2 批量：95 个 Harmony 窗口 → 70 窗成功（280 对）；19 窗部分视角、4 窗 camA 丢弃、2 窗数据病理，经重试/换窗补齐；THuman 152 单人 + 51 双人 = 203 对。
- 最终数据（`audit_v4_dataset.py`，status=pass）：
  - train **666**（351 Harmony4D + 203 THuman + 112 EgoHumans）、val **7**、test **8**；total 681 pairs，缓存 train 9.88 GB。
  - 契约：same `z_mask=[0,1,1,1,1,1]`、`y_rgb[1:]=z_coarse[1:]`；cross `z_mask≡1`、`y_rgb=z_coarse`；`assert_no_gt_leak` 全过。
  - 划分隔离：train/val/test 两两无重叠；test 仅 `01_hugging` + 本机 `02_legoassemble`；Harmony train same 94 / cross 257，THuman 全 cross。
  - ROI 放大（Harmony 351 对）线性中位 **1.73×**，p90 2.62×，头部代理 1.75×。
- EgoHumans 增量：8 序列（basketball 004/013/006/009、volleyball 005/003/011/007），压缩 21.4 GiB；10 个场景 28 窗 = **112 对**；合并入 `cache_train` 与 `manifests/manifest_egohumans.jsonl`。
- 存储：ego 原始 66.70 GB、v4 派生约 4.2 GB；清理合并冗余 `latents/train`（1.73 GB）与 raw PNG（0.53 GB），回收 2.26 GB。

### 11.13 V4 训练与推理门禁（原 §50.10–§50.12）

- 训练：`cache_train/cache_manifest.jsonl`（666 行，same 122 / cross 544），B=1、bf16、lr 1e-4、warmup 100、cosine、grad clip 1.0、CFG dropout 0.05、seed 20261130；`coarse_anchored` + `coarse_normal_inst`；约 0.87 s/step。
- step500 门禁（`v4_gate_step500/`，50 步、CFG 6.0、s=1.0）：same_view fg-PSNR mma5-A 21.27/14.42（**+6.85**）、grapp2-A 19.98/13.53（**+6.45**）；cross_view −0.67～−2.56 dB；背景 dev>12 像素占比 0.5–1.0%，灰底域正常。
- 续训 501–1000：455.9 s；loss 分段 0.2457→0.1848；`checkpoint_step1000.pt`（414.6 MB）。
- step1000 门禁（s=1.0）：same 持平（Δ≤0.08 dB），cross 仍低于 coarse；pred latent 相对差 3.9% 确认权重生效，判断为推理约束。
- 分视角 strength（复用 v2.1 先例）：cross s=0.8 相对 1.0 提升 +1.0～+2.4 dB（mma5-B 12.75→15.17、C 12.89→15.04、D 14.28→15.02、grapp2-B 12.52→13.64、C 11.00→11.94），仍比 coarse 低 0.1–0.8 dB。
- strength sweep（5 cross pair × {0.5,0.6,0.7,0.8,1.0}，`v4_sweep_step1000/sweep_summary.json`）：

| strength | cross mean FG-PSNR |
|---|---:|
| 0.5 | 14.37 |
| 0.6 | 14.30 |
| 0.7 | **14.21**（视觉最佳） |
| 0.8 | 14.03 |
| 1.0 | 12.19 |

- 目检权衡：0.5 ≈ coarse（几乎不精修）；0.7 衣纹/布料纹理清晰且姿态对齐；0.8 形变/漂移增加（mma5-C f020 腰部）；1.0 颜色漂移与重影最重。
- **结论：V4 推理契约暂定 same_view s=1.0 / cross_view s=0.7**；cross PSNR 略低于 coarse 属「贴近 coarse 换细节」的取舍，最终以视觉为准。
- 产物：`v4_gate_step500/`、`v4_gate_step1000/`、`v4_gate_step1000_s08cross/`、`v4_sweep_step1000/`（每档 gate_metrics + panel + zoom + `sweep_summary.json`）；脚本 `v4_val_gate.py`（`--strength-same/--strength-cross`）、`v4_strength_sweep.py`。
- **12-03 契约冻结**（`v4_fg_roi_refiner/freeze_manifest.json`，status=frozen）：
  - 模型：`checkpoint_step1000.pt` SHA `7de85c1d…cd7d57`；config SHA `c6944bc2…3527b`；`coarse_anchored` + `coarse_normal_inst`；50 步、CFG 6.0、shift 5.0、seed=20261130+index；ROI 832×480 / latent `[48,6,30,52]`。
  - 数据指针：train 666 / val 7 / test 8；val manifest SHA `fd3be907…18baa8`。
  - 冻结范围仅推理；改权重/ZeroConv 输入/strength 默认值/域定义需新版本重新确认。
- 修 `v4_val_gate.py` strength 记录 bug：decode 阶段复用了推理循环残留变量，导致 same_view 的 `gate_metrics.json` 被标成 0.7/0.8（推理本身按 per-view 正确执行）。修复后重跑三组门禁，数值与首轮逐位一致（确定性验证）。脚本新 SHA `8329fbde…d2491`。
- v2 同 case 对照（v2 step1000，`zero_conv_inputs=normal_inst`，SHA `10b49cf6…e5267f`；v2 操作点 same=1.0 / cross=0.8，另跑 cross=0.7 同强度控制组）：

| view | coarse | V4 (s1.0/0.7) | v2 (s1.0/0.8) | v2 (s0.7) |
|---|---:|---:|---:|---:|
| cross mean FG-PSNR | 14.52 | 14.25 | 14.27 | 14.34 |
| same mean FG-PSNR | 13.98 | 20.67 | 20.90 | 20.90 |

- 逐对 V4−v2（v2 s0.8）：same mma5 **+0.22**、grapp2 **−0.68**；cross mma5-B −0.05 / C +0.13 / D **+0.28**、grapp2-B −0.31 / C −0.18。唯一超过 coarse 的是 V4 mma5-D（+0.16）。
- 判读：PSNR 上 V4 与 v2 持平（均值差 ≤0.1 dB），v2 在 4/5 cross 对略高；四列 panel 目检锐度/形变互有高低，PSNR 未支持 V4 优越。两者 cross 均比 coarse 低约 0.3 dB，属「加细节换 PSNR」的已知取舍。
- caveat：v2 训练见过同序列其他窗口，属同 case 对照而非对 v2 的留出泛化测试；灰底 ROI 域的 PSNR 本身低估细节收益。
- 对照产物：`v4_vs_v2_val/`（主对照，v2 s0.8）、`v4_vs_v2_val_s07/`（同强度控制组），各 7 张四列 panel + `comparison.{json,md}`；脚本 `compare_v4_v2_val.py`（SHA `04d78c97…23f7f`）。
### 11.14 V4 留出测试与 ROI AR-FG 预览（第 51 轮）

本轮不重训、不改冻结资产；仅用冻结契约（`v4_fg_roi_refiner/checkpoint_step1000.pt`，SHA `7de85c1d…cd7d57`）推理。产物统一在 `outputs/liverefiner/v4_heldout_eval/`。

**Task 1：test 8 真实留出评测**（`test_eval/`）

- 数据：复用 `v4_dataset_fg_roi` 已审计 test 8（`01_hugging` A/B/C/D + `02_legoassemble` A/B/C/D），跨视角零 GT 泄漏；运行 `v4_heldout_eval.py` 解码 pred/coarse/GT，`summarize_heldout_eval.py` 出五指标。v2 操作点 same=1.0 / cross=0.8，V4 same=1.0 / cross=0.7。
- 均值（same n=2 / cross n=6 / overall）：

| 指标 | coarse | v2 | V4 |
|---|---:|---:|---:|
| FG-PSNR same | 16.37 | 22.68 | **23.48** |
| FG-PSNR cross | **15.11** | 14.51 | 14.71 |
| FG-PSNR overall | 15.43 | 16.55 | **16.90** |
| FG-SSIM overall | 0.8702 | 0.8616 | 0.8650 |
| FG-LPIPS overall ↓ | — | 0.1433 | **0.1405** |
| CLIP-I overall | — | 0.8213 | **0.8348** |
| Laplacian 锐度 pred/GT | — | **0.734** | 0.514 |

- 判读：V4 在 PSNR/LPIPS/CLIP-I 全面领先，same_view +0.80 dB、cross +0.20 dB；SSIM 两者接近（v2 略高，但 coarse 最高，说明该指标在灰底 ROI 上偏向平滑）。**锐度比 V4 更低不是退化**：v2 在 hugging camA f010/f020 把黑裤生成成短裤/裸腿（CLIP-I 与 GT 不符而锐度更高），V4 衣物内容与 GT 一致。cross 上 coarse PSNR 仍最高（15.11），属「贴 coarse/低纹理」的已知取舍。
- 产物：`metrics.json`、`metrics.md`、8 张四列 panel（Coarse | v2 | V4 | GT）与 8 张面部/衣料 zoom；两重量 `run_summary.json` 含 checkpoint SHA、per-view strength、`crop_box_xyxy`。

**Task 2：81 帧 ROI AR-FG 预览**（`ar/`）

- 条件：81 帧联合 bbox（margin 0.10）紧裁 → 832×480，纯 128 灰底；窗口 `[0:21]/[20:41]/[40:61]/[60:81]`，每窗独立 VAE 编码、无 blending、硬锚上一窗干净边界帧。CamA same_view s=1.0（W0 锚 `ref_i0_fg`），CamB/CamC cross_view s=0.7；`full_ref = CamA ROI I0_fg`；CamC 为 48 帧环绕、无 GT。
- 指标（V4 / coarse）：

| 段 | 视角 | 类型 | s | FG-PSNR 81f | FG-SSIM | FG-LPIPS | f40–80 PSNR | 最大接缝比 | 对照 v2 AR (§48) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| hugging camA | same | 1.0 | 18.76 / 19.02 | 0.8247 | 0.1371 | 17.94 / 18.41 | 2.115 | 18.95 |
| hugging camB | cross | 0.7 | 17.29 / 17.15 | 0.9141 | 0.0732 | 16.86 / 16.83 | 0.894 | 17.06 |
| lego camA | same | 1.0 | 17.07 / 17.46 | 0.8313 | 0.1731 | 15.76 / 17.12 | 2.475 | 17.11 |
| lego camB | cross | 0.7 | 13.51 / 13.63 | 0.8501 | 0.1698 | 13.40 / 13.56 | 0.872 | 13.32 |

- 接缝：CamA s=1.0 硬锚的相邻差比最高 2.12/2.48（§48 v2 AR s=0.8 为 ≤1.22），但接缝处绝对差 `delta_err` 仅 2.4–8.8（灰底域），无累积漂移；CamB/C 均 <0.9。lego camA 接缝比偏高与 f60 窗边界可见伪影一致（前景人物左臂附近黄绿色块），列为待审片重点；hugging 无同类伪影，f000–f080 与 GT 的灰底边界、面部/衣纹均优于 v2 全帧 AR（v2 f020/f040 灰底色块漂移、f080 衬衫糊入灰底）。
- lego 三人 clip 的红棕色 coarse 烘焙色在 v2/V4 均未被修正，只作 review；不据此判定权重优劣。
- 耗时：环绕 54.4 s / 57.7 s；81 帧段单窗约 18–20 s。
- 交付：`ar/{scene}/compare_camA_v4_roi_ar_81f.mp4`、`compare_camB_v4_roi_ar_81f.mp4`、`compare_camC_orbit_v4_roi_48f.mp4`（ffprobe：h264 / 16/1 / 81/81/48 帧，见 `ar/ffprobe_report.json`）；跨场景拼图 `ar/panel_v4_vs_v2_ar_81f.jpg`（列：§48 v2 AR 全帧 | V4 AR ROI | GT ROI；f000/020/040/060/080）；汇总 `ar/ar_metrics.{json,md}`。
- 新脚本：`v4_heldout_eval.py`、`summarize_heldout_eval.py`、`v4_build_ar_roi_conditions.py`、`run_v4_ar_fg.sh`、`make_v4_ar_videos.py`、`summarize_v4_ar.py`；未改任何冻结权重/门禁资产。
- caveat：灰底 ROI 的 PSNR/SSIM 低估纹理收益；锐度指标偏好噪声纹理；接缝比在 s=1.0 下天然高于 s=0.8，需结合目检。
- **下一步（待确认）**：审片 `panel_v4_vs_v2_ar_81f.jpg` 与 6 个 MP4；采纳则把 81 帧/AR 预览默认权重换为 V4，并决定是否清理 lego f60 接缝（s 下调或窗起点调整）。

### 11.15 当前 AR-FG 人群 mask 审计（第 52 轮，进行中）

- 审计对象：`outputs/liverefiner/v4_heldout_eval/ar/conditions/<scene>/<cam>/masks/`（camA/B 81 帧、camC 48 帧）；camA/B 源于 `phase3/video_ar_fg_v2_81f/_conditions/*/masks`，camC 源于 coarse 渲染 alpha≥1 + 3×3 闭运算。
- 抽帧拼图（5 帧/机位，上排 GT/coarse+mask 叠加、下排二值 mask）：`mask_audit/panel_masks_hugging.jpg`、`panel_masks_legoassemble.jpg`、合并图 `panel_masks_all_scenes.jpg`；细节放大 `zoom_mask_details.jpg`、`zoom_camC_{hugging,legoassemble}.jpg`；脚本 `inspect_masks_panel.py`。
- 量化：camA/B mask 相对 GT 非灰像素（`|GT−128|>10`）**零漏检**，仅因闭运算/缩放多出 0.4–2.1k 像素（约 0.3–1.6%），即 mask ≈ GT 非灰区域的外扩，不是人体语义分割。
- 已知缺陷（视觉确认）：
  - lego camA f020/f040 mask 含顶部背景墙横带与左侧白块，f080 左侧含大块背景；lego 塔/道具整体在 mask 内（camA/B、camC 均可见）→ 精修器被要求重绘塔与背景，橙棕色漂移有相当部分来自输入定义，而非纯模型问题。
  - hugging camA f060 含右手物件/手机；f080 右侧人物被画幅右边界截断，mask 保留截断轮廓。
  - camC mask 目检与 coarse 人体贴合，无漏人；面积随环绕距离变化（lego 15.8–35.2%、hugging 7.5–15.5%），属视角缩放而非帧间抖动。
- 结论：camA/B 的「人群 mask」实为「非灰区域 mask」，道具/背景残片与截断人体一并进入精修；这解释了 lego 塔与背景被重绘、以及部分灰底色块。修复方向需重新定义人体语义 mask（如 SAM2 多人掩码 ∩ 非灰区域），并决定道具是否排除、边框截断是否补 ROI。
- 全帧二值 mask 可直接取用：`ar/conditions/<scene>/<cam>/masks/00000.png …`。

### 11.16 SAM2 人体 mask 修复（第 52 轮）— 待审

- 方案（已确认）：每帧用 SMPL-X instance 逐人提示 SAM2.1-hiera-large（box + 区域正点 + 他人/非人体前景负点，按 instance IoU 选候选），得到人群并集后执行 `SAM2 ∪ ∩ 现有非灰 mask ∩ dilate(instance,12)`。instance 外环带只保留 12 px，用于覆盖头发/衣物边缘，同时剔除塔、墙带、白块等非人体区域。
- 脚本：`src/liverefiner/refine_human_masks_sam2.py`（sam2 环境，`--frames` 支持抽帧）；全量 324 帧约 15 min。
- 结果（新 mask 相对旧 mask 的剔除比例，均值）：hugging camA 15.0%、camB 12.3%；lego camA 18.1%、camB 29.1%。lego 塔底部、f020 顶部墙带、左侧白块、右侧背景窗框均被剔除；hugging 仅剔除阴影/外扩边缘。新 mask 面积（占 ROI）：hugging camA 25.6%、camB 11.6%；lego camA 28.2%、camB 14.7%。
- SAM2 失败回退：hugging camB 38 个「人-帧」、lego camA 6 个，回退为 instance+9 ∩ 旧 mask，抽帧确认人体完整；无一帧整体回退。
- 残余问题：当道具在 2D 上遮住人体（lego camA 腰侧塔块、camB 手持积木），人体轮廓与道具像素重叠，任何人体 mask 都会保留该区域；这属于「人体-only 重建不包含道具」的固有取舍，不是 mask 定位误差。
- camC 未改：mask 来自 4DGS alpha，天然只含人体，无 GT 可跑语义分割。
- 产物：`mask_audit/human_masks/{scene}/{cam}/00000…00080.png`（81 帧）、`refine_summary.json`、`refine_full.log`；审片图 `panel_human_masks_sam2_{hugging,legoassemble}.jpg`（新 mask 叠加 / 被剔除区域 / 二值 mask）、`fallback_spotcheck.jpg`。
- 待确认：审片通过后，将新 mask 写回 `ar/conditions/<scene>/{camA,camB}/masks` 并重跑 AR-FG（81 帧 ×2 机位 ×2 场景 + 环绕），预计沿用第 51 轮契约与权重。

### 11.17 SAM2 人体 mask v2：完整外轮廓与内部填实（第 53 轮）— 待审

- 反馈：v1 在 hugging 人物内部留下黑色非人体区域，lego 外轮廓仍有缺口/锯齿；目标改为「每个人外轮廓完整、内部孔洞填实、遮挡物暂不区分」，同时继续排除人体外部背景。
- 方法：逐人 SAM2 候选先做外轮廓平滑与填洞，再与同 ID 的 instance 几何投影取并集，补回 SAM2 漏掉的肢体/遮挡部位；并集后限制在 `现有非灰 mask ∩ dilate(instance,20)`，再做 7×7 闭运算、逐人内部填洞、3×3 中值 + σ0.8 高斯平滑，并重新约束回前景/instance 外环。只填每个人内部的洞，不把多人之间的背景间隙整体涂白。
- 全量：hugging/legoassemble × camA/camB，共 324 帧；输出 `mask_audit/human_masks_v2/{scene}/{cam}/00000…00080.png`。
- 相对旧非灰 mask 的平均剔除比例：hugging camA 8.0%、camB 8.3%；lego camA 8.6%、camB 16.2%。平均面积占 ROI：28.9%、12.6%、32.8%、18.1%。
- 校验：所有帧均 81/81；最终 mask 相对 `非灰 mask ∩ instance+20` 的外部新增像素为 **0**；instance 召回率最低 0.999684。SAM2 回退仍为 hugging camB 38、lego camA 6 个「人-帧」，由 instance 几何补全保留人体。
- 审片图：`mask_audit/panel_human_masks_v2_{hugging,legoassemble}.jpg`（每帧三行：旧 mask 叠加 / v2 叠加 / v2 二值），细节图 `zoom_human_masks_v2_{hugging,legoassemble}.jpg`。
- 校验摘要：`mask_audit/human_masks_v2/{refine_summary,validation_summary}.json`；脚本 `src/liverefiner/refine_human_masks_sam2.py`、`src/liverefiner/inspect_masks_panel.py`。
- camC 未改：仍使用 4DGS alpha 人体 mask。
- 待确认：审片通过后写回 `ar/conditions/<scene>/{camA,camB}/masks`，按第 51 轮冻结 V4 契约重跑 AR-FG 与 6 个 MP4；当前未覆盖旧 mask、未改冻结权重/门禁。

### 11.18 SAM2 人体 mask v3：instance 轮廓权威与背景凹口修复（第 54 轮）— 待审

- 反馈：v2 在 legoassemble camA f000 将右侧人物背后的背景纳入人体轮廓。根因是 SAM2 候选虽然与本人 instance 的 IoU 最高，仍沿背后背景扩张，而 v2 允许其扩展到 instance+20。
- 方法：以 SMPL-X/4DGS `instance` 投影为人物外轮廓权威；SAM2 仅在本人 instance 内提供语义支持（`sam_pad=0`），不再向外扩张。每个人先与平滑后的 instance 几何取并集，最终限制在 `非灰 mask ∩ instance+3`；只填面积 ≤256px 的内部小洞，不填大面积背景凹口；再做边界平滑并重新约束到紧外环。凸包局部补全因增加 6–25% 面积且会吞入背景/道具，未采用。
- 全量：hugging/legoassemble × camA/camB，共 324 帧；输出 `mask_audit/human_masks_v3/{scene}/{cam}/00000…00080.png`。
- 相对旧非灰 mask 的平均剔除比例：hugging camA 11.0%、camB 15.2%；lego camA 21.0%、camB 26.1%。平均面积占 ROI：27.9%、11.7%、28.3%、16.0%。
- 校验：所有帧均 81/81；在 `instance+20` 和 `instance+3` 之外的新增像素均为 **0**，在旧非灰 mask 之外新增像素为 **0**；instance 召回率为 hugging camA 0.998465、camB 0.997114、lego camA 0.998409、camB 0.994802。SAM2 回退为 hugging camB 38、lego camA 6 个「人-帧」，由 instance 几何保留人体。
- 回归点：legoassemble camA f000 右侧人物背后的背景已从 mask 移除；原 v2/v3 对照见 `mask_audit/regress_lego_camA_f000_v2_vs_v3.jpg`。
- 审片图：`mask_audit/panel_human_masks_v3_{hugging,legoassemble}.jpg`（每帧三行：v2 叠加 / v3 叠加 / v3 二值），细节图 `zoom_human_masks_v3_{hugging,legoassemble}.jpg`。
- 校验摘要：`mask_audit/human_masks_v3/{refine_summary,validation_summary}.json`；脚本 `src/liverefiner/refine_human_masks_sam2.py`、`src/liverefiner/inspect_masks_panel.py`。
- camC 未改：仍使用 4DGS alpha 人体 mask。
- 待确认：审片通过后写回 `ar/conditions/<scene>/{camA,camB}/masks`，按第 51 轮冻结 V4 契约重跑 AR-FG 与 6 个 MP4；当前未覆盖旧 mask、未改冻结权重/门禁。

### 11.19 人体语义过滤 + 物挡人 Ignore 掩码（第 55 轮）— 待审

- 反馈：目检 `ego_legoassemble` SAM2 对比图确认两类缺陷——① SAM2 类别无关，吞入三脚架/积木边缘（camA）与双人夹缝背景（camB f060）；② 前景积木/脚架真实遮挡人体，GT 轮廓出现缺口。目标：通用「人体语义硬过滤 + 物挡人 Ignore」模块，不写单场景规则，不重训模型。
- 模型盘点（`/mnt/d/yunfei` 跨项目）：可用人体语义模型为 `mattmdjaga/segformer_b2_clothes`（ATR 18 类，本地 HF 缓存）与 Sapiens-Seg 0.3b Goliath-28（`LHM/pretrained_models/sapiens/seg/...torchscript.pt2`）；BiRefNet 仅有权重、无独立推理入口且非人体语义；未找到 Mask2Former / DeepLab-COCO / SCHP / HRNet 权重。dygsa 无分割权重。
- 后端选择：默认 `--semantic-backend segformer`。Sapiens 在逐人竖裁下对小/遮挡人召回不足（camA f000 ID0 召回 0.336、ID2 0.0），SegFormer 同设置为 0.745 / 0.994 / 0.689；Sapiens 保留为可选项。
- 方法（`src/liverefiner/clean_human_mask.py`）：
  - `instance_id` 以模态值判背景（lego 为 255，人物 ID 为 0/1/2），逐 instance 取 3:4 竖构图 crop（`--crop-margin 0.05`）解析后按像素 max 聚合，得到 `M_human`；人体类 = ATR 全部类别去掉 Background / Bag / Sunglasses。
  - 护栏 `Dilate(instance>0, 30px)`（61×61 椭圆）；语义过滤结果 `filtered = M_sam2 & (M_human ≥ 0.5) & guard`。
  - 几何权威（12-03 决策，默认开启，`--no-geometry-authoritative` 可关闭）：`M_vis = filtered ∪ (instance & alpha)`，即 instance 人体几何内且被 coarse alpha 支撑的像素一律判为可见人体，不再进入 `M_ignore`。
  - 三区解耦：`M_ignore = M_4dgs_alpha & ~M_vis`（训练 Loss 与评测权重置 0，现只含人体几何外的冲突区），`M_bg = ~(M_vis | M_ignore)`；合成测试验证三区互不重叠且穷尽。
  - SAM2 负点回灌对照：本人 instance 正点 32、他人 instance 负点各 12、`M_sam2 & ~M_human` 负点 24，`multimask_output=True` 取与本人 instance IoU 最大者，IoU<0.35 回退 instance。两种方式在几何权威下都补回几何像素，回灌相对直接过滤额外残留语义非人体 camA 177,922 px、camB 44,727 px，且人体内部出现噪点孔洞；直接过滤在 `filtered` 内残留为 0。故 `M_vis` 采用直接过滤，回灌仅作对照输出 `m_vis_feedback/`。
- 全量（lego camA + camB × 81 帧 = 162 帧）：

  | 指标 | camA | camB |
  |---|---|---|
  | 旧 SAM2 面积 → `M_vis` | 13,733,359 → 8,415,022 | 5,633,191 → 6,088,002 |
  | 旧 mask 内语义非人体面积（`filtered` 已全部剔除） | 5,981,661 → 0 | 238,450 → 0 |
  | 几何补回面积（`instance & alpha`，旧 SAM2 未覆盖） | 697,277 | 701,766 |
  | `M_vis` 内语义判非人体面积（几何补回所致） | 658,751 | 672,044 |
  | alpha 外像素（背景/道具漏吸） | 5,705,893 → 667,241（−88.3%；均值 70,443 → 8,238 px/帧） | 587,703 → 522,531（−11.1%） |
  | `ignore_ratio = ΣM_ignore / Σalpha` | 0.0687（峰值帧 0.0970） | 0.1360（峰值帧 0.1538，6/81 帧 >0.15） |
  | `M_ignore` 落在 instance 几何内的面积 | 0 | 0 |

- 门禁复跑（15%，21 帧窗口，`clean_ignore_gate()`）：camA 0.0709 / 0.0692 / 0.0608 / 0.0742，camB 0.1243 / 0.1344 / 0.1472 / 0.1397（窗口 000-020 / 020-040 / 040-060 / 060-080），**8 个窗口全部 `skip=False`**；camB 040-060 窗口 0.1472 逼近阈值（单帧峰值 0.1538）。

- `camB f060` 背景漏吸面积变化：旧 SAM2 67,589 px；语义过滤后 `filtered` 63,397 px（剔除 4,192 px，全部为语义非人体：instance 背景区 2,723 px、alpha 外 1,107 px；按到 instance 距离分带 0–5px 1,716 / 5–15px 875 / 15–30px 132 / >30px 0）；几何权威补回 10,267 px（`M_vis` 73,664 px），`M_ignore` 11,192 px（14.5%，全部在几何外）。残留 alpha 外 7,829 px 全部位于 30px 护栏内且语义判为人体（发丝/衣物边缘）。目检确认：右侧弯腰人手臂与躯干之间的沙发背景条、头部发际、手与积木交界已从 mask 移除（`zoom_camB_f060_gap.jpg`、`full_camB_f060.jpg`）。
- camA 道具清除：旧 SAM2 在 camA 把积木堆与两人之间的背景整片纳入（f000 旧 mask 165,040 px vs alpha 108,118 px），语义过滤后 alpha 外像素由 59,731 降至 13,365；全序列 alpha 外均值 70,443 → 8,238 px/帧。几何补回仅 5,685 px（f000），集中在衣物边缘与手持积木接触处。
- `M_ignore` 构成（12-03 决策后）：几何内像素全部改判可见人体，`M_ignore` 只保留「alpha 声称人体、但像素落在 instance 人体几何之外且语义判非人体」的冲突区；camA 0.0687、camB 0.1360（决策前为 0.1525 / 0.2450，其中 camA 8.38%、camB 10.89% 来自解析器假阴性，如 camB f060 中间弯腰人背部被判非人体）。诊断图 `diag_ignore_split.jpg`（橙=几何补回，青=`M_ignore`）。已知取舍：若道具真实遮挡人体但 4DGS instance 几何仍覆盖该处，这些像素现在按可见人体监督，不再被 ignore。
- ROI 缓存门禁：`src/liverefiner/v4_build_roi_cache.py` 新增 `clean_ignore_gate()`，新增参数 `--clean-mask-root`（指向本模块输出根）与 `--max-ignore-ratio`（默认 0.15）；窗口级 `ignore_ratio = Σarea(M_ignore) / Σarea(alpha)`，超阈值返回 `status=skipped_ignore_gate` 并记录 `dropped_views`；metadata 增加 `ignore_gate` 字段。`clean_ignore_gate()` 另加可选 `alpha_dir`，用于 alpha 不在 `liverefiner_conditions/` 的旧 clip（lego 为 `coarse_renders_backdistilled_v2_patched/{cam}/coarse`）。合成测试：ratio 0.2 → skip，0.1 → pass。
- 产物：`outputs/liverefiner/v4_mask_clean_check/ego_legoassemble_clip0/{camA,camB}/{human_prob,m_vis,m_ignore,m_bg,m_vis_feedback}/00000…00080.png`（概率图为 16-bit）、`summary.json`、对比图 `panel_lego_mask_clean.jpg`（Old SAM2 | Cleaned M_vis | M_ignore 高亮 | Cleaned GT_fg）、方法对照 `panel_lego_method_compare.jpg`（Old SAM2 | Direct filter | SAM2 feedback | M_human 概率）、诊断图 `zoom_camB_f060_gap.jpg` / `full_camB_f060.jpg` / `diag_ignore_split.jpg`；日志 `v4_mask_clean_check.log`。
- 未重训模型、未写回任何 mask、未改冻结权重与既有门禁阈值；camC 未涉及（mask 来自 4DGS alpha，无 GT 可跑语义解析）。
- 待确认：① 目检 `panel_lego_mask_clean.jpg` / `panel_lego_method_compare.jpg`；② 15% 门禁在几何权威定义下 8 个窗口全部通过，是否需要为 camB（040-060 窗口 0.1472）留余量；③ 是否按新掩码写回并重跑 AR-FG。


### 11.20 清洗 mask 写回 + 全量重建 ROI 训练对 + 重训（第 56 轮，进行中）

- 决策：按 15% 门禁把 `clean_human_mask.py` 的 `M_vis` 写回训练数据并重训；`v4_dataset_fg_roi`、`v4_fg_roi_refiner`、`freeze_manifest.json` 全部保持不动，新数据写入 `outputs/liverefiner/v4_dataset_fg_roi_clean/`，新权重写入 `outputs/liverefiner/v4_fg_roi_refiner_clean/`。val(7)/test(8) 缓存不重建，重训结果仍可与冻结 V4 直接对比。
- 前置修复：`src/liverefiner/restore_dynamic_gt.py` 用残留 `gt/cameras.json` 的 `K_fisheye/dist/K_out` 重新去畸变还原 102 个 dynamic clip 的 `gt/{tag}/{frame:05d}.png`（8568 帧，0 缺失，5m22s）；与 `raw_pairs/*/gt_rgb` 逐字节比对一致。
- 条件图重渲染：97 个 clip 的 `liverefiner_conditions/{cam}/{coarse,alpha,depth,normal,instance,instance_id}` 用 `render_dynamic_conditions.py` 重出（8 worker，CPU 瓶颈约 1600%/worker；`CUDA_HOME=/usr/local/cuda-12.1` 修 gsplat compute_89 JIT）。重渲染几何与冻结 instance map 完全一致。
- 清洗全量：104 clip × 4 cam = 416 视图全部产出 `{human_prob,m_vis,m_ignore,m_bg}` 与 `summary.json`、对比 panel（`outputs/liverefiner/v4_clean_masks/{clip}/{cam}/`）。`clean_human_mask.py` 增加「某 cam 解析到 0 帧即报错」，避免 `--clip` 路径写错时静默产出空结果（本次曾因相对路径踩到）。
- `ignore_ratio` 全量分布（416 视图）：均值 0.1439、中位 0.1412、p90 0.1888、最大 0.3145；分档 5-10% 44 / 10-15% 203 / 15-20% 134 / 20-25% 29 / 25-30% 4 / 30%+ 2。
- **门禁粒度改为按视图**（关键决策）：15% 下 104 个 clip 中有 76 个至少一个视图超阈值，若沿用「clip 级全有全无」会丢掉 73% 的 clip；只有 17 个 clip 是 camA 本身超阈值。`v4_build_roi_cache.py` 现在对超阈值的非 camA 视图标 `dropped_view=true / drop_reason=ignore_gate`，camA 超阈值才整 clip 返回 `skipped_ignore_gate`（camA 是 same-view 锚点，丢掉就没有参考帧）。阈值本身仍为用户指定的 15%。
- 重建结果（train 101 clip）：84 个 clip 产出 **227 个训练对**（same_view 84 / cross_view 143），全部 `fg_mask_source=clean_m_vis`；17 个 clip 因 camA 超阈值跳过；59 个 clip 共丢弃 109 个视图。与冻结 `manifest_harmony4d` 训练对相比：保留 206、新增 21（6 个此前未入 manifest 的 clip）、淘汰 145。
- 原先因 SAM2 塌陷被剔除的 5 个 clip 中 **4 个已恢复**（`ballroom_002_401`、`ballroom_012_241`、`mma4_001_161`、`mma4_014_161`）；`grappling_040_081` 仍因 camA 0.153 跳过。
- Latent 重缓存：227 对全部缓存并通过 shape/finite 校验（`cache_v4_latents.py`，5 GPU，208s，0 缺失）。
- 重训 manifest：`outputs/liverefiner/v4_dataset_fg_roi_clean/manifests/train_manifest_clean.jsonl` = 227 新 harmony + 203 THuman2.1 + 112 EgoHumans（后两者沿用冻结缓存，THuman 无可用 alpha、清洗为空操作；EgoHumans clip 目录已删、无法重跑清洗）= **542 对**（cross_view 430 / same_view 112），冻结 V4 为 666 对。pair_id 唯一、无红线序列、仅 train split。
- 训练：`src/liverefiner/train.py`，参数与冻结 V4 完全一致（`total_steps=1000, lr=1e-4, warmup=100, cfg_dropout=0.05, seed=20261130, y_rgb_mode=coarse_anchored, zero_conv_inputs=coarse_normal_inst, balance_views=false`），仅换 manifest 与输出目录。
- 训练完成：`outputs/liverefiner/v4_fg_roi_refiner_clean/checkpoint_step1000.pt`（414,597,992 B，1000 步，950s）。分段平均 loss：

  | 步段 | 冻结 V4（666 对） | 清洗重训（542 对） |
  |---|---|---|
  | 1-250 | 0.2027 | 0.2048 |
  | 251-500 | 0.1925 | 0.1689 |
  | 501-750 | 0.1759 | 0.1869 |
  | 751-1000 | 0.1687 | 0.1427 |

  两份 manifest 的 pair 集合不同，loss 不可直接比较；仅作训练是否收敛的记录。
- 冻结资产校验：`v4_fg_roi_refiner/checkpoint_step1000.pt` SHA256 仍为 `7de85c1d…cd7d57`；`v4_dataset_fg_roi/` 的 val/test 缓存与 `freeze_manifest.json` 未改动。新数据根 4.3 GB，`/mnt/d` 剩余 1.6 TB。
- 待确认：① 是否用冻结 val(7)/test(8) 缓存跑 `v4_val_gate.py` 与冻结 V4 做同口径对比（same-view 1.0 / cross-view 0.7）；② 542 对少于冻结 666 对（harmony 227 vs 351），是否接受 15% 门禁带来的数据量下降，或放宽阈值重跑；③ 是否把清洗后的 mask 写回 AR-FG 推理条件。

### 11.21 当前操作与问题清单（第 56 轮收尾，2026-12-04）

**当前状态**：无后台任务在跑。11.20 的全部产物已落盘并校验；冻结的 `v4_dataset_fg_roi/`、`v4_fg_roi_refiner/`、`freeze_manifest.json` 未被写入。

**本轮实际执行的操作（按序）**

| # | 操作 | 结果 |
|---|---|---|
| 1 | `restore_dynamic_gt.py` 还原 102 clip 的 GT | 8568 帧，0 缺失，与 `raw_pairs/*/gt_rgb` 逐字节一致 |
| 2 | `render_dynamic_conditions.py` 重渲染 97 clip 条件图 | 97/97 完成；几何与冻结 instance map 一致 |
| 3 | `clean_human_mask.py` 清洗 104 clip × 4 cam | 416 视图全部产出 `m_vis/m_ignore/m_bg/human_prob` + `summary.json` + panel |
| 4 | 统计 `ignore_ratio` 全量分布 | 均值 0.1439 / 中位 0.1412 / p90 0.1888 / 最大 0.3145 |
| 5 | 门禁粒度由 clip 级改为按视图 | 阈值仍 15%；仅 camA 超阈值才整 clip 跳过 |
| 6 | `rebuild_clean_roi.py` 8 路并行重建 train ROI 对 | 84 clip / 227 对；17 clip 跳过；59 clip 丢 109 视图 |
| 7 | `cache_v4_latents.py` 重缓存 latent | 227/227，208s，shape/finite 校验全过 |
| 8 | 生成重训 manifest | `train_manifest_clean.jsonl` 542 对（227 harmony + 203 THuman + 112 EgoHumans） |
| 9 | `train.py` 重训 1000 步 | `v4_fg_roi_refiner_clean/checkpoint_step1000.pt`，950s |
| 10 | 冻结资产校验 | 冻结 checkpoint SHA 仍 `7de85c1d…cd7d57`；val/test 缓存未动 |

**问题与遗留项**

1. **数据量下降未确认是否可接受**（阻塞后续）：harmony 训练对 351 → 227，总训练对 666 → 542。来源是 15% 门禁：109 个视图被丢、17 个 clip 因 camA 超阈值整 clip 跳过。若要回到 666 量级只能放宽阈值（例如 20% 可多回 ~40 视图），需你定阈值。
2. **门禁粒度是我改的，不是原始设定**：15% 下 76/104 clip 至少一个视图超阈值，clip 级全有全无会丢 73% 的 clip，因此改为按视图。阈值未动，但「一个视图超阈值就丢整个 clip」这条语义已不再成立，需要你确认这个读法。
3. **重训 checkpoint 尚未做任何评测**：`v4_fg_roi_refiner_clean/checkpoint_step1000.pt` 还没有跑过 `v4_val_gate.py` 或 test 8 留出评测，与冻结 V4（same-view 20.67 / cross-view 14.25 FG-PSNR）没有同口径数字。两份 manifest 的 pair 集合不同，训练 loss 不可直接比较（0.1427 vs 0.1687 仅说明收敛）。
4. **`M_ignore` 目前没有进入 loss**：ROI 构建只读 `m_vis`（作 `masks/*_union.png` → `fg_mask_latent`），`m_ignore` 只被 `clean_ignore_gate()` 用于门禁。而 `contracts.py:154-164` 的 `masked_flow_loss` 权重为 `1 + 2·fg_mask_latent`（背景 1.0 / 前景 3.0），**没有 weight-0 区域**。因此物挡人区域现在被当作普通背景监督，而不是「不计损失」。要真正实现 Ignore 需改 `contracts.py` / `model.py` / `data.py` / `train.py` / `cache_latents.py` / `finalize_v4_cache.py` / `v4_build_roi_cache.py`，属于契约变更，未做。
5. **训练集内 mask 质量不一致**：227 个 harmony 对用清洗后的 `clean_m_vis`，而 203 个 THuman2.1 与 112 个 EgoHumans 对沿用冻结缓存的旧 mask。THuman 无可用 alpha（单主体 `instance == fg_mask`，清洗为空操作）；EgoHumans 的 clip 目录已删除、无法重跑清洗。
6. **`rebuild_clean_roi.py` 的统计仍不可信**：子进程把结果打成多行 JSON 数组，原先按行解析导致 8 个 part 日志的 `ok/skipped_ignore_gate/error` 全为 0。已改为 `raw_decode` 解析，但**修复后没有重跑**，所以 `logs/rebuild_part*.log` 里的计数仍是修复前的 0；真实结果以 `manifests/manifest_harmony4d.jsonl`（227 行）与 manifest 审计为准。
7. **`v4_dataset_fg_roi_clean/manifests/train_manifest.jsonl` 是空文件（0 行）**：`v4_build_roi_cache.py` 的 `merge_train_manifests()` 每个 clip 都会重写它，8 个并行 worker 并发写同一路径，结果不可靠。重训用的是独立生成的 `train_manifest_clean.jsonl`（542 行），该空文件不要使用。
8. **本次踩到的两个静默失败**（均已修）：① `clean_human_mask.py` 遇到错误的 `--clip` 相对路径会解析出 0 帧并继续跑到最后才崩，已加「0 帧即报错」；② 4 个 clip 的重渲染被中断后日志已存在、reverse worker 直接跳过，已重跑；重跑时又因相对路径失败一次，改绝对路径后成功。
9. **`finalize_v4_cache.py` 仍硬编码 `ROOT = v4_dataset_fg_roi`**：本轮没有用它（新缓存由 `cache_v4_latents.py` 直接产出带 `cache_path` 的 manifest 并已逐个校验）。若以后要对新根做 finalize，需要先加 `--root` 参数。
10. **训练耗时 950s vs 冻结 456s**：同为 1000 步、同参。原因未查（可能与新缓存分散在 5 个 shard 目录、跨两个数据根的读取路径有关），不影响权重，仅记录。

**下一步待你确认**：① 是否用冻结 val(7)/test(8) 跑 `v4_val_gate.py` 做同口径对比；② 15% 阈值与 542 对的数据量是否接受，或换阈值重跑；③ 是否把 `M_ignore` 做成真正的 weight-0 loss 通道（契约变更）；④ 是否把清洗后的 mask 写回 AR-FG 推理条件。

### 11.22 第 56 轮收尾：三方同口径评测 + 误杀诊断 + AR-FG 首帧清洗（第 57 轮，2026-12-04）

本轮严格遵守：不重洗数据、不重训模型、不改 7 文件 weight-0 loss 契约、不覆盖任何冻结资产。

#### 0. 预处理清理

- 已删除空文件 `v4_dataset_fg_roi_clean/manifests/train_manifest.jsonl`（0 行，8 个并行 worker 并发重写所致）。重训使用的是独立生成的 `train_manifest_clean.jsonl`（542 行），删除不影响可复现性。
- 日志计数、`finalize_v4_cache.py` 硬编码、训练耗时三项按要求本轮不返工。

#### 1. 任务 1：Val(7) + 留出 Test(8) 四方同口径评测

**操作点（与冻结 V4 完全一致）**：`same_view s=1.0 / cross_view s=0.7`，CFG=6.0，50 步，`y_rgb_mode=coarse_anchored`，`zero_conv_inputs=coarse_normal_inst`，`seed_base=20261130`，跨视角严格零 GT 泄漏。4 次推理各占 1 张 GPU（`v4_heldout_eval.py`），产物：
`outputs/liverefiner/v4_clean_eval/{val_frozen,val_clean,test_frozen,test_clean}/`。

**四方对比脚本**：新增 `src/liverefiner/v4_clean_compare.py`（复用 `summarize_heldout_eval.py` 的 `clip_embed/composite/load_frames/lpips_batch/sharpness`），列固定为 `Coarse 4DGS | Frozen V4 (666对, step1000) | Clean V4 (542对, step1000) | GT`，比 `summarize_heldout_eval.py` 多两项：背景偏离灰底占比 `bg_frac_dev_gt12`、以及 `edge-left/edge-right` 轮廓极值放大。必须用 `/root/miniconda3/envs/lhmpp/bin/python`（skimage/lpips 只在该环境）。

**口径校验**：val 上 Frozen V4 复现了冻结门禁数字（same_view FG-PSNR 20.67 / cross_view 14.25），说明评测链路与冻结口径一致。

**Test(8) 汇总**（`v4_clean_eval/test/metrics.md`）

| 分组 | 指标 | Coarse 4DGS | Frozen V4 (666) | Clean V4 (542) |
|---|---|---:|---:|---:|
| same_view (n=2) | FG-PSNR | 16.37 | **23.48** | 23.14 |
| same_view | FG-SSIM | 0.8939 | **0.8886** | 0.8871 |
| same_view | FG-LPIPS ↓ | 0.1012 | 0.0914 | **0.0906** |
| same_view | CLIP-I | 0.8810 | **0.9147** | 0.9099 |
| same_view | 前景锐度比 pred/GT | 0.399 | 0.946 | **1.058** |
| same_view | 背景偏离灰底占比 | 0.0051 | 0.0106 | **0.0092** |
| cross_view (n=6) | FG-PSNR | 15.11 | 14.71 | **14.75** |
| cross_view | FG-SSIM | 0.8623 | 0.8572 | **0.8573** |
| cross_view | FG-LPIPS ↓ | **0.1547** | 0.1568 | 0.1565 |
| cross_view | CLIP-I | 0.7848 | **0.8082** | 0.8027 |
| cross_view | 前景锐度比 pred/GT | 0.347 | **0.370** | 0.363 |
| cross_view | 背景偏离灰底占比 | 0.0036 | 0.0059 | **0.0058** |
| overall (n=8) | FG-PSNR | 15.43 | **16.90** | 16.85 |
| overall | FG-SSIM | 0.8702 | **0.8650** | 0.8648 |
| overall | FG-LPIPS ↓ | 0.1413 | 0.1405 | **0.1400** |
| overall | CLIP-I | 0.8088 | **0.8348** | 0.8295 |
| overall | 前景锐度比 pred/GT | 0.360 | 0.514 | **0.537** |
| overall | 背景偏离灰底占比 | 0.0040 | 0.0071 | **0.0067** |

**Val(7) 汇总**（`v4_clean_eval/val/metrics.md`）：overall Frozen 16.08 / Clean 16.03 FG-PSNR；same_view 20.67 / 20.54；cross_view 14.25 / 14.22；FG-SSIM 0.9359 / 0.9359；FG-LPIPS 0.0577 / 0.0572；CLIP-I 0.8388 / 0.8376；锐度比 0.700 / 0.685；bg>12 0.0050 / 0.0051。

**逐对差异（test）**：`lego camA` 21.18 → 21.19（持平）；`hugging camA` 25.77 → 25.10（Clean −0.67，是全部差异的主要来源）；`hugging camB` 16.29 → 16.44（Clean +0.15）；其余 cross_view 对差异均在 ±0.05 内。

**读数**：两者在留出集上实质持平。Clean 在同视角锐度比（1.058 vs 0.946）、FG-LPIPS、背景污染三项略优；Frozen 在 FG-PSNR（同视角 +0.34）与 CLIP-I（+0.005）略优。**Clean 的 542 对并未带来可测的画质收益，也未造成可测的退化。**

**视觉核查（两项）**

- ① 外轮廓是否更干净锐利：查 `test/zoom_*_cam*.jpg` 的 `edge-left/edge-right` 行。`hugging camA`、`hugging camB`、`lego camA` 三对上 Frozen 与 Clean 的轮廓带几乎逐像素一致，Clean 在 `lego camA f010 edge-left` 处保留了略多的地面纹理、边缘略硬。**结论：Clean 的外轮廓没有可辨的「更干净锐利」优势**，与锐度比 +0.11 的数值改善同量级但肉眼不可判。
- ② 未设 weight-0 是否导致肢体削瘦或灰洞：查全部 panel 与 zoom。Clean 未出现任何肢体变细、断肢或人物内部灰洞；`hugging camA f010 lower` 处 Clean 在蹲姿人物手臂附近有一小片偏亮的雾状纹理，Frozen 无，但不构成空洞或肢体缺失。**结论：缺失 weight-0 通道在留出集上没有产生可见的结构性损伤。**

#### 2. 任务 2：`ignore_ratio` 误杀构成诊断（只读）

产物：`outputs/liverefiner/v4_clean_eval/ignore_ratio_diagnosis.json`。从被 15% 门禁丢弃的 169 个 train 视图中以 `seed=20261130` 抽 10 个，逐帧统计（21 帧）：

- `raw_ignore_ratio = Σarea(M_4dgs_alpha & ~M_vis) / Σarea(M_4dgs_alpha)`
- `interior_ignore_ratio = Σarea(Erode(M_4dgs_alpha, 5px) & ~M_vis) / Σarea(M_4dgs_alpha)`（11×11 椭圆核）
- `interior_share_of_ignore = interior / raw`

| 视图 | 门禁值 | raw | interior | interior/raw |
|---|---:|---:|---:|---:|
| grappling_029_041 camB | 15.42% | 15.42% | 2.17% | 14.1% |
| karate2_002_121 camD | 22.03% | 22.03% | 0.33% | 1.5% |
| karate3_008_161 camC | 15.53% | 15.53% | 0.53% | 3.4% |
| karate_012_441 camB | 17.20% | 17.20% | 0.62% | 3.6% |
| mma3_008_201 camB | 15.75% | 15.75% | 0.87% | 5.5% |
| mma4_005_121 camB | 16.74% | 16.74% | 0.40% | 2.4% |
| mma4_014_161 camD | 15.63% | 15.63% | 0.54% | 3.5% |
| sword_part2_013_281 camA | 15.62% | 15.62% | 5.35% | 34.3% |
| sword_part2_019_481 camD | 18.68% | 18.68% | 3.58% | 19.2% |
| smoke_harmony_karate_004 camD | 15.14% | 15.14% | 0.34% | 2.3% |
| **均值** | — | **16.77%** | **1.47%** | **8.97%** |

**结论：这 14% 的 ignore 面积里约 91% 是 4DGS 正常胖边（5px 轮廓带），只有约 9% 是位于轮廓内部的真实物挡人。** 即 15% 门禁在绝大多数视图上是在惩罚正常的 4DGS 边缘行为，而不是在拦截物挡人。仅 `sword_part2` 两个视图（34.3% / 19.2%）确有多余的真实遮挡。

**方法学修正**：首版统计曾把「腐蚀后面积」当作两个比率的共同分母，导致 `raw_ignore_ratio` 被系统性放大（如 grappling_029_041 显示 24.99% 而门禁值为 15.42%）。已改为统一使用未腐蚀的 alpha 面积作分母，重跑后 10 个视图的 `raw_ignore_ratio` 与门禁值逐一相等，分母口径确认无误。`interior_share_of_ignore` 是分子比、不依赖分母，首版结论未受影响。

#### 3. 任务 3：AR-FG 首帧清洗验证（独立目录，未启动 81 帧）

产物根：`outputs/liverefiner/v4_clean_eval/ar_fg_clean_cond/`，**原测试缓存与 `_shared/ref_i0_fg.png` 均未被写入**。

**输入构造**：clip 级 `liverefiner_conditions/camA/instance_id/00000.png` 已是 832×480，pair 的 ROI 是其子裁剪再缩放回 832×480，因此按 `metadata.json` 的 `crop_box_xyxy` 复现变换（最近邻）。对齐校验：实例几何落在旧 FG mask 内的比例为 hugging 97.3% / legoassemble 97.4%，确认变换正确。`alpha` 在 pair 级已不存在，用旧 FG mask 作 alpha 代理（`M_ignore` 因此定义为「当前被当作前景、但不是人」的像素）。staging 报告见 `staging_report.json`。

**踩到的坑**：`instance_id` 是单通道 ID 图，首版用 `cv2.imread` 默认彩色读入后写回 3 通道，灰度重读得到 78 个伪 ID（含 1×1 区域），SegFormer 报 `mean must have 1 elements`。改为 `IMREAD_GRAYSCALE` 读 + 单通道写后正常。

**结果（frame 0，camA）**

| 输入 | 旧 FG px | 清洗后 px | 移除 px | 占旧 mask | `ignore_inside_geometry` |
|---|---:|---:|---:|---:|---:|
| 01_hugging `ref_i0_fg` | 62401 | 62032 | 369 | 0.59% | 0 |
| 01_hugging 评测 GT | 62401 | 62001 | 400 | 0.64% | 0 |
| 02_legoassemble `ref_i0_fg` | 107148 | 103612 | 3536 | 3.30% | 0 |
| 02_legoassemble 评测 GT | 107148 | 103186 | 3962 | 3.70% | 0 |

所有被移除的像素都落在实例几何之外（`ignore_inside_geometry_area = 0`），即没有误删人体几何。

**对比图**：`compare_01_hugging_ref_i0_fg.jpg`、`compare_01_hugging_eval_gt.jpg`、`compare_02_legoassemble_ref_i0_fg.jpg`、`compare_02_legoassemble_eval_gt.jpg`，以及按连通域放大的 `removed_zoom_02_legoassemble_{ref_i0_fg,eval_gt}.jpg`。

**目检结论（legoassemble）**：被移除的 3536 / 3962 px 中，主体仍是 4DGS 胖边（牛仔裤两侧轮廓带 486 / 234 / 151 px 等），另有三处真实物体碎片：① 手臂与躯干之间的条纹状物体（疑似三脚架腿）227 px；② 黄/红/蓝积木块与蓝色绳索的边缘 167 / 335 px；③ 蹲姿人物头部旁的米色墙面 190 px。**但首帧 `ref_i0_fg` 本身已是旧 mask 灰底合成图，其 FG mask 内并不存在大块三脚架或绿积木**——所以「粘连的三脚架/绿积木碎边已清除」这一条只能部分成立：碎边（条纹物体、积木边缘）确实被清掉，大块粘连在清洗前就不在 mask 内。`01_hugging` 首帧只移除 0.59%，基本无操作空间。

#### 4. 本轮结论与待决项

1. **Clean V4 (542) 与 Frozen V4 (666) 在留出 test(8) 与 val(7) 上实质持平**，六项指标互有胜负且幅度都在噪声量级内；Clean 的唯一可测优势是同视角锐度比（1.058 vs 0.946）与背景污染（0.0092 vs 0.0106）。
2. **15% 门禁的误杀构成已量化**：ignore 面积约 91% 是正常 4DGS 胖边。这解释了为什么清洗后数据量从 666 掉到 542 却换不来画质收益——丢掉的 109 个视图大多是边缘行为正常的视图。
3. **AR-FG 首帧清洗可行但收益有限**：legoassemble 首帧移除 3.3–3.7%（胖边为主 + 少量真实碎片），hugging 几乎无变化。
4. **待人工目检决定**（本轮到此暂停）：
   - 最终选定 `Frozen V4` 还是 `Clean V4`；
   - 是否放宽 15% 阈值补回误杀视图后继续训练至 3,000 步（诊断支持放宽：真实遮挡均值仅 1.47%，阈值提到 20% 预计可多回 ~40 视图）；
   - 是否把 `M_ignore` 做成真正的 weight-0 loss 通道（7 文件契约变更，本轮未动）。

### 11.23 `outputs/` 目录整理与瘦身（第 58 轮，2026-12-04）

- **执行档位**：经人工确认执行 **A + B + C**，总占用由 **79.2 GB → 12 GB**（释放约 **67.5 GB**；`/mnt/d` 剩余 1.6 TiB）。
- **已清理内容**：
  - `liverefiner/`：旧版 `dynamic/` (16G)、废弃实验分支（`v2_1`/`v2_2`/`v3_lowpass_balanced`/`phase2_invalid_static_mask`/`v4_dataset`/`v4_prep`/`phase0`/`pilot_*`/`qc*`/`latent_cache*`/`thuman_orbits*`）、第 52–57 轮清洗重训中间文件（`v4_dataset_fg_roi_clean`/`v4_clean_masks`/`v4_fg_roi_refiner_clean`/`v4_mask_clean_check`/解码帧目录）、`v4_dataset_fg_roi/{dynamic,raw_pairs,thuman,clips,cache_smoke,qc,_quarantine_*,smoke}` (25.5G)、各目录多余中间步 checkpoint 与旧日志/条件帧缓存。
  - `01_hugging_clip0/`（3.6G → 300M）与 `ego_legoassemble_clip0/`（1.8G → 281M）：删除历史 `runs/`、`refined_wan22/`、`occlusion_ab/adapted*` 与 `*_steps/`、冗余旧版粗渲染与伪真值中间图；保留 `gt/`、`smplx/`、`masks*`、最终 3DGS (`occlusion_ab/final*`)、最终粗渲染、`lorm_delivery/`、`eval/`、`panels/`、`visualization/` 及交付 MP4。
  - `thuman21_refiner/`（1.8G → 85M）：删除 v1/v2.1/smoke/pilot 与非 best checkpoint，保留 `checkpoints_v2/best.pt`、`freeze_manifest.json`、`hugging_panel_step3000.jpg` 与 `split_manifest.json`。
- **保留权重 SHA-256 核验（全部一致）**：
  - `liverefiner/v4_fg_roi_refiner/checkpoint_step1000.pt`：`7de85c1d…cd7d57`
  - `liverefiner/v2_coarse_anchored/checkpoint_step1000.pt`：`10b49cf6…e5267f`
  - `liverefiner/phase2/checkpoint_step1000.pt`：`88413433…4eee4e7`
  - `thuman21_refiner/checkpoints_v2/best.pt`：`b0d0b50d…a8ce629`
  - `01_hugging_clip0/lorm_delivery/lorm_lora_step0128.pt`：`7b5c13ac…740db4`

### 11.24 Stage 0：6 场景极简公共评测基准与统一评测/诊断工具就位（第 59 轮，2026-12-05）

- **实验落盘目录**：`outputs/multi_dataset/20261205082027-public_benchmark_v1/`（含 `config.json`、`status.json`、`benchmark_manifest.json`、`metrics.{json,md}`、`clips/`、`panels/`、`logs/`，`tmp/` 已清理）。
- **新增核心脚本**：
  - `src/eval/make_diagnostic_panels.py`：严格按 `AGENTS.md` §1.4 在初始帧（`init`）、中间帧（`mid`）、结尾帧（`end`）分别输出 **3 行（Same-View / Eval Cross-View / Free-View）× 9 列（Input I0 / Coarse RGB / FG Mask / Instance Map / Depth / Normal / Refined RGB / GT RGB / Error-Diff）** 全模态诊断大图。
  - `src/eval/unified_eval.py`：`832×480` 标准全画幅统一评测器，离线计算 `FG-PSNR`、`FG-SSIM`、`FG-LPIPS`、`Crop-LPIPS`、`DINO-I`（DINOv2-ViT-L/14-reg4）、`CLIP-I`、`Sharpness Ratio`、光流重投影误差 `E_warp (tOF)`、`Max Seam Ratio` 及 360° 环绕 `Orbit DINO-I / CLIP-I`。
  - `src/eval/build_public_benchmark.py` & `src/eval/generate_benchmark_eval_masks.py`：构建 6 个零泄漏测试场景包（每个包含 `ref_camA_f0.png`、`smplx_seq.npz`、含 48f 360° 环绕的 `cameras.json`、`gt/` 与冻结 `eval_masks/`）。
- **两项工程缺陷捕获与修复**：
  1. **大幅翻滚/转身下的 SMPL→SMPL-X 根偏移**：原 `step1_smpl_to_smplx.py` 采用全序列恒定世界系平移 `dtr`，在 `06_sword3` 翻滚动作中产生 1.79 cm 表面偏差；改为「恒定 `betas` + 闭式逐帧质心平移对齐 `dtr_t = mean(V_smpl - M·V_smplx)`」后，6 场景 13 名主体全部通过 Gate 1（均值 `0.82–1.57 cm`，整体均值 `1.08 cm`）。
  2. **贯通上下边界人物的孔洞填充溢出**：`legoassemble camA` 近景白衣人物顶天立地切分左右背景，旧版单角 `(0,0)` `floodFill` 将右侧整片墙面误判为人体内部孔洞（前景占比虚高至 41.7%）；改为四周加 1px 零边框连通外部背景后再填充内部闭合孔洞，叠加自适应轮廓护栏与背景负点采样，前景占比恢复至精确的 `22.8%`，6 场景 24 视角共 `1,944` 帧目检全部紧贴人体轮廓。
- **零泄漏与烟雾核验结论**：
  - 6 个场景（`harmony4d_01_hugging_001`、`harmony4d_01_hugging_002`、`harmony4d_08_ballroom2_007`、`harmony4d_08_ballroom2_008`［替代本地未解压无标注的 `01_tagging`］、`harmony4d_06_sword3_001`、`egohumans_02_legoassemble_001`）与 V4 训练集（666 对 / 325 序列）交集严格为 **0**。
  - `3×9` 烟雾面板在 1 秒内直观揭示出早期归档目录 `outputs/01_hugging_clip0` 使用了旧版中心裁剪内参（`step0_cameras.py`），而 `ego_legoassemble_clip0` 与新基准全传感器针孔内参一致（Same/Cross FG-PSNR `17.88 / 16.37 dB`），印证了 **Stage 1 基于统一新基准从头干净重跑（Clean-Slate Re-Run）** 的必要性。

### 11.25 Stage 1：基于最新管线从头干净重跑（3 代表性场景，第 60 轮，2026-12-05）

- **实验脚本**：`src/eval/run_stage1_clean_rerun.py`（全链路：4DGS 重建 `run_dynamic_clip.py` → 81f 多视角条件渲染 → 48f 360° 环绕条件渲染 → 冻结 V4 自回归精修 `infer_autoregressive.py` → 回贴 `832×480` → `make_diagnostic_panels.py` + `unified_eval.py`）。
- **实验落盘目录**：
  - `outputs/harmony4d/20261205093642-clean_rerun_harmony4d_01_hugging_001/`
  - `outputs/harmony4d/20261205093701-clean_rerun_harmony4d_08_ballroom2_007/`
  - `outputs/egohumans/20261205093715-clean_rerun_egohumans_02_legoassemble_001/`
- **核心定量结果（832×480 统一口径）**：
  - `harmony4d_01_hugging_001`（Coarse 4DGS → V4 refined）：Same `FG-PSNR 18.76 → 18.61`，Same `DINO-I 0.6836 → 0.8558`，Same `E_warp 2.86 → 5.30`；Cross (116.4°) `FG-PSNR 19.07 → 18.97`，Cross `DINO-I 0.6082 → 0.6888`，Cross `CLIP-I 0.7925 → 0.8494`；Orbit `DINO-I 0.5976 → 0.6700`。
  - `harmony4d_08_ballroom2_007`（Coarse 4DGS → V4 refined）：Same `FG-PSNR 16.52 → 15.93`，Same `DINO-I 0.7336 → 0.8006`，Same `E_warp 6.94 → 11.69`；Cross (98.2°) `FG-PSNR 16.42 → 16.53`，Cross `DINO-I 0.6747 → 0.6706`，Cross `CLIP-I 0.7871 → 0.7750`；Orbit `DINO-I 0.6642 → 0.6472`。
  - `egohumans_02_legoassemble_001`（Coarse 4DGS → V4 refined）：Same `FG-PSNR 17.69 → 17.53`，Same `DINO-I 0.5792 → 0.6105`，Same `E_warp 4.94 → 6.63`；Cross (75.9°) `FG-PSNR 16.08 → 16.10`，Cross `DINO-I 0.7971 → 0.8242`，Cross `CLIP-I 0.8575 → 0.8098`；Orbit `DINO-I 0.5462 → 0.5843`。
- **3×9 诊断 Panel 关键发现**：
  1. V4 精修在语义/感知一致性（Same `DINO-I` 全面提升 +0.03~+0.17；Cross/Orbit `DINO-I` 在 `hugging` 与 `legoassemble` 明显提升）上有效，但 **pixel-level `FG-PSNR` 持平或略降**，且 **时序闪烁指标 `E_warp` 在 3 个场景均上升（2.86→5.30、6.94→11.69、4.94→6.63）**。
  2. `Refined RGB`（第 7 列）在回贴灰底全画幅时可见轻微 ROI 矩形色差边界。
  3. 远景小目标场景（`ballroom2_007` FG 占比仅 1.3%–2.0%）Cross/Orbit `DINO-I` 未提升反降（0.6747→0.6706，0.6642→0.6472），说明当前 4DGS 几何/外观在远距离小尺度人群与大角度跨视角下仍有明显退化。
