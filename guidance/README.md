# LiveCrowd · 论文实验指导总览（`guidance/`，面向 2027 顶会投稿）

本目录存放 **LiveCrowd** 面向 **2027 年顶会投稿**（CVPR 2027 / ICCV 2027 / SIGGRAPH 2027 / NeurIPS 2027）的研究定位、**全 2026 顶会对比方法矩阵**、重新出发的端到端诊断重跑方案与分阶段执行手册。

所有文档严格遵守 [AGENTS.md](../AGENTS.md) 强制规范：
- 新实验统一落盘至 `outputs/<dataset>/<YYYYMMDDHHMMSS>-<exp_name>/`；
- 每个实验场景强制在**初始帧、中间帧、结尾帧**分别输出 **3 行（同视角 / 评测视角 / 自由视角）× 9 列（输入图 / 粗渲染 RGB / Mask / Instance / Depth / Normal / 精修 RGB / GT / 误差残差图）** 标准诊断 Panel；
- 论文 LaTeX 源码统一写在 `paper_out/`。

---

## 1. 文档索引

| 文件 | 作用 | 核心内容 |
|---|---|---|
| [01_paper_positioning_and_innovations.md](01_paper_positioning_and_innovations.md) | 论文定位与创新点（对标 2026 SOTA） | 面向 2027 审稿视角重构定位；剥离 CrowdGaussian (CVPR'26) 已有静态部分，确立 4 项 4D 动态交互人群核心贡献 + Text-to-4D 零重训扩展论证 |
| [02_benchmark_and_baselines.md](02_benchmark_and_baselines.md) | 极简公共评测契约与 **2026 顶会对比矩阵** | 统一全画幅极简输入契约；Harmony4D + EgoHumans 6 零泄漏场景；**全面升级为 2026 顶会对比阵容（CrowdGaussian CVPR'26、FastAvatar ICLR'26 / DiGS-Avatar ECCV'26、GSFixer ICML'26、DanceTogether ICLR'26、MultiAnimate CVPR'26、LHM++ 2026）** |
| [03_method_upgrades_and_execution_plan.md](03_method_upgrades_and_execution_plan.md) | **全新出发重跑诊断**与分阶段执行手册 | 放下历史包袱：**先用当前最新 Pipeline 代码完整重跑并输出初/中/末三时刻 `3×9` 全模态诊断 Panel，看清真实问题后再针对性迭代方法**；附消融矩阵、空表模板与 Stage 0–5 手册 |

---

## 2. 全局执行路线图（Clean-Slate 重新出发）

```text
Stage 0: 冻结 6 场景极简公共评测包 + 统一全画幅评测器 + 标准 3×9 初/中/末 Panel 生成器
   │
Stage 1: 基于当前最新 Pipeline 代码端到端全新重跑（Clean-Slate Re-Run）
   │     └── 产出初/中/末三时刻 3×9 全模态诊断 Panel + 视频 + 定量表，基于一手画面定位当前真实问题
   │
Stage 2: 复现与评测 2026 顶会对比方法主表
   │     ├── 2A: 闭环核验 CrowdGaussian (CVPR'26, /mnt/d/yunfei/dygsa/DCR/crowdgaussian + 统一 rel-LBS)
   │     └── 2B: 跑通 LHM++ (2026) / FastAvatar (ICLR'26) / GSFixer (ICML'26) / DanceTogether (ICLR'26) / MultiAnimate (CVPR'26)
   │
Stage 3: 针对 Stage 1 实测暴露的具体问题进行靶向方法改进与验证（不预设历史包袱，看图看表下刀）
   │
Stage 4: 系统消融实验、360° 自由视角展示与 Text-to-4D 零重训应用 Demo（预训练 MDM/InterGen 编译动作）
   │
Stage 5: 汇总 `outputs/` 实测 JSON → 撰写 `paper_out/` 2027 顶会 LaTeX 论文初稿
```

---

## 3. 执行前需你确认的事项

1. **Stage 0 & Stage 1 先行范围**：
   - 先搭建好统一的 `3×9` 初/中/末 Panel 生成工具与极简公共评测包，优先在代表性双人场景（`Harmony4D 01_hugging/001`、`08_ballroom2/007`）与三人场景（`EgoHumans 02_legoassemble/001`）用当前最新代码跑出全新一轮端到端结果与诊断图，再扩到全部 6 场景。
2. **2026 顶会对比方法选型确认（详见 `02_benchmark_and_baselines.md` §3）**：
   - 已将原先偏旧的 2025 方法（IDOL CVPR'25、Multi-HumanVid ICCV'25）替换为开源可复现的 **2026 顶会方法**：
     - 单图可动画 3DGS 类：**LHM++**（2026 开源）+ **FastAvatar (ICLR 2026)**（备选 **DiGS-Avatar, ECCV 2026**）；
     - 单图静态人群 3DGS 类：**CrowdGaussian (CVPR 2026)**（本地复现核验补全 + 公平 `rel-LBS` 驱动）；
     - 视频扩散 3DGS 增强类：**GSFixer (ICML 2026)**（参考图引导视频扩散修复 3DGS 新视角，极佳的 2026 混合范式对手）；
     - 多人姿态/交互视频生成类：**DanceTogether (ICLR 2026)** + **MultiAnimate (CVPR 2026)**（备选 `UniAnimate-DiT` / `Wan2.2-Control`）。
3. 确认无误后，我们直接从 **Stage 0 + Stage 1（最新管线全新重跑 + 输出初/中/末三时刻 `3×9` 诊断 Panel）** 启动。
