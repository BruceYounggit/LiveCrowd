# LiveCrowd · Agent 协作与实验规范（AGENTS.md）

本文件是 LiveCrowd 项目的**强制执行规范**。任何新会话或自动化任务开始前，必须先阅读本文件与 `progress.md`（唯一进度真相源，不另开零散进度文档）。

---

## 1. `outputs/` 存储与命名规范

### 1.1 目录层级与命名格式（强制）
所有**新实验产物**必须写入 `outputs/`，按**方法 / 数据集（作用域）**分目录，并以 **14 位时间戳 + 简短实验名** 命名：

```text
outputs/
├── <method>/
│   ├── <dataset>/
│   │   └── <YYYYMMDDHHMMSS>-<exp_name>/
│   └── ...
└── ...
```

- **`<method>` 标准枚举**（统一小写）：
  - `livecrowd`：本方法（包含 4DGS 粗重建 + LiveRefiner 精修全链路及消融）
  - `lhmpp`：LHM++ 单图 4DGS 基线
  - `crowdgaussian`：CrowdGaussian (CVPR 2026) 对比方法
  - 其他对比方法统一使用小写方法名（如 `baseline_<name>` 或论文简称）
- **`<dataset>` 标准枚举**（统一小写）：
  - `harmony4d`：仅针对 Harmony4D 的渲染、推理、评测或基线对比
  - `egohumans`：仅针对 EgoHumans 的实验
  - `thuman21`：仅针对 THuman2.1 的实验
  - `huge100k`：仅针对 HuGe100K 的实验
  - `multi_dataset`：跨数据集联合训练、多场景统一评测、通用权重与消融
- **`<YYYYMMDDHHMMSS>`**：精确到秒的 14 位数字（例如 `20261204141600`），避免同名覆盖并天然按时间排序。
- **`<exp_name>`**：简短、表意清晰的小写英文与下划线（如 `v4_crossview_eval`、`01_hugging_001`、`ar_81f_ablation`）；**禁止空格与中文**。
- **示例**：
  - `outputs/livecrowd/harmony4d/20261204150000-v4_01_hugging_001/`
  - `outputs/crowdgaussian/egohumans/20261204153000-02_legoassemble_001/`
  - `outputs/livecrowd/multi_dataset/20261204160000-liverefiner_v5_train/`

### 1.2 单个实验目录的标准结构
每个 `<YYYYMMDDHHMMSS>-<exp_name>/` 目录应自包含，禁止把日志、图、临时帧散落在 `outputs/` 根目录或旧目录中：

```text
<YYYYMMDDHHMMSS>-<exp_name>/
├── config.json          # 必填：完整参数、命令、seed、输入数据与权重路径（含 SHA-256）
├── status.json          # 必填：running / done / failed、起止时间、GPU、耗时、失败原因
├── metrics.json         # 有评测必出：结构化定量结果
├── metrics.md           # 有评测必出：可读对比表
├── panels/              # 必填：按 1.4 标准在初/中/末三时刻分别输出三视角多模态诊断 panel
├── videos/              # 可选：成品对比 MP4（须经 ffprobe 核验 h264/帧数）
├── checkpoints/         # 仅训练：只保留 best.pt / final.pt 与必要节点；选定后清理多余中间步
├── logs/                # 运行日志（不散落到仓库根目录或 outputs/ 顶层）
└── tmp/                 # 临时中间帧/缓存；实验收尾确认无用后主动清理
```

### 1.3 历史存量目录处理
- 既有存量目录（`outputs/liverefiner/`、`outputs/01_hugging_clip0/`、`outputs/ego_legoassemble_clip0/`、`outputs/thuman21_refiner/`、`outputs/thuman21_audit/`）仅作**只读归档与复用数据源**。
- **新实验一律按 1.1 新规范落盘，禁止继续往旧目录里追加新实验或散落文件**。

### 1.4 标准诊断 Panel 规范（强制永久遵守）
每次针对单个场景运行完整管线或消融/诊断实验时，`panels/` 下必须分别针对**初始帧（`init`，如 $t=0$）、中间帧（`mid`，如 $t=\lfloor T/2\rfloor$）、结尾帧（`end`，如 $t=T-1$）**各输出一张全模态诊断大图（如 `panel_t000_init.jpg`、`panel_t040_mid.jpg`、`panel_t080_end.jpg`）：

- **行布局（固定 3 行 = 3 类视角）**：
  1. **Row 1 — 同视角（`Same-View`，Cam A）**
  2. **Row 2 — 评测视角（`Eval Cross-View`，Cam B 等留出跨视角）**
  3. **Row 3 — 自由视角（`Free-View / Orbit`，Cam C 虚拟环绕视角）**
- **列布局（多模态输入/中间态/结果齐全，左→右依次排列并带清晰表头）**：
  1. **`Input I0`**：序列唯一视觉输入（Cam A 首帧原图，标注当前行视角夹角）
  2. **`Coarse RGB`**：4DGS 粗渲染 RGB
  3. **`FG Mask`**：前景掩码 / 不透明度 $\alpha$
  4. **`Instance Map`**：逐人彩色实例 ID 图（检查多人遮挡归属与边界）
  5. **`Depth`**：米制深度伪彩图
  6. **`Normal`**：表面法线图
  7. **`Refined RGB`**：扩散精修后最终 RGB（仅跑粗渲染阶段时标 `N/A`）
  8. **`GT RGB`**：目标视角真实帧（Row 3 自由视角无真值时标 `No GT (Free-View)`）
  9. **`Error / Diff`**：Row 1–2 显示与 GT 的误差热力图 $|I_{\text{pred}} - I_{\text{GT}}|$，Row 3 自由视角显示精修残差图 $|I_{\text{refined}} - I_{\text{coarse}}|$

---

## 2. 数据、评测与防泄漏规范

### 2.1 公共评测契约与 Baseline 公平性
- **公共测试输入极简化**（所有方法与对比 Baseline 统一遵守）：
  - 推理期允许读取的唯一视觉输入为 **Cam A 首帧 `I0`**，外加目标 **SMPL-X 动作序列**与**相机内外参**。
  - 评测用前景 mask 仅在**最终算分阶段**使用，任何方法在推理时不得读取目标视角的 GT 图像或 GT mask。
- **解耦公共数据与方法内部预处理**：
  - ROI 紧裁、灰底合成、特殊条件渲染属于特定方法的内部模块，**不得强加给对比 Baseline**。
  - 所有方法最终须在**统一画幅/统一坐标与同一评测 mask 口径**下对比指标。
- **避免过度数据工程**：
  - 禁止为单个测试场景叠加多层定制 mask 或特例补丁；任何数据清洗/格式改动必须先在最小验证集上证实端到端指标收益，再决定是否扩量。

### 2.2 永久隔离红线（严禁泄漏）
以下数据**永久仅用于评测**，严禁进入任何训练集、微调缓存或超参过拟合：
- **Harmony4D**：`01_hugging`（train+test）、`08_ballroom2`（train+test）、`06_sword3`（test）
- **EgoHumans**：`01_tagging`、`02_legoassemble`
- **THuman2.1**：Refiner v2 的 10 个 val 主体（含 `0000`，详见 `outputs/thuman21_refiner/split_manifest.json`）
- 跨视角推理严禁读取 Cam B/C/D 的任何 GT 帧；GT 仅用于解码后定量评测与 review panel。

---

## 3. 冻结资产与安全红线

### 3.1 禁止覆盖或删除的冻结资产
除非用户明确书面授权，严禁修改、覆盖或删除以下路径：
- `outputs/liverefiner/v4_fg_roi_refiner/checkpoint_step1000.pt` 及 `freeze_manifest.json`
- `outputs/liverefiner/v2_coarse_anchored/checkpoint_step1000.pt`
- `outputs/liverefiner/phase2/checkpoint_step1000.pt`
- `outputs/liverefiner/phase3/gate/`、`gate_v2/`、`gate_v2_1/`、`gate_v2_2/`、`gate_v3/`
- `outputs/thuman21_refiner/checkpoints_v2/best.pt` 及 `freeze_manifest.json`
- `outputs/01_hugging_clip0/lorm_delivery/lorm_lora_step0128.pt`
- `src/baseline/`

### 3.2 审批与资源红线
- **磁盘空间**：`/mnt/d` 可用空间 `< 150 GB` 时立即暂停大文件写入并报告。
- **禁止重复下载**：本地已缓存模型与数据集见 `progress.md` §4.1；新增或替换外部权重须先登记 `progress.md` §4，脚本只通过配置/参数引用，不硬编码散落路径。
- **先确认后执行**：启动大规模训练、新增外部数据下载、冻结新推理契约、或执行大范围删除前，须先征求人工确认。

---

## 4. 环境与工程运行约定

- **GPU 调度**：8 × RTX 6000 Ada；所有 GPU 命令必须显式指定空闲卡 `CUDA_VISIBLE_DEVICES=<id>`。
- **多环境解耦**：`lhmpp` / `sam2` / `depthsplat_ff` 等 conda 环境严格隔离，跨环境仅通过磁盘文件交互，避免在已有环境里盲目升级 PyTorch/diffusers。
- **网络代理**：非交互 shell 不加载 `.bashrc`；需要联网的命令必须显式传入 `http_proxy=http://172.31.227.211:10808 https_proxy=http://172.31.227.211:10808`。
- **视频编码**：系统 `ffmpeg` 无 `libx264`，统一使用 `imageio_ffmpeg` 自带二进制。
- **光栅化与 CUDA**：几何光栅化用 Open3D Embree；`gsplat` 涉及 JIT 编译时注意匹配 `CUDA_HOME`（CUDA 12.1/12.4）与 `TORCH_CUDA_ARCH_LIST=8.9`。
- **Wan VAE 导入**：必须设置 `PYTHONPATH=third_party/videox_fun`，先调用 `load_transformer_class()` 注入 stub，再导入 `AutoencoderKLWan3_8`。

---

## 5. 记录与交付标准

- **事实驱动**：每个实验与门禁只记录客观事实（精确数值、产物路径、是否通过、已知局限），不写「看起来不错」等主观空话。
- **失败也留痕**：失败步骤同样在对应实验目录保留 `status.json` 与错误摘要；未产出可视化 panel 的实验不得标记完成。
- **同步台账**：每轮实验或重要决策完成后，同步更新 `progress.md` 的对应小节、第 8 节看板与第 10 节变更日志。

---

## 6. 论文撰写（`paper_out/`）与实验指导（`guidance/`）规范

### 6.1 论文目录与 LaTeX 规范（强制）
所有论文相关文件统一存放在仓库根目录的 `paper_out/` 下，采用 **LaTeX** 格式，严禁将 `.tex` / `.bib` / 论文图散落到仓库根目录或 `outputs/`：

```text
paper_out/
├── main.tex             # 主入口（匹配目标顶会模板，如 CVPR/ICCV/SIGGRAPH/NeurIPS）
├── refs.bib             # 经核验的 BibTeX 文献库（仅收录核实过的真实论文）
├── sections/            # 分章正文（01_intro.tex, 02_related.tex, 03_method.tex, 04_exp.tex, ...）
├── figures/             # 论文矢量图/高清图（PDF/PNG/SVG，源自已验证实验结果）
├── tables/              # 独立 LaTeX 表格文件（主表、消融表、效率表）
└── build/               # 编译中间产物与输出 PDF（.aux/.log/.bbl/main.pdf）
```

- **数据溯源**：论文正文、表格与图注中的每一个指标必须直接对应 `outputs/` 下已校验的 `metrics.json` 或 `progress.md` 实测记录，禁止编造数值或用简化 smoke 结果冒充完整实验；尚未完成的实验格使用占位符（如 `--` 或 `\emptycell`）。
- **引用核验**：`refs.bib` 中每条文献必须核对真实作者、年份与会议/期刊来源，不编造引用。

### 6.2 实验指导文档（`guidance/`）
- 所有实验规划、创新点设计、Baseline 矩阵与分阶段执行手册统一以 Markdown 格式存放在 `guidance/` 下。
- 指导文档中的计划与预期为**待验证假设**，经用户确认后按阶段逐一执行，并把实测结论回写至 `progress.md` 与 `outputs/`。
