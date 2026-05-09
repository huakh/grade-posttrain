---
name: HUGSIM PostTrain Project Setup
overview: Define the new post-training project folder structure (what to symlink, copy, or create fresh from the existing HUGSIM project), and decompose the v2.4 plan into 6 detailed phase-specific plan files.
todos:
  - id: master-plan
    content: 创建主计划和新项目文件夹结构指南（本文件）
    status: completed
  - id: phase0-plan
    content: 创建 Phase 0 细化计划：数据审计 + Cache + Split
    status: completed
  - id: phase1-plan
    content: 创建 Phase 1 细化计划：G-revised baseline
    status: completed
  - id: phase2-plan
    content: 创建 Phase 2 细化计划：Replay-SFT (A)
    status: completed
  - id: phase3-plan
    content: 创建 Phase 3 细化计划：MPA-lite 主创新
    status: completed
  - id: phase4-plan
    content: 创建 Phase 4 细化计划：Gate 决策 + E-lite/C-lite
    status: completed
  - id: phase5-plan
    content: 创建 Phase 5 细化计划：评测 + VAD + Ablation + 论文
    status: completed
isProject: false
---

# HUGSIM 后训练项目拆分与新文件夹创建方案

> **最近更新**: 2026-04-20。本文档反映项目文件夹的**实际当前状态**，而非初始规划。

## 一、新项目文件夹总体设计

项目位于 `/home/huakanghui/code/HUGSIM_PostTrain/`，与 HUGSIM 平级。

**核心原则**：
- 仿真输出数据（outputs）和 3DGS 场景资产（assets）体积极大，保留符号链接引用
- 运行时代码和依赖库已从 HUGSIM **完整复制**到 `links/`，修改不会影响源项目
- 需要结构性改动的文件复制到 `modified_src/`
- 后训练专属代码全部在 `posttrain/`、`scripts/` 中新建

---

## 二、从 HUGSIM 项目带到新文件夹的内容（实际状态）

### 2.1 符号链接（只读引用，修改会影响 HUGSIM 源项目）

仅以下 2 项保留为符号链接：

| 链接路径 | 指向 | 原因 |
|---------|------|------|
| `links/outputs` | `/home/huakanghui/code/HUGSIM/outputs` | 仿真输出数据 ~7030 回合（uniad 2346 + vad 2338 + ltf 2348），体积极大，只读使用 |
| `links/assets` | `/home/huakanghui/code/HUGSIM/assets` | 3DGS 场景资产（scene.ply, ground.ply 等），replay 时只读加载 |

⚠️ **警告**：通过这两个链接修改文件会直接改动 HUGSIM 源项目。

### 2.2 已完整复制的目录（独立副本，修改安全）

以下 10 个目录最初是符号链接，现已从 HUGSIM 完整复制为独立副本（2026-04-20），修改不会影响源项目：

| 目录 | 来源 | 大小 | 内容说明 |
|------|------|------|---------|
| `links/sim/` | `HUGSIM/sim/` | 2.3M | hugsim_env Gym 环境、score_calculator、sim_utils、agent_controller、plan.py、launch_ad、ilqr/ |
| `links/gaussian_renderer/` | `HUGSIM/gaussian_renderer/` | 257K | 3DGS 渲染（replay 需要） |
| `links/scene/` | `HUGSIM/scene/` | 1.4M | GaussianModel、ObjModel、GroundModel、Scene、dataset_readers |
| `links/utils/` | `HUGSIM/utils/` | 4.1M | dataset.py、dynamic_utils 等 |
| `links/eval_render/` | `HUGSIM/eval_render/` | 259K | 场景导出/转换工具 |
| `links/configs_sim/` | `HUGSIM/configs/sim/` | 6.0K | kinematic.yaml、nuscenes_base.yaml、nuscenes_camera.yaml 等仿真配置 |
| `links/data/` | `HUGSIM/data/` | 897M | nuScenes 数据集元数据、地图、预训练权重 |
| `links/hugsim_deps/` | `HUGSIM/hugsim_deps/` | 3.7G | gsplat, trajdata, nuscenes-devkit 等编译好的扩展 |
| `links/submodules/` | `HUGSIM/submodules/` | 8.8M | Pplan (SplinePlanner) 等 |
| `links/ad_clients/` | `HUGSIM/ad_clients/` | 12G | UniAD_SIM、VAD_SIM 等 AD 客户端完整代码与权重 |

### 2.3 复制到 `modified_src/` 并修改（需要结构性改动）

以下文件已从 HUGSIM 复制到 `modified_src/`，用于后训练专属的结构性改动：

| 文件 | 来源 | 当前状态 | 改动目的 |
|------|------|---------|---------|
| `modified_src/closed_loop_runner.py` | `HUGSIM/closed_loop.py` | ✅ 已复制 | 重构为 HugsimCloseloopRunner 类 |
| `modified_src/adversarial/plan_adversarial.py` | `HUGSIM/workdir/adversarial_impl/plan_adversarial.py` | ✅ 已复制 | NPC 规划器（添加 NPC action log） |
| `modified_src/adversarial/safety_shield.py` | `HUGSIM/workdir/adversarial_impl/safety_shield.py` | ✅ 已复制 | GlobalSafetyShield（NPC 侧，暴露 NPC 修正轨迹日志） |
| `modified_src/adversarial/hard_constraint_guard.py` | `HUGSIM/workdir/adversarial_impl/hard_constraint_guard.py` | ✅ 已复制 | GlobalHardConstraintGuard（NPC 侧，暴露 NPC guard 日志） |
| `modified_src/adversarial/optimized_adversarial_controller.py` | `HUGSIM/workdir/adversarial_impl/optimized_adversarial_controller.py` | ✅ 已复制 | 对抗控制器配套修改 |
| `modified_src/ad_hooks/uniad_e2e_hooked.py` | `HUGSIM/ad_clients/UniAD_SIM/tools/closeloop/e2e.py` | ✅ 已复制 | Phase 3 插入 MPA-lite hook |
| `modified_src/ad_hooks/planning_head_ref.py` | `HUGSIM/ad_clients/UniAD_SIM/.../planning_head.py` | ✅ 已复制 | planning_head 参考（finetune 接口对齐） |

### 2.4 完全新建（后训练专属代码）

详见下方第三节文件夹结构。

---

## 三、新项目文件夹结构（实际当前状态）

图例：✅ = 文件已存在 | 📁 = 目录已创建但内容待实现 | 🔗 = 符号链接 | 📦 = 已复制的完整副本

```
HUGSIM_PostTrain/
├── README.md                               ✅ 已存在
├── pyproject.toml                          ✅ 已存在，项目依赖管理
├── setup_env.sh                            ✅ 已存在，环境初始化脚本
│
├── links/                                  # HUGSIM 引用目录
│   ├── sim/                    📦 完整副本 (2.3M)   — hugsim_env、score_calculator 等
│   ├── gaussian_renderer/      📦 完整副本 (257K)   — 3DGS 渲染
│   ├── scene/                  📦 完整副本 (1.4M)   — GaussianModel、Scene 等
│   ├── utils/                  📦 完整副本 (4.1M)   — dataset.py、dynamic_utils
│   ├── eval_render/            📦 完整副本 (259K)   — 场景导出工具
│   ├── configs_sim/            📦 完整副本 (6.0K)   — 仿真 YAML 配置
│   ├── data/                   📦 完整副本 (897M)   — nuScenes 元数据与权重
│   ├── hugsim_deps/            📦 完整副本 (3.7G)   — 编译好的依赖扩展
│   ├── submodules/             📦 完整副本 (8.8M)   — Pplan 等
│   ├── ad_clients/             📦 完整副本 (12G)    — UniAD_SIM、VAD_SIM 完整代码与权重
│   ├── outputs                 🔗 符号链接 → HUGSIM/outputs  （仿真输出数据，只读）
│   └── assets                  🔗 符号链接 → HUGSIM/assets   （3DGS 场景资产，只读）
│
├── modified_src/                           # 从 HUGSIM 复制并修改的文件
│   ├── __init__.py                         ✅
│   ├── closed_loop_runner.py               ✅ 重构后的 HugsimCloseloopRunner
│   ├── adversarial/                        ✅ adversarial_impl 子集（**全部控制 NPC，非 ego**）
│   │   ├── __init__.py                     ✅
│   │   ├── plan_adversarial.py             ✅ NPC 规划器
│   │   ├── safety_shield.py               ✅ GlobalSafetyShield（NPC 侧）
│   │   ├── hard_constraint_guard.py        ✅ GlobalHardConstraintGuard（NPC 侧）
│   │   └── optimized_adversarial_controller.py  ✅ NPC 对抗控制器
│   └── ad_hooks/                           ✅ AD 客户端修改
│       ├── __init__.py                     ✅
│       ├── uniad_e2e_hooked.py             ✅ e2e.py + MPA-lite hook
│       └── planning_head_ref.py            ✅ planning_head 参考
│
├── configs/                                📁 后训练专属配置（目录已创建，YAML 待编写）
│   ├── (待创建) base.yaml                  # 公共路径、硬件、wandb
│   ├── (待创建) phase0.yaml
│   ├── (待创建) phase1_g_revised.yaml
│   ├── (待创建) phase2_replay_sft.yaml
│   ├── (待创建) phase3_mpa_lite.yaml
│   ├── (待创建) phase4_elite.yaml
│   └── (待创建) phase4_clite.yaml
│
├── scripts/                                # 可执行脚本
│   ├── setup_links.sh                      ✅ 创建符号链接的脚本
│   ├── phase0_pre/                         📁 目录已创建
│   │   └── (待创建) runtime_dump.py        # ~180 行：120 回合 raw plan dump
│   ├── phase0_a/                           📁 目录已创建
│   │   └── (待创建) audit.py               # ~280 行：全量 7030 回合审计
│   ├── phase0_bc/                          📁 目录已创建
│   │   ├── (待创建) build_cache.py         # Cache 构建
│   │   └── (待创建) build_split.py         # Scene-based split
│   ├── phase1/                             📁 目录已创建
│   │   └── (待创建) weighted_sft.py        # ~250 行：G-revised trainer
│   ├── phase2/                             📁 目录已创建
│   │   ├── (待创建) replay_expert.py       # ~400 行：批量 replay
│   │   └── (待创建) finetune_A.py          # ~200 行：UniAD planning head 微调
│   ├── phase3/                             📁 目录已创建
│   │   ├── (待创建) throughput_benchmark.py # ~120 行：Phase 3-A
│   │   └── (待创建) run_scoring.py         # 候选打分管理
│   ├── phase4/                             📁 目录已创建
│   │   ├── (待创建) build_replay_buffer.py # ~200 行：E-lite buffer
│   │   └── (待创建) gate_decision.py       # Gate 判定脚本
│   └── eval/                               📁 目录已创建
│       ├── (待创建) evaluate_all.py        # 统一评测入口
│       └── (待创建) generate_tables.py     # 主表/分组表生成
│
├── posttrain/                              # 核心 Python 包（仅 __init__.py 存在，实现待编写）
│   ├── __init__.py                         ✅
│   ├── data/
│   │   ├── __init__.py                     ✅
│   │   ├── (待创建) episode_loader.py      # 读 data.pkl/infos.pkl/eval.json
│   │   ├── (待创建) cache_builder.py       # Phase 0-B cache schema
│   │   ├── (待创建) split_manager.py       # scene-based split 强制
│   │   ├── (待创建) replay_dataset.py      # NuScenesE2EDataset 兼容 dataset
│   │   └── (待创建) video_decoder.py       # on-the-fly 视频解码
│   ├── baseline_G/
│   │   ├── __init__.py                     ✅
│   │   ├── (待创建) label_selector.py      # 安全标签三来源选择
│   │   └── (待创建) trainer.py             # Risk-weighted BC
│   ├── replay_sft_A/
│   │   ├── __init__.py                     ✅
│   │   ├── (待创建) teacher_pool.py        # adversarial_survival / cross_model_best / ego_shield_corrected / pre_collision_best / disk_recover_success teacher 管理
│   │   ├── (待创建) adaptive_fill.py       # 自适应补齐 (4-bucket)
│   │   ├── (待创建) sampler.py             # WeightedRandomSampler
│   │   └── (待创建) trainer.py             # SmoothL1 + control aux + collision-aware
│   ├── mpa_lite/
│   │   ├── __init__.py                     ✅
│   │   ├── (待创建) candidate_generator.py # ~220 行：结构化 + adapter + retrieval
│   │   ├── (待创建) memory_bank.py         # ~200 行：FAISS IVF-PQ
│   │   ├── (待创建) adapter.py             # ~180 行：2-layer transformer
│   │   ├── (待创建) risk_head.py           # ~150 行：3-layer MLP
│   │   ├── (待创建) two_stage_selector.py  # ~100 行：filter + rank + fallback
│   │   ├── (待创建) trainer.py             # ~400 行
│   │   ├── (待创建) theta_calibrator.py    # val split ROC → theta_col
│   │   └── (待创建) inference_hook.py      # ~150 行：e2e.py hook
│   ├── hydra_lite/                         # C-lite (gate 触发时)
│   │   ├── __init__.py                     ✅
│   │   ├── (待创建) anchor_builder.py      # k-means K=256
│   │   ├── (待创建) scorer.py              # 高风险帧子集打分
│   │   ├── (待创建) hydra_planning_head.py # 5 并行 MLP head
│   │   └── (待创建) trainer.py
│   ├── offline_rl_E/                       # E-lite (Phase 4 默认)
│   │   ├── __init__.py                     ✅
│   │   ├── (待创建) replay_buffer.py       # (s,a,r,s',done) 构建
│   │   ├── (待创建) reward.py              # 离线 fit() normalize + clip ±10
│   │   ├── (待创建) iql_trainer.py         # ~350 行：基于 CORL
│   │   └── (待创建) inference_hook.py      # residual action hook
│   └── eval/
│       ├── __init__.py                     ✅
│       ├── (待创建) protocol.py            # 统一评测：4 档 adv_level 分组
│       ├── (待创建) metrics.py             # PDMS/collision/hdscore/rc 聚合
│       └── (待创建) report_generator.py    # CSV + summary.md
│
├── plans/                                  ✅ 计划文件（8 个 .plan.md）
│
├── audit/                                  📁 Phase 0 输出目录（空，运行后自动生成）
│
├── cache/                                  📁 Phase 0-B 输出（空，运行后自动生成）
│
├── teacher_pool/                           📁 Phase 2 产出（空，运行后自动生成）
│
└── results/                                📁 评测输出（空，运行后自动生成）
```

---

## 四、环境设置策略

新项目不需要重新安装 HUGSIM 的全部依赖。策略：

1. **复用 HUGSIM 的 pixi 环境**：`setup_env.sh` 激活 HUGSIM pixi 环境
2. **Python path 注入**：在 `pyproject.toml` 或启动脚本中把 `links/` 目录加入 `PYTHONPATH`，使得 `import sim`, `import scene`, `import gaussian_renderer` 等可用（现在指向的是 links/ 下的本地副本而非 HUGSIM 源码）
3. **新增依赖**（pip 安装到同一环境）：`wandb`, `faiss-cpu` (或 `faiss-gpu`), `pyarrow`, `decord`

---

## 五、计划阶段拆分

原 v2.4 计划已拆分为 6 个独立计划文件，保存在 `plans/` 下：

- **Phase 0**: 数据审计 + 基础设施（Pre + A + B + C）— 约 1 周
- **Phase 1**: G-revised baseline — 约 1 周
- **Phase 2**: Replay-SFT (A) 主线 baseline — 约 2 周
- **Phase 3**: MPA-lite 主创新 — 约 2 周
- **Phase 4**: Gate 决策 + E-lite/C-lite — 约 1 周
- **Phase 5**: 评测 + VAD 复现 + Ablation + 论文 — 约 1 周

每个计划文件包含：该阶段的详细实现步骤、输入/输出、验证条件、代码文件清单、算力预算。

---

## 六、links/ 目录状态变更记录

| 日期 | 变更 |
|------|------|
| 2026-04-18 | 初始创建，全部 11 个目录为符号链接 |
| 2026-04-20 | 除 outputs 外的 10 个目录从符号链接替换为完整副本（共约 16.6 GB），防止误改 HUGSIM 源码 |
| 2026-04-20 | 新增 assets 符号链接 → HUGSIM/assets（3DGS 场景资产，只读引用） |
