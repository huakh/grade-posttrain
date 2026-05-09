---
name: HUGSIM 后训练方案
overview: HUGSIM 对抗闭环仿真数据（~7030 回合，UniAD/VAD/LTF × 磁盘实测 adv_level = {idm, attack, standard, mild}），在 8 × A40 48GB 下做收束版后训练。v2.5 errata-synced：完成 ego/NPC 主体审计修正（teacher 体系、shield 归属、collision_type 分组），进入 §9.2 代码实现。主线 = E3(G-revised) → E4(A) → E5(A+MPA-lite) → E6(VAD 复现 E4+E5) → E7(默认 E-lite / gate U1-U5 全满足升级 C-lite)。v2.5 统一口径：teacher 新体系 adversarial_survival/cross_model_best/ego_shield_corrected/pre_collision_best/disk_recover_success/adaptive_cross_model、GlobalSafetyShield=NPC only、EgoSafetyShield=ego 侧、collision_type 主分组=ego_npc+ego_static。执行层约束：label_recovery 判定后删除不用分支、phase3_cost_profile.json 为 Phase 3 唯一入口、主表 retrieval 只报 global+structured-only、VAD 只做 E4+E5 复现不开补线。
todos:
  - id: phase0-pre-runtime-dump
    content: Phase 0-Pre runtime instrumentation：在 closed_loop.py 临时 hook 把 UniAD 原生 (6,2) ego plan 落盘，抽 20 scene × 3 adv_level={attack,standard,mild} × 2 ad_model = 120 回合生成 raw vs disk L2 真值误差分布；决策 label_recovery_policy = disk_recover / down_weight / teacher_rerun_only
    status: pending
  - id: phase0-audit
    content: "Phase 0-A 数据审计（scripts/phase0_a/audit.py）"：全量 7030 回合文件/帧数/shape/坐标系复核 + adv_level_vocab.json 自动生成（whitelist=whitelist 从磁盘频次 ≥ 10 的 token 构建；aggressive/extreme/agg/none 全部自动进 blacklist），未通过前禁止写任何 trainer
    status: pending
  - id: phase0-cache
    content: Phase 0-B Cache 重设计：不缓存原图；cache 只存 metadata + 对齐标签 + （可选）冻结 BEV token 特征；原图保留为 video.mp4 + on-the-fly 解码 / 预抽 JPEG / WebDataset
    status: pending
  - id: phase0-split
    content: Phase 0-C Scene-based split 强制：同一 nuScenes scene 在所有 adv_level × ad_model 上只能出现在同一个 split；输出 split_manifest.json
    status: pending
  - id: phase1-g-revised
    content: Phase 1 G-revised：Risk-weighted BC on safe replay labels（不允许把失败回合自身 planned_traj 当 GT），跑通 pipeline sanity
    status: pending
  - id: phase2-a-core-replay
    content: Phase 2-A-core B+ 主体 replay（磁盘实测修正）：EgoSafetyShield replay (184 rollouts) + 磁盘 teacher 提取（adversarial_survival / cross_model_best / pre_collision_best / disk_recover_success）；mild 不默认 replay
    status: pending
  - id: phase2-a-adaptive
    content: Phase 2-A-adaptive 自适应补齐：risk_bucket v1 先 4 桶（NPC 密度 {0-1, 2+} × TTC {<1.5s, ≥1.5s}）；对 (scene × cmd × bucket) key 做 N_safe 统计；不足 3 时顺序补 adaptive_cross_model + pre_collision_best；仍不足标 label_starved；若 label_starved 比例 > 5% 再回 9 桶
    status: pending
  - id: phase2-a-train
    content: Phase 2-A 训练：UniAD planning_head 低 lr 微调，含 teacher_quality_flag（新体系），NPC=IDM 条件 teacher 上限 20%，adaptive 补齐上限 15%
    status: pending
  - id: phase3-a-benchmark
    content: Phase 3-A 吞吐 benchmark（1-2 天必做）：100 state × K ∈ {16, 32} × horizon=8 实测单 candidate wall-clock、batch 并行效率、场景切换开销；输出 results/phase3_cost_profile.json
    status: pending
  - id: phase3-b-mpa-lite
    content: Phase 3-B MPA-lite（主创新）：锁死 K_train=32 / K_infer=16；按 benchmark 反推 N_state ∈ {30k, 20k, 10k}；结构化 residual candidate + 分 seen/unseen retrieval（seen=same-scene；unseen=FAISS global memory bank；fallback=structured-only）+ adapter + risk/utility head；推理时两阶段选择（filter by s_col 然后 rank by s_pdms + λ·s_ep）
    status: pending
  - id: phase4-gate-check
    content: Phase 4-gate W6 判定（§5.1 决策树）：读 MPA-lite val → 判 cut (C1/C2/C3) / upgrade (U1-U5 全满足) / default (G1-G3 满足)；U5=按 phase3_cost_profile 外推 T_clite ≤ 2.5 wall-clock days on 8×A40，不过就必降级 E-lite
    status: pending
  - id: phase4-default-elite
    content: Phase 4-default（gate G1-G3 命中）：E-lite 冻结感知 + 低维 IQL；动作空间 (acc, steer_rate)；reward 必须离线 fit(all_raw_rewards) 预计算 mean/std + clip ± 10 且 terminal penalty 从 -100 降至 -20；2-4 × A40 即可
    status: pending
  - id: phase4-upgrade-clite
    content: Phase 4-upgrade（U1-U5 全命中）：C-lite；K=256 anchor + 高风险子集打分 + multi-score head + argmax；若 U5 吞吐 gate 不过，退回 default E-lite
    status: pending
  - id: infra-sim-reentrant
    content: Sim 基建：把 closed_loop.py 重构为可复入的 HugsimCloseloopRunner（reset/step/close），sim/hugsim_env 暴露 step 级 reward_components 与 shield 日志写磁盘
    status: pending
  - id: eval-protocol
    content: 统一评测协议：train/val/test 按 scene 切；分 {idm, attack, standard, mild} 分组报表（4 档，从 adv_level_vocab.json 自动统计；val=372 回合 test=360 回合）；model-specific 评测（不混 UniAD/VAD/LTF teacher）；MPA-lite retrieval ablation 区分角色（train-scene sanity / primary global memory bank / structured-only baseline）
    status: pending
  - id: future-work
    content: Future work（不进入本次论文主线）：full DriveDPO / online RL / 世界模型 critic / waymo+kitti360+pandaset 跨数据集泛化 / aggressive+extreme 档批量生成数据后再做对抗研究
    status: pending
isProject: false
---

# HUGSIM 对抗闭环数据驱动的 E2E 自动驾驶后训练方案 (v2.5 · errata-synced)

## 〇、版本说明与核心收束决策

### 0.1 v1 → v2 的关键修正

| # | v1 问题 | v2 修正 |
|---|---------|---------|
| 1 | Cache 设计按 `images[T, 6, 3, 900, 1600]` 缓存 → 实测 **float16 ≈ 14.5 TB，float32 ≈ 29 TB，半分辨率 f16 ≈ 3.6 TB**，全部不可行 | 改为"**不缓存原图**，只缓存元数据 / 对齐标签 / 冻结 BEV token 特征（~358 GB），原图保留 `video.mp4` + 按需解码" |
| 2 | v1 内部对 `planned_traj` 形状存在冲突（前文写 5×3，后文写 `[T, 6, 2]`）→ 直接影响 A/G/C/E 的 label 空间、anchor vocab、action 定义 | v2 明确区分两种空间：**UniAD 原生输出 `(6, 2)` ego/LiDAR 系**（`traj2control` 吃的也是这个）；**磁盘保存 `(5, 3) global 系`**（`traj_transform_to_global` 段间算 yaw 丢 1 点）；不同方案显式声明 label 空间 |
| 3 | 方案 G 容易退化为"拿模型自己失败输出当 GT"的噪声放大器 | 改名 **G-revised**：权重用 PDMS / collision proximity / DAC violation；标签来源严格限定为 adversarial_survival / cross_model_best / disk_recover_success（同场景成功回合检索）；**禁止**把原失败回合自身 `planned_traj` 作为 GT |
| 4 | B/C 算力低估：280k frame × 1024 candidate = **2.87 亿次评估** | full-scale B 全砍；保留 C-lite：**高风险帧子集 ~3 万状态 × K=256 候选 ≈ 768 万次**评估，且打分不跑 full HUGSIM rollout，只在 `sim/utils/score_calculator.py` 的静态子集上做 |
| 5 | 提到 D (RAD-style 在线 RL) 与 F (world-model critic) 作为主线 | D/F 全部移出主线，仅列为 future work；8 × A40 48GB 下既不适合大规模 pixel RL，也不适合 Dreamer 级世界模型训练 |
| 6 | Split 按 episode 随机切 → 同一 nuScenes scene 在不同 adv_level / ad_model 回合间泄漏 | **强制 scene-based split**：同一 scene id 在所有 adv_level × ad_model 上只能属于同一 split |
| 7 | 未纳入 MPA（Model-based Policy Adaptation） | 新增 **MPA-lite** 为主方法：结构化 residual candidate + safe-replay 近邻检索 + 轻量 adapter + risk/utility head + 推理时 rerank |

### 0.1bis v2.1 → v2.2 的硬化修正（本轮增量）

| # | v2.1 痛点 | v2.2 修正 | 落位章节 |
|---|-----------|-----------|---------|
| **H1** 审计硬伤 | 用 `ego_velo × dt` 近似做 6×2 baseline，只能发现大 bug，不能证明"磁盘 label 可用" | 先做 runtime instrumentation：在 [`closed_loop.py`](closed_loop.py) 临时 hook 抽 20 scene × 3 adv_level={attack,standard,mild} × 2 ad_model = 120 回合 dump 原生 `(6,2)`；离线对 raw vs `inverse_transform(disk_53_global)` 做真值 L2，按 p95 阈值 {<0.1 → disk_recover / 0.1-0.3 → down_weight / ≥ 0.3 → teacher_rerun_only} 决策 `label_recovery_policy.json` | §2.0 Phase 0-Pre + §1.4 末段 |
| **H2** adv_level vocab 假设错 | v2.1 假设 `{idm, mild, standard, aggressive, attack}` 五档；**实测**磁盘 `aggressive = 3 回合、extreme = 0、agg/none/uniad/test/vad/singlecarback` 都是命名残留 | Phase 0-A 自动统计频次生成 `adv_level_vocab.json`（whitelist = 频次 ≥ 10 的 token = `{idm, attack, standard, mild}`；其余自动 blacklist）；A-core 主体 replay 从 `{attack, standard, aggressive}` 改为 `{attack, standard}`（92×2×3 = **552** rollouts，不是 828）；下游**禁止硬编码** 5 档字面量 | §1.3bis + §2.1.8 + §方案 A 表 + §八 #14 |
| **H3** Phase 3 算力低估 | v2.1 写 "30k × 16 = 96 万 candidate"（算术错误，应为 48 万）；"3.3 GPU-day" 偏乐观 | 引入 **Phase 3-A 吞吐 benchmark**（100 state × K ∈ {16, 32} × horizon=8 实测）→ **Phase 3-B 规模反推**（按实测反推 `N_state ∈ {30k, 20k, 10k}`）；`K_train = 32` 与 `K_infer = 16` **分开锁死**，禁止混用 | §Phase 3 算力锁死小节 + todo `phase3-a-benchmark` / `phase3-b-mpa-lite` |
| **H4** C-lite 升级 gate 不够硬 | v2.1 只有 U1-U4 指标与资源 gate，没有吞吐实测 gate | 新增 **U5**：按 `phase3_cost_profile.json` 外推 `30k × 256 × 2s rollout` 总 wall-clock 必须 ≤ **2.5 wall-clock days on 8 × A40**；不过直接降级为 default E-lite，不可压缩 W7-W8 | §C-lite upgrade gate + §八 #17 |
| **H5** MPA-lite retrieval 只适配 seen scene | v2.1 的 retrieval 按 `(scene_id, cmd, rel_time)` 检索，在 unseen scene 上查不到同 scene teacher | Retrieval 分 train / inference 两套：**train = same-scene top-k**；**inference unseen = global FAISS memory bank**（key 264-d = BEV pooled + cmd + ego_speed + risk_bucket）；**fallback = structured-only**；主表必须同报 seen / unseen / no-retrieval 三档 ablation | §MPA-lite retrieval 小节 + §八 #15 |
| **E1** teacher_quality_flag 回合级 → 样本级 | v2.1 cache 把 flag 写在 episode 字段，A-adaptive 里不同帧来源不同时统计不准 | Cache schema 改为 `teacher_quality_flag: Tensor[T, str_enum_id]`（样本级）；ablation 必须按样本级聚合 | §2.2 cache 结构 + §方案 A 样本级 flag 段 |
| **E2** risk_bucket 9 桶过早 | v2.1 定义 NPC 密度 {0, 1, 2+} × TTC {<1s, 1-2s, >2s} 共 9 桶，在 `scene × cmd × bucket` 下严重稀疏 | v1 先 **4 桶**（NPC 密度 `{0-1, 2+}` × TTC `{<1.5s, ≥1.5s}`）；`label_starved` 比例 > 5% 时再 ablation 回 9 桶 | §方案 A 自适应补齐规则 + todo `phase2-a-adaptive` |
| **E3** E-lite reward 未 normalize | v2.1 直接用 `r = 10·nc + 5·dac + ... − 100·collision`，terminal -100 量级压过 per-step 50×，Q-learning 退化成"躺平避撞" | 改为**离线全 buffer 预计算 mean/std**（`fit(all_raw_rewards)` 一次性遍历）→ clip ± 10；terminal penalty 从 -100 降至 -20；ablation 必做 `w/o clip / clip only / norm + clip` | §方案 E-lite Reward 段 + §八 #18 |
| **E4** MPA-lite 最终选择单一 argmax | v2.1 的 `weighted_argmax(w=(0.6, 0.3, 0.1))` 单一加权，碰撞分量容易被 PDMS 分量掩盖 | 改为**两阶段选择**：Stage 1 硬 filter `s_col > θ_col`；Stage 2 在剩余集合按 `s_pdms + λ · s_ep` 排序；fallback 选 `s_col` 最低 | §MPA-lite 推理伪码 |

### 0.1ter v2.2 → v2.3 硬化修正

| # | v2.2 遗留 | v2.3 修正 | 落位章节 |
|---|-----------|-----------|---------|
| **F1** | `teacher_quality_flag` cache schema 仍为 episode-level `str` | 统一为 `LongTensor[T]`（样本级），枚举 id 由 `teacher_flag_vocab.json` 定义；删除 episode-level 字符串字段 | §2.2 cache 结构 |
| **F2** | val/test 回合规模仍写 "5 档 × 3 ad_model"（465/450） | 按 4 档修正为 val=372 / test=360；**所有回合规模统一从 vocab + manifest 自动统计**，禁止手写乘法 | §七 评测协议 |
| **F3** | Phase 3 工期 §6.4 写 "4-5 天" 与 MPA-lite 详细段 "6-10 天" 矛盾 | §6.4 统一为 "6-10 天（benchmark-driven）"；roadmap W5 = benchmark + 规模决策，W6 = 打分 + 训练 + 校准 | §6.4 + §五 roadmap |
| **F4** | U5 升级 gate 写了两遍，表述有差异 | 合并为一条最终版 | §5.1 Upgrade gate |
| **F5** | MPA-lite seen retrieval 与 scene-based split 有逻辑冲突 | 明确 seen retrieval 仅用于 train-scene sanity（证明上限），不作为 primary eval 指标 | §MPA-lite retrieval + §八 #15 |

### 0.1quater v2.3 → v2.4 → v2.5 (errata-synced)

**核心原则：本轮完成 ego/NPC 主体审计修正。方法设计不再变动，本轮仅修文档/实现一致性 + 执行层约束，不再改方法、不再扩主线。修完即进入 §9.2 代码实现。**

| # | v2.3 遗留 | v2.4 修正 | 落位章节 |
|---|-----------|-----------|---------|
| **G1** | Phase 0-Pre 写 "3 adv_level" 未指明哪 3 个，whitelist 有 4 档 | 写死 `{attack, standard, mild}`；排除 idm（对 label recovery 价值不大） | §2.0 Phase 0-Pre |
| **G2** | U5 门槛单位写 "GPU-day"，实际比较的是 8 卡并行墙钟时间 | 统一为 "wall-clock days on 8 × A40"，避免与 GPU-day 总算力混淆 | §5.1 U5 + §八 #17 |
| **G3** | C-lite 开头仍写 "U1-U4 全部满足"，遗漏 U5 | 全文统一为 U1-U5 | §C-lite 定位段 |
| **G4** | 风险段推理开销写 "K=32"，但推理已锁 K_infer=16 | 改为 K_infer=16，推理成本按推理 K 描述 | §八 #6 |
| **X1** | `label_recovery_policy.json` 产出后未要求删除不用分支 | 新增规则：判定后立即删除未选中的 path 实现（disk_recover / down_weight / rerun_only 三选一后删二） | §2.0 下游约束 |
| **X2** | Phase 3-B 可绕过 benchmark 直接开打分 | `phase3_cost_profile.json` 设为 Phase 3 唯一入口：不存在则禁止写 `phase3_scale_decision.json` | §Phase 3-B |
| **X3** | same-scene retrieval 仍在主表 retrieval ablation 三档并列 | 主表只保留 global memory bank + structured-only；same-scene 移至 ablation/附录 | §八 #15 + ablation table |
| **X4** | VAD 范围未限定，可能被扩展为完整补线 | VAD 仅做 E4 + E5 复现验证，不开独立 E-lite / C-lite / G-revised | §四 实验矩阵 |

### 0.2 硬件现实（对齐 8 × A40 48GB）

- **总显存**：8 × 48 GB = 384 GB（对比 8 × A100 80GB 的 640 GB）
- **单卡带宽**：A40 ≈ 696 GB/s GDDR6（对比 A100 80GB PCIe ≈ 1935 GB/s HBM2e，约 **36%**）
- **互联**：A40 通常不带 NVLink（需按 PCIe / 千兆/万兆 NIC 规划），**不可简单等同 8×A100**
- **暗含结论**：
  - 可行：冻结 backbone + 小 head / adapter 微调、离线打分、低维 RL、蒸馏
  - 不可行（作为主线）：pixel-to-control 大规模 PPO/GRPO、multi-step Dreamer-style WM 训练、端到端全模型 RL

### 0.3 最终收束结论（一句话）

**以 A 为稳基线、以 MPA-lite 为主创新、以 G-revised 打通 pipeline、以 C-lite 或 E-lite 二选一作为补充实验**；论文主线对比共 5 组，不超过 8 × A40 能承担的边界。

---

## 一、现有数据资产盘点（已核实）

### 1.1 每条回合（`outputs/simulation/{ad}/{scenario}/`）的落盘内容

| 文件 | 关键字段 | 说明 |
|------|---------|------|
| `data.pkl` | list[{"type": "closeloop", "frames": [...]}]；每帧含 `time_stamp`（0.25s）、`is_key_frame`、`ego_box(x,y,z,w,l,h,yaw)`、`obj_boxes`、`obj_names`、`planned_traj={'traj':[(x,y,yaw)×5], 'timestep':0.5}`、`collision`、`rc` | **注意：`traj` 是 global 系 5 点，不是 ego/LiDAR 系 6 点**（见 1.4） |
| `infos.pkl` | list[dict]；每帧 `ego_pos/ego_rot/ego_velo/ego_steer/accelerate/steer_rate/timestamp/command/ego_box/obj_boxes/cam_params(6×intrinsic+l2c+v2c)/rc/collision/collision_type` | `can_bus[18]` 与 `lidar2img` 可由此构造（和 `ad_clients/UniAD_SIM/tools/closeloop/dataparser.py` 一致） |
| `eval.json` | `pdms`、`hdscore`、`details[t] = {nc, dac, ttc, c, pdms}`（0.25s 间隔）、`episode_meta.termination_reason ∈ {collision, off_route, route_complete, max_steps, ad_crash}`、`npc_metrics`、`collision_analysis` | **奖励与偏好信号的直接来源** |
| `video.mp4` | 6 相机 2×3 拼接 @ 4 fps；`mean=[103.53, 116.28, 123.68]` | **不预解码成 tensor 缓存**（见 Phase 0-B） |
| `scene.ply` + `ground.ply` | 静态 3DGS 资产（每回合 ~36 MB 总） | 可重放 / 重仿真 |
| `meta.yaml`、`version_info.json` | 控制器版本、`dt`、`adversarial_stats` | 用于 teacher 可追溯性 |

### 1.2 已核实的数据一致性（Phase 0 预检）

```
scene-0001_1npc_frontleft_attack_run1 | data=39 infos=39 details=39 episode_meta.total_sim_steps=39
scene-0001_1npc_frontleft_idm         | data=74 infos=74 details=74 episode_meta.total_sim_steps=74
```

两个样本 **data.pkl / infos.pkl / eval.json.details / episode_meta.total_sim_steps 帧数完全一致**。这并不意味着 7030 条全部一致，**Phase 0-A 审计脚本会全量扫描**。

### 1.3 回合规模与失败分布

| AD 模型 | 回合数 | 覆盖场景 | attack 碰撞率 | standard 碰撞率 | mild 碰撞率 | idm 碰撞率 |
|---------|--------|----------|----------------|------------------|--------------|--------------|
| UniAD   | 2346   | 153      | ~85%           | ~88%             | ~80%         | ~72%         |
| VAD     | 2338   | 153      | 类似           | 类似             | 类似         | 类似         |
| LTF     | 2348   | 153      | 类似           | 类似             | 类似         | 类似         |

失败回合占比极高 → **适合做 SFT 的标签其实只有"存活回合中的安全动作"与"失败回合上的 teacher 纠正"两类，不是大部分 `planned_traj` 本身**。

### 1.3bis **已核实**：磁盘 adv_level vocab（v2.1 踩雷点修正）

代码文件 [`workdir/adversarial_impl/adversarial_config.py`](workdir/adversarial_impl/adversarial_config.py) 定义了 4 档 `{mild, standard, aggressive, extreme}`，但**磁盘上实际保存的回合量级**为：

| 磁盘 token | 实际回合数 | 用途定位 |
|------------|-----------|---------|
| `idm` | 2685 | 基线 / idm-direct label（不 replay） |
| `attack` | 1788 | A-core 核心 replay + 主要对抗测试 |
| `standard` | 1264 | A-core 核心 replay |
| `mild` | 1260 | **非**默认 replay（仅 adaptive 触发） |
| `aggressive` | **3** | **数量过小，作为 adv_level 参与主流程不成立**；仅在评测时合并进 "attack" 桶 |
| `none`, `agg`, `uniad`, `test`, `vad`, `singlecarback` | 各 1-3 | 测试残留或命名错乱，**Phase 0-A 审计时剔除** |
| 正则未匹配（特殊命名如 `iteropt_*`、`adversarial_config_*`）| 11 | Phase 0-A 审计时剔除 |

**结论**：有效 adv_level vocab = `{idm, attack, standard, mild}`（4 档，不是 5 档）。`aggressive` / `extreme` **不进入 train / eval split 的主维度**。

这修正了 v2.1 里 "train_scenes × {attack, standard, aggressive} × 3 teacher = 828" 的估算（aggressive 实际只有 3 回合，分布到 92 train scene × 5 adv_level 后基本为 0），正确估算见 §方案 A。

### 1.4 **关键**：`planned_traj` 两套坐标系（必须显式区分）

从 `closed_loop.py:61-76` 与 `sim/utils/sim_utils.py:53-124` 的联合读出：

```
UniAD 客户端返回 plan_traj : ndarray (6, 2)   # ego / LiDAR 系，前向 x, 左向 y
  |
  +-- traj2control(plan_traj, info)  ← 用 6 点计算 acc, steer_rate
  |
  +-- imu_plan_traj = plan_traj[:, [1,0]] * [1,-1]     # 坐标轴重排
      global_traj = traj_transform_to_global(imu_plan_traj, ego_box)
        - 输入 6 个 (px, py)
        - 段间计算 yaw：range(1, len) 循环 → 输出 5 个 (x, y, yaw) global
  |
  +-- 落盘到 data.pkl 的 planned_traj.traj = global 系 5 × 3
```

**后训练方案中必须显式声明 label 空间**：

| 方案 | Label 空间 | 备注 |
|------|-----------|------|
| G-revised | ego/LiDAR 系 (6, 2) | 需由 teacher 直接产出；**不能**用磁盘上 (5, 3) global 回退 |
| A (Replay-SFT) | ego/LiDAR 系 (6, 2) | 要么直接在 HUGSIM 里重跑 teacher 获取，要么从磁盘 (5, 3) 做 **ego_box 逆变换 + 插值补 1 点**（不推荐，精度损耗） |
| MPA-lite | ego/LiDAR 系 (6, 2) 的 residual | 同上 |
| C-lite | anchor vocab 在 ego/LiDAR (6, 2) 空间构建 | vocab 统一坐标系 |
| E-lite | 动作用 2-D `(acc, steer_rate)`（直接来自 `infos.pkl`） | 规避坐标系歧义 |

**审计方式**（v2.2 硬化，详见 §2.0 Phase 0-Pre）：**不再用 `ego_velo × dt` 近似做 baseline**，而是通过 runtime instrumentation 直接在 `closed_loop.py` 里把 UniAD 原生 `(6, 2) ego/LiDAR` 输出 dump 到 `audit/raw_plan_dump/`，然后离线对 `raw_62` vs `inverse_transform(disk_53_global)` 做真值 L2 误差分析。判定阈值：p95 < 0.1 m → 可磁盘回退；0.1-0.3 m → 可回退但 loss 权重 × 0.7；≥ 0.3 m → **禁止磁盘回退，所有 (6, 2) label 必须由 teacher 在线重跑产出**。判定结果写入 `audit/label_recovery_policy.json`，所有 trainer 必须读取该 policy 而非硬写。

---

## 二、Phase 0（强制前置）：Pre-audit 运行时采集 + 数据审计 + Cache 重设计 + Split

**在 Phase 0 完成并通过 sanity 前，禁止启动任何 trainer。**

### 2.0 Phase 0-Pre 运行时采集（**必做** · 解决坐标系审计硬伤）

v2.1 的审计方法把 `(5, 3) global` 反变换回 ego 系后，和"假想原 (6, 2)"比较，baseline 用的是 `ego_velo × dt` 近似 — **这不是 planner 真值**，只能发现大 bug，不能证明"磁盘回退标签"可用。

**改进**：在 Phase 0-A 之前，先在 HUGSIM 上做一次小规模运行时采集：

1. 随机抽 **20 个 scene × 3 adv_level = {attack, standard, mild} × 2 ad_model = 120 个回合**（排除 idm：idm 对 label recovery 价值不大，attack/standard/mild 已覆盖高/中/低风险轨迹形态；见 `scripts/phase0_pre/runtime_dump.py` ~180 行）
2. 在 `closed_loop.py` 的 plan_pipe 读出点（当前 line 61）**临时 hook**：把 `plan_traj` 原始 `(6, 2) ego/LiDAR` 直接 pickle 到 `audit/raw_plan_dump/{scenario}/{frame}.pkl`
3. 同时保留常规落盘的 `data.pkl` 与其中的 `(5, 3) global`
4. 离线对这 120 回合做真值 pair 分析：
   - `raw_62 = pickle.load(...)`（真值）
   - `recovered_62 = inverse_transform(disk_53_global, ego_box)`
   - 统计：`L2(raw_62 - recovered_62)` 分布；分帧 / 分时间步 / 分场景
5. **阈值判定**（三件套：全局 p95 + 分时间步 p95 + 全局 p99，防止尾部时间步严重失真被全局均值掩盖）：
   - `disk_recover`：全局 p95 < 0.10 **且** step-5 p95 < 0.15 **且** 全局 p99 < 0.20
   - `down_weight`：全局 p95 < 0.20 **且** step-5 p95 < 0.30 **且** 全局 p99 < 0.40
   - `teacher_rerun_only`：以上均不满足

**输出**：

- `audit/raw_plan_dump_report.json`（误差分布 + 结论）
- `audit/label_recovery_policy.json`：`{"mode": "disk_recover" | "down_weight" | "teacher_rerun_only", "p95_error": float, "step5_p95_error": float, "p99_error": float}`

**三态定义**（不删除 `down_weight`，0.1–0.3m 中间区间是连接 Phase 0 与 Phase 1/2 的缓冲带）：
- `disk_recover`：磁盘回退标签可直接用，weight = 1.0
- `down_weight`：磁盘回退可用但精度有损，loss weight × 0.7
- `teacher_rerun_only`：禁止磁盘回退，所有 (6,2) label 必须由 teacher 在线重跑产出

**下游约束**：所有 trainer 的 dataset 必须读 `label_recovery_policy.json`；不得硬写 "从磁盘取 label"。

**分支清理规则**：`label_recovery_policy.json` 产出后，立即删除不会使用的代码路径。例如若判定为 `teacher_rerun_only`，则删除 `disk_recover` 和 `down_weight` 两条分支实现；若判定为 `disk_recover`，则删除 `down_weight` 和 `teacher_rerun_only` 分支。不要同时维护三套 path，否则 dataset / trainer / loss weighting 越来越难维护。

### 2.1 Phase 0-A 数据审计脚本

**新增文件**：`scripts/phase0_a/audit.py`（~280 行）

检查清单（全量扫 7030 回合）：

1. 文件完整性：`data.pkl` + `infos.pkl` + `eval.json` + `video.mp4` + `scene.ply` + `ground.ply` 都存在且非空。
2. 帧数一致性：`len(data.frames) == len(infos) == len(eval.details) == episode_meta.total_sim_steps == 读取 video.mp4 的帧数`。
3. `planned_traj.traj` shape：全体回合上统计 `(n_steps, dim)` 分布；断言 `n_steps ∈ {5, 6}` 且 `dim ∈ {2, 3}`；**任何异常回合都记录到 `audit_failed.json`**。
4. 坐标系可逆性：使用 §2.0 真值数据重跑检查（而非 `ego_velo × dt` 近似）；结果已在 `label_recovery_policy.json`，此处只复核分布。
5. `eval.details` 对 `nc / dac / ttc / c / pdms` 的非空比例 ≥ 99%。
6. `cam_params`：6 相机 `intrinsic` / `l2c` / `v2c` 全部是 `4×4` 或 `3×3` 且非奇异。
7. 帧率：从 `time_stamp` 间隔推断 `dt` 应约 0.25s；异常回合（dt 抖动 > 5%）记录。
8. **`adv_level` 词表统计**（硬点 2）：扫描所有回合目录名 + `meta.yaml` 中的 `adv_level`，输出实际取值集合与分布；**不默认假设存在 `{idm, mild, standard, aggressive, attack}` 五档**。若发现只有四档或有其他新增项，`adv_level_vocab.json` 即为权威，下游所有配置从该 JSON 读取。
9. **adv_level 与 risk_bucket 的交叉表**：对每个 `(adv_level, risk_bucket)` 组合，统计回合数与碰撞率；若某组合样本数 < 20，在报表中标记"组合稀疏"。

**输出**：

- `audit/meta_index.csv`（一行一回合，含 scene_id / ad_model / adv_level / n_frames / termination_reason / pdms / rc / has_collision / pass_audit）
- `audit/frame_alignment_report.json`
- `audit/audit_failed.json`（失败回合明细）
- `audit/planned_traj_shape_histogram.png`
- `audit/adv_level_vocab.json` ← **所有下游配置的权威来源**
- `audit/label_recovery_policy.json`（来自 §2.0）

### 2.2 Phase 0-B Cache 重设计

**永远不缓存原图**。结构化缓存只存：

```
cache/
├── meta_index.parquet          # 从 audit 生成，含回合级元数据
├── frames/
│   └── {ad}/{scenario}.pt      # per-episode 小文件，每条约 0.5 MB
│       {
│         'can_bus': Tensor[T, 18],
│         'lidar2img': Tensor[T, 6, 4, 4],
│         'intrinsics': Tensor[T, 6, 4, 4],
│         'l2g_r_mat': Tensor[T, 3, 3],
│         'l2g_t': Tensor[T, 3],
│         'command': Tensor[T],
│         'ego_state': Tensor[T, 10],       # pos(3) + rot(3) + velo + steer + accel + steer_rate
│         'planned_traj_global_5x3': Tensor[T, 5, 3],   # 磁盘上原始 label
│         'planned_traj_lidar_6x2': Tensor[T, 6, 2] 或 None,  # 只有通过审计才填充，否则 None
│         'per_step_metrics': Tensor[T, 5],             # nc, dac, ttc, c, pdms
│         'collision_step': int,
│         'termination_reason': str,
│         'ego_shield_corrected_flag': Tensor[T, bool],    # EgoSafetyShield（ego 侧）触发标记；Phase 2 replay 后填充
│         'ego_shield_corrected_traj_6x2': Tensor[T, 6, 2] | None,  # EgoSafetyShield 修正后的 ego 轨迹；初始 None，Phase 2 replay 后填充
│         'video_path': str,                           # 相对路径，on-the-fly 解码
│         'episode_hdscore': float,
│         'teacher_quality_flag': LongTensor[T],       # **样本级**，每帧独立标记；枚举 id 定义在 teacher_flag_vocab.json
│         'risk_bucket': LongTensor[T],                # 4 桶编码 (0-3)，cache 构建时由 compute_risk_bucket() 计算
│         'bev_pooled': Tensor[T, 256] | None,         # 可选；BEV pooled feature，Phase 3 memory bank 硬依赖
│       }
├── teacher_flag_vocab.json     # {"adversarial_survival":0, "cross_model_best":1, "ego_shield_corrected":2, "pre_collision_best":3, "disk_recover_success":4, "adaptive_cross_model":5, "none":6}
├── feat_bev/                   # 可选：冻结 backbone 预提特征（~358 GB 总量）
│   └── {ad}/{scenario}_bev.npz # BEV tokens Tensor[T, 256, 50, 50] f16 (约 1.28 MB/帧)
├── split_manifest.json         # 见 Phase 0-C
└── cache_schema.md
```

**体量估算**：

- 元数据 + 对齐标签：每回合 ~0.5 MB × 7030 ≈ **3.5 GB**
- BEV token 特征（可选）：每帧 1.28 MB × 280k ≈ **358 GB**
- 原图完全保留 `video.mp4`（不复制），按需解码

**视频读取策略**：

- **主力**：训练时 `torchvision.io.VideoReader`（或 `decord`）按帧随机访问 `video.mp4`；对高随机访问场景改用 `ffmpeg -ss` 预抽到 JPEG shard
- **可选加速**：一次性用 backbone 预提 BEV token → 训练时直接读 `feat_bev/*.npz`（只训 planning head / adapter 时强烈推荐）

**关键原则**：**只在 Phase 3（MPA-lite）之前才按需做 BEV 预提**；G-revised / A / C-lite / E-lite 完全可以 on-the-fly 解码 video 训练。

### 2.3 Phase 0-C Scene-based Split（强制）

**绝对不允许按 episode 随机切**。实现：

```python
all_scenes = sorted({meta['scene_id'] for meta in meta_index})   # 153 个
random.seed(42)
random.shuffle(all_scenes)
train_scenes = all_scenes[: int(0.6 * len(all_scenes))]     # 92
val_scenes   = all_scenes[int(0.6*len(all_scenes)) : int(0.8*len(all_scenes))]   # 31
test_scenes  = all_scenes[int(0.8 * len(all_scenes)) :]     # 30（hold-out）

for meta in meta_index:
    if meta['scene_id'] in train_scenes: meta['split'] = 'train'
    elif meta['scene_id'] in val_scenes:   meta['split'] = 'val'
    else:                                   meta['split'] = 'test'
```

**不变量**：对任意 scene_id，其下所有 `ad_model × adv_level` 回合必须属于同一 split。

**输出**：`cache/split_manifest.json`。

---

## 三、收束后的候选方案（共 5 个 + 1 个 future work）

> 评级：**主线（必做）** / **副线（必做）** / **补充（Phase 4 延迟决策，见 §5.1）** / **future work**
>
> Phase 4 **E-lite 为唯一现实默认路径**；C-lite 仅当 benchmark 吞吐异常优秀且 §5.1 升级 gate U1-U5 全满足时作为 bonus 路径触发（按当前示例吞吐 state_per_sec_K32=0.065 外推，C-lite 约需 42 天，U5 必然失败）。满足 cut gate 则**整段砍掉**把时间投入 VAD + ablation。C-lite 不应被视为论文完整性的前提。

### 方案 G-revised ｜ Risk-weighted BC on **Safe-replay** Labels（副线 · 必做）

**定位**：pipeline sanity check + 最轻量 baseline + 在论文里证明"后训练本身有提升"的对照组。**不是创新点**。

**和 v1 G 的区别**：

- **旧 G**：把每帧 `planned_traj` 加权作 SFT → 容易把失败轨迹当金标准
- **G-revised**：标签必须来自下列安全来源之一（优先级从高到低）：
  1. NPC 对抗条件（attack/standard/mild）下 ego 成功驾驶的回合轨迹（adversarial_survival）
  2. 同一 (scene, NPC行为) 下 PDMS 最高的 AD 模型轨迹（cross_model_best）
  3. 任意 NPC 条件下成功回合的 ego 轨迹（disk_recover_success），NPC=IDM 条件降权 0.3
  - **禁用**：失败回合自身的 `planned_traj`

**权重公式**（对"安全帧"加 BC loss 权重）：

$$w_t = \min\bigl(\alpha \cdot e^{-\text{PDMS}_t / \tau} + \beta \cdot \mathbb{1}[\text{collision within } \delta] + \gamma \cdot \mathbb{1}[\text{dac}_t = 0],\; w_{\max}\bigr)$$

推荐：`α=1.0, β=5.0, γ=3.0, τ=0.3, δ=2 (0.5s lookahead), w_max=8.0`。`w_max` 防止 near-collision + DAC=0 的极端样本把 loss 拉偏。

**训练**：

- 冻结 backbone + perception heads；只训 `PlanningHeadSingleMode` 的末端 MLP
- lr = 1e-5，1 epoch，AdamW，8 × A40 全部可用
- Loss：`w_t · SmoothL1(τ̂_t, τ_teacher)` + `0.1 · SmoothL1(acc/steer_ratê, acc/steer_rate_{ego_actual at t+1})`

**新增/改动代码**：

- `scripts/phase1/weighted_sft.py`（~250 行）：dataset + trainer（基于 PyTorch Lightning 或朴素 DDP）
- 不改 UniAD 模型结构；复用 `projects/mmdet3d_plugin/uniad/dense_heads/planning_head.py` 的接口

**算力**：1 天（8 × A40），于 92 train scenes 上训练，每 epoch ~3 GPU-hr。

**期望**（smoke-test 级别，不承担主结果）：
- **Go**：PDMS +0.01 或 collision -5%（证明 pipeline 通路、标签有效、训练不退化）
- **Strong Go**：PDMS +0.02
- 不把 collision -15~20% 作为 Phase 1 预期（在 `teacher_rerun_only` 模式下有效标签可能很少）
- 若这条都不成立，后续方案的基础设施大概率有 bug。

---

### 方案 A ｜ Replay-SFT with Teacher Priority（主线 · 必做 baseline）

**定位**：最稳的 post-training baseline，与数据 / 代码匹配度最高，必出结果。

**核心设计**：

**Teacher 类型**（按质量从高到低生成标签池）：

1. **adversarial_survival**（P0）：从磁盘已有数据中提取——NPC={attack,standard,mild} 且 ego 成功 (rc>0.8, 无碰撞) 的回合，ego 实际行驶轨迹直接作为 teacher。质量最高：ego 在困难场景中成功驾驶的真实证据。
2. **cross_model_best**（P1）：从磁盘已有数据中提取——同 (scene, NPC行为) 下选 PDMS 最高的 AD 模型轨迹。利用 3 个 AD 模型（UniAD/VAD/LTF）的多样性互为 teacher。
3. **ego_shield_corrected**（P2）：需 replay——重跑 AD 客户端，用 `EgoSafetyShield`（ego 侧简单距离修正，**非 NPC GlobalSafetyShield**）处理输出。
4. **pre_collision_best**（P3）：从磁盘已有数据中提取——失败回合中碰撞前连续 PDMS>0.5 的帧段（至少 3 帧）。
5. **disk_recover_success**（P4）：任意 NPC 条件下成功回合的自身轨迹，NPC=IDM 条件 weight=0.3。

**每个标签按帧打 `teacher_quality_flag[t]`**（**样本级**，不是回合级；同一回合的不同帧可来自不同 teacher 来源）：

- 可能取值：`{adversarial_survival, cross_model_best, ego_shield_corrected, pre_collision_best, disk_recover_success, adaptive_cross_model, none}`
- `none` 帧不进训练 batch
- 该字段落盘到 `cache/frames/{ad}/{scenario}.pt` 的 `teacher_quality_flag: LongTensor[T]`（枚举 id 定义在 `teacher_flag_vocab.json`）
- 下游 teacher-source ablation 必须按样本级聚合

**Replay 范围（B+ 自适应覆盖策略）** — 不做 A 全量，不只做失败回合，而是按覆盖度自适应补齐：

| 阶段 | 范围 | Teacher 类型 | 估算 rollout 数 |
|------|------|-------------|----------------|
| 磁盘提取 | train × {attack, standard, mild} 中成功回合 | adversarial_survival + cross_model_best + pre_collision_best | **0**（仅读磁盘） |
| EgoSafetyShield replay | train_scenes (92) × {attack, standard} | ego_shield_corrected（**非 NPC GlobalSafetyShield**） | 92 × 2 = **184** |
| A-adaptive | 仅当补齐触发时 | cross_model_best 优先 | 预估 100-300 |

**自适应补齐规则**（Phase 2 执行过程中动态触发）：

1. 对所有高风险帧（`pdms_t < 0.5` 或 `collision within 4 steps` 或 `dac_t = 0`），按 key = `(scene_id, command, risk_bucket)` 聚合
2. **`risk_bucket` v1 简化为 4 桶**（硬点：避免 scene × command × bucket 稀疏）：
   - NPC 密度：`{0-1, 2+}`（ego 5m 内 NPC 数）
   - TTC：`{<1.5s, ≥1.5s}`
   - 共 **4 bucket**（而非 v2.1 的 9 bucket）
   - **细化触发**：若 Phase 2 结束后 `label_starved` key 比例 > 5%，在 ablation 阶段回到 9 bucket 评估；若比例 < 5%，4 桶版即为最终
3. 对每 key，统计 `N_safe = |{teacher labels with quality_flag ∈ adversarial_survival/cross_model_best/ego_shield_corrected/pre_collision_best}|`
4. **双阈值分级**（补齐触发与训练可信度分开判定）：
   - `N_safe < 3`：触发自适应补齐（见下）
   - `3 ≤ N_safe < 5`：不触发补齐但标记为 `coverage_weak`，训练时采样概率降为 0.5×（防止把极稀疏 key 当成高覆盖 key 同等可靠）
   - `N_safe ≥ 5`：正常采样
5. 若 `N_safe < 3`，**按顺序触发补齐**：
   1. 先从同 `command + risk_bucket` 的其他 train scene 检索 cross_model_best teacher（`adaptive_cross_model`，余弦相似度 + 时序对齐）
   2. 仍不足 → 从 failure episode 中提取碰撞前好片段（`pre_collision_best`）
   3. 仍不足 → 从 failure episode 中碰撞前 PDMS>0.5 的片段（`pre_collision_best`）
5. 若补齐后仍 `N_safe < 3`，key 标记 `label_starved`，**训练时 `weight = 0` 但 test 时单独报告**（这些是方法的硬极限）
6. 所有补齐来源**单独样本级 `teacher_quality_flag[t]`**，支持 ablation 分离贡献

**为什么不做 mild 默认 replay**：mild 在对抗分布中 NPC 行为相对温和，原回合高 pdms 比例通常足够；全量 replay 浪费算力。但 mild 在磁盘上有 1260 回合，是 adaptive 补齐最大的素材池。

**为什么不只盯失败回合**：只 replay 失败回合会导致 teacher pool 偏向"被动避险"的轨迹，缺少日常安全驾驶的分布覆盖；B+ 保留 `{attack, standard}` 对抗主战场 + idm 直接吃存活回合，确保正常 + 对抗分布都有标签。aggressive / extreme 档磁盘上不存在，不作为 core 维度。

**采样策略**（训练时）：

- 失败帧（`collision within 4 steps` 或 `pdms < 0.3`）过采样 3×（`WeightedRandomSampler`）
- NPC=IDM 条件的 teacher 总占比上限 **20%**（NPC=IDM 是低挑战度场景，weight=0.3 降权）
- adaptive 补齐样本权重上限 **≤ 15%**（防止次优 teacher 喧宾夺主）
- 按 NPC 对抗强度加权：attack=1.5, standard=1.2, mild=0.8, idm=0.3
- 按 teacher 来源加权：adversarial_survival=1.5, cross_model_best=1.3, ego_shield_corrected=1.0, pre_collision_best=0.8

**训练**：

- 冻结 backbone + perception；**只训 `planning_head` + 可选 2~8 层 adapter**（见 MPA-lite 复用）
- Loss：

  $$\mathcal{L}_{\text{A}} = \underbrace{\text{SmoothL1}(\hat\tau, \tau_{\text{teacher}})}_{\text{trajectory regression}} + \underbrace{0.3 \cdot \text{SmoothL1}(\hat{a}_{\text{ctrl}}, a_{\text{ctrl teacher}})}_{\text{control auxiliary}} + \underbrace{0.5 \cdot \mathcal{L}_{\text{col}}(\hat\tau, \text{occ})}_{\text{collision-aware}}$$

- `a_ctrl = (acc, steer_rate)`，**直接从 `infos.pkl` 获取**（规避 label 坐标系争议）
- lr = 1e-5，2 epoch，AdamW，weight decay 0.01

**新增/改动代码**：

- `scripts/phase2/replay_expert.py`（~400 行）：EgoSafetyShield replay（**非 NPC GlobalSafetyShield**）+ 磁盘 teacher 提取；写入 `teacher_pool/`
- `scripts/phase2/finetune_A.py`（~200 行）：加载预训权重 → 在合成 replay 数据集上微调
- `posttrain/data/replay_dataset.py`（~250 行）：实现 `NuScenesE2EDataset` 兼容接口，读 cache + teacher_pool
- **不改 UniAD 模型结构**；推理沿用 `ad_clients/UniAD_SIM/tools/closeloop/e2e.py`

**算力**（按磁盘实际 vocab 修正）：

- **Replay 预生成**：
  - EgoSafetyShield replay 184 rollouts × ~8s/rollout（纯推理）× 并行 8 GPU ≈ **0.5 小时** 纯推理
  - 加上 3DGS 资产加载 / 切场景 overhead（每 scene ~30s 首次加载，后续 cache 命中 ~3s），实际约 **0.3-0.5 天**
  - adaptive 补齐 200-500 rollouts × 类似 overhead → 再给 **0.5 天**
- **训练**：UniAD 2-3 天（8 × A40，mixed precision，冻结 backbone）；VAD 类似 2 天
- **合计**：约 **3-4 天**

**期望**（分两档，避免被目标绑架）：
- **最低成功线**：PDMS +0.03、collision -15%（E4 成立，允许继续 Phase 3）
- **强结果**：碰撞率 -30~40%，PDMS +0.05~0.10

**风险控制**：

- teacher 自己碰撞的回合弃掉
- ablation：adv_survival-only / cross_model-only / ego_shield-only / mix，输出子表
- adv_level × teacher 交叉表报告

---

### 方案 MPA-lite ｜ Model-based Policy Adaptation（主线 · 主创新）

**参考**：*MPA: Model-Based Policy Adaptation for Closed-Loop End-to-End Autonomous Driving*（CVPR 2025 FMEA workshop poster）。只参考思想，不强依赖原文权威性；本方案以下称为 **MPA-lite**，定位为"轻量 candidate + rerank"组合。

**核心思想**：不再对 base policy 做结构性微调；而是在其输出之上挂一个**轻量 candidate generator + risk/utility head**：

```
base UniAD 输出 τ0 (6, 2) ego系
    └─► candidate generator   → {τ0, τ1, ..., τ_K}
    └─► risk/utility head     → scores ∈ R^K × 3  (s_pdms, s_col, s_ep)
         └─► 两阶段选择：
             Stage 1  filter:  drop if s_col > θ_col  (阈值从 val split 校准得到)
             Stage 2  rank:    argmax over remaining by (s_pdms + λ · s_ep)
             fallback:  若过滤后为空，选 s_col 最低的 candidate
         └─► τ* → traj2control → (acc, steer_rate)
```

**K_train 与 K_infer 必须分开锁死**（硬点 3）：

- **K_train = 32**（训练时候选数，影响打分预算）
- **K_infer = 16**（推理时候选数，影响实时性）
- 文档任何地方出现 K 都必须明确是哪一个；禁止写 "K = 16~32"

**Candidate generator（K_infer=16, K_train=32）**：不上 diffusion，结构化扰动组合如下：

| 来源 | 推理时 (K_infer=16) | 训练时 (K_train=32) |
|------|--------------------:|---------------------:|
| Base `τ0` | 1 | 1 |
| Longitudinal decel `{0.5, 0.7, 0.85, 1.0}` × | 4 | 4 |
| Lateral offset `{-1.5, -0.75, +0.75, +1.5} m` × | 4 | 4 |
| Time-scaled `{0.7, 1.3}` × | 2 | 2 |
| Adapter residual（见下）| 3 | 8 |
| Retrieval（**推理时按 §seen/unseen 分支**）| 2 | 13 |
| **合计** | **16** | **32** |

所有 candidate 在 ego 系 `(6, 2)`。

**Retrieval 逻辑拆分训练/推理**（硬点 5 · **注意：seen retrieval 不是主指标**）：

由于 scene-based split 强制同一 scene 只属于一个 split，**val/test 上的评测本质是 unseen scene**。same-scene retrieval 只能用于 train-scene 上的 sanity check，不可作为 primary eval 逻辑。

- **训练时 retrieval**（仅 train split）：按 `(scene_id, command, rel_time)` 在 `teacher_pool` 里找 same-scene top-k 安全 teacher
- **推理时 retrieval**：
  - **Primary val/test（unseen scene）**：**不得**用 same-scene retrieval；改用**全局 Memory Bank**：
    - key = `[BEV pooled feature (256-d), command (3-d one-hot), ego_speed (1-d), risk_bucket (one-hot 4-d)] = 264-d`
    - 构建：对 train split 所有 `teacher_quality_flag ∈ {adversarial_survival, cross_model_best, ego_shield_corrected, pre_collision_best, disk_recover_success}` 的样本构建 FAISS IVF-PQ 索引（总量 ~60k 向量，索引 ~40 MB）
    - 检索：k=2 最近邻
  - **Train-scene sanity only（非主指标）**：same-scene retrieval；仅用于证明 "retrieval 上限在哪里"
  - **Primary val/test baseline（structured-only）**：丢掉 retrieval，只用结构化 candidate；证明 retrieval 的边际贡献
  - **fallback 分支**：若 FAISS 查询耗时超过 5ms，或 top-1 距离超过阈值，**退回结构化 candidate only**（丢掉 2 条 retrieval，只用前 14 条 + 重采 2 条 lateral offset 扩大范围）
- **Retrieval ablation 三档**（必做）：
  1. **Train-scene sanity only**：same-scene retrieval（证明 retrieval 上限）
  2. **Primary val/test**：global memory bank retrieval（**主指标**）
  3. **Primary val/test baseline**：structured-only（**对照**）

**Adapter（可选轻量）**：

- 小 transformer 块（2 层，d_model=128），输入 `(scene_feat_from_BEV, τ0)`，输出 **K 个 residual trajectory**（每条 shape `(6, 2)`）；
- 训练时 residual ∈ \[-2, 2\] m clip；推理时 `τ_i = τ0 + residual_i`（在结构化 candidate 之外额外产生 8 条）
- 参数量 ~1 M；冻结 backbone + planning_head

**Risk/Utility head**：

- 输入 `(scene_feat, τ_candidate)`
- 输出 3 个标量：
  - `s_pdms ∈ [0, 1]`：预测该 candidate 的 PDMS proxy
  - `s_col ∈ [0, 1]`：预测该 candidate 的碰撞概率
  - `s_ep ∈ [0, 1]`：预测 ego progress utility
- 结构：3 层 MLP d_hidden=256
- 参数量 ~300 K

**训练数据构造**：

对 `train` split 所有存活帧：

- **Positive candidates**：从 `teacher_pool` 里检索到的 safe-replay 轨迹（label `s_pdms` 高、`s_col` 低）
- **Negative candidates**：把同一帧在 `attack` 回合里最终导致碰撞的 `planned_traj` 做 "candidate reconstruction"（label `s_col` 高、`s_pdms` 低）
- **Self candidates**：对 base `τ0` 加结构化扰动，**在 HUGSIM 上跑 2 秒短 rollout**（不做全程）得到 `pdms / col / progress` 真值（这是 MPA-lite 主要的在线仿真调用，用 `sim/utils/score_calculator.py:step_score` 的未来 2s 前瞻子集）

**算力预估锁死（硬点 3：分 3-A benchmark + 3-B 规模反推）**：

**Phase 3-A 吞吐基准（必须先做，1-2 天）**：

- 随机抽 100 个 high-risk state；固定 `K=16 或 32` 与 `horizon=8`（2s）
- 实测三件事：
  1. 单 candidate 2s 打分 wall-clock（含渲染、UniAD 前传、score 计算）
  2. Batch 并行效率（8 candidate 同时跑 vs 串行）
  3. 场景切换 / `scene.ply + ground.ply` 加载开销
- 输出 `results/phase3_cost_profile.json`，含每秒可处理 state × candidate 的吞吐率

**Phase 3-B 规模反推（基于 3-A 实测，按预算决定）**：

**强制前置**：`phase3_cost_profile.json` 不存在 → 不允许写 `phase3_scale_decision.json` → 更不允许开始大规模打分。这是 Phase 3 的唯一入口，防止回退到 v2.1 的"先拍预算再希望跑完"。

- 目标预算：**≤ 5 wall-clock days on 8 × A40**（给训练与 fallback 留空间）
- 候选变体（K_train 恒为 32，不可变）：
  - 30k × 32 = 96 万 candidate eval
  - 20k × 32 = 64 万
  - 10k × 32 = 32 万（保底）
- 按 3-A benchmark 的实测吞吐（`state_per_sec_K32`）反向选定最终 `N_state`，写入 `results/phase3_scale_decision.json`；**K_train 始终为 32，不参与预算调节**
- **保底假设**（若 benchmark 显示吞吐极低）：至少跑 10k × 32 = 32 万 candidate（仍够训练 risk head）

**v2.1 估算误差说明**：原写 `30k × 16 × 2s ≈ 96 万`（算术错误，应为 48 万）；`3.3 GPU-day` 偏乐观，按 100ms × 8 step × 8 并行换算实际约 8-10 GPU-day。v2.2 改为 benchmark-driven，不再使用静态估算。

**Loss**：

$$\mathcal{L}_{\text{MPA}} = \text{BCE}(s_{\text{col}}, y_{\text{col}}) + \text{MSE}(s_{\text{pdms}}, y_{\text{pdms}}) + \text{MSE}(s_{\text{ep}}, y_{\text{ep}}) + 0.1 \cdot \text{Hinge}(s_{\text{pdms}}, s_{\text{pdms}}^{\text{negative}})$$

Hinge 项强制 positive candidate 的 `s_pdms` 高于 negative。

**推理（HUGSIM 客户端改动） · 两阶段选择（工程 4）**：

在 `ad_clients/UniAD_SIM/tools/closeloop/e2e.py` 的 `plan_traj = ...` 之后挂 MPA-lite hook：

```python
tau0 = plan_traj  # (6, 2) ego系
# ── candidate 构造 ──
if scene_id in train_scenes:
    retrieval_mode = "same_scene"      # seen
else:
    retrieval_mode = "faiss_global"    # unseen; 带 fallback
candidates = build_candidates(
    tau0, scene_feat, retrieval_mode=retrieval_mode,
    K=16, memory_bank=global_memory_bank_or_none,
)
# ── 打分 ──
scores = risk_head(scene_feat, candidates)  # (K, 3): s_pdms, s_col, s_ep

# ── 两阶段选择 ──
# Stage 1: 过滤高碰撞概率候选
mask = scores[:, 1] < theta_col            # θ_col 从 val split 校准（见下）
filtered = candidates[mask]
filtered_scores = scores[mask]

# Stage 2: 在剩余候选里按 utility 排序
if len(filtered) == 0:
    final = candidates[scores[:, 1].argmin()]    # fallback: 选 s_col 最低
else:
    utility = filtered_scores[:, 0] + lam * filtered_scores[:, 2]  # s_pdms + λ · s_ep
    final = filtered[utility.argmax()]

send_to_env(final)
```

- **`θ_col` 校准**：在 val split 上做 ROC 分析，选让 collision rate 不升但 PDMS 提升的阈值；初值 `θ_col = 0.3`；单独 `results/theta_col_calibration.json`
- **`λ`（progress 权重）**：初值 0.3；ablation 扫 `{0, 0.1, 0.3, 0.5, 1.0}`
- **base `τ0` 最低权重保护**：若 `filtered` 中 `τ0` 被过滤掉，但 `τ0` 的 `s_col < 0.5`，则**强制把 `τ0` 塞回 filtered**（防 risk head 学歪整体否决 base）

**新增/改动代码**：

- `posttrain/mpa_lite/throughput_benchmark.py`（~120 行，Phase 3-A）
- `posttrain/mpa_lite/candidate_generator.py`（~220 行，含 seen/unseen retrieval 分支）
- `posttrain/mpa_lite/memory_bank.py`（~200 行，FAISS IVF-PQ 构建 + 查询 + fallback）
- `posttrain/mpa_lite/adapter.py`（~180 行）
- `posttrain/mpa_lite/risk_head.py`（~150 行）
- `posttrain/mpa_lite/train_mpa.py`（~400 行）
- `posttrain/mpa_lite/two_stage_selector.py`（~100 行，两阶段选择 + θ_col 校准）
- `posttrain/mpa_lite/inference_hook.py`（~150 行）
- `ad_clients/UniAD_SIM/tools/closeloop/e2e.py`：插入 hook（~40 行修改，含 seen/unseen 判定）
- `sim/utils/score_calculator.py`：暴露 `step_score(env_state, horizon_steps=8)` 供 2s 前瞻打分（~150 行新增）

**算力（benchmark-driven，非静态估算）**：

| 子阶段 | 算力 | 时间 |
|--------|------|------|
| Phase 3-A throughput benchmark | 8 × A40 | **1-2 天** |
| Phase 3-B 候选打分（按 3-A 反推规模）| 8 × A40 | **3-5 天** |
| Adapter + Risk head 训练 | 8 × A40（冻结 base） | **1-2 天** |
| Memory Bank (FAISS IVF-PQ) 构建 | CPU | **0.5 天** |
| θ_col / λ 校准 | 2 × A40 | **0.5 天** |
| **合计** | — | **6-10 天** |

与 v2.1 的"~2 天"相比，本版诚实给出 benchmark-driven 的区间（6-10 天），与 8 × A40 真实吞吐吻合。

**预期收益**（分两档，符合 rerank 类方法的常见收益量级）：

- **稳健增益目标**：PDMS +0.02~0.05，碰撞率额外下降 5~15%
- **强结果目标**：PDMS +0.05+，碰撞率再 -15~25%
- 主卖点：不重训 base 模型，部署即插即用，8 × A40 可重复

**相对 DriveDPO / Hydra-MDP 的优势**：

1. 候选数 K = 16~32 vs DriveDPO 的 8192 → **计算量降 200×**
2. 不需要 anchor vocabulary 的 k-means（避免 vocab 对对抗分布 overfit）
3. 与闭环 HUGSIM 原生兼容（不依赖 NAVSIM 的 pseudo-simulation 协议）
4. 在 A 之上增量构建，消融清晰

**风险**：

- Risk head 若学歪，可能把 base `τ0` 直接否决 → 设置 `τ0` 最低保留权重 0.2
- 结构化 candidate 在 corner case（如 lane cut-in）覆盖不全 → safe-replay 检索补

---

### 方案 C-lite ｜ 缩小版 Hydra 多教师蒸馏（补充 · **升级路径**，需 gate 触发）

**定位**：**非默认方案**；只有在 §5.1 的 gate U1-U5 **全部**满足时才执行。作为 MPA-lite 的 argmax-policy 对照，证明"分类式打分"在 HUGSIM 上比"rerank"更/不更强。

**和 MPA-lite 的关系**：MPA-lite 用"少量 candidate + risk head rerank"，C-lite 用"256 anchor + multi-score prediction + argmax"。二者是**互补对照**，不是冗余。

**关键缩小**：

- anchor vocab：**K = 256**（非 8192）
- 只在 **high-risk frame 子集（30k）** 上打分
- 打分不跑 full HUGSIM 闭环，只跑 **2s 前瞻**（同 MPA-lite）
- 总评估量：30k × 256 = **768 万次**（v1 的 2.87 亿 → 1/37）

**Anchor vocab 构建**：

- 在 train split 的所有 `planned_traj_lidar (6, 2)` 上做 k-means，K=256
- 去重 + 合并近似 anchor（余弦相似度 > 0.98 合并）
- 输出 `anchors_256.pt`

**Multi-head 分数预测**：

- 在 UniAD planning head 末端加 **5 个并行 MLP**：`nc_head, dac_head, ttc_head, c_head, ep_head`
- 每个 head 输出 `R^256`（对 256 个 anchor 的 sigmoid 分数）
- Label：来自高风险帧子集打分结果

**Loss**：

$$\mathcal{L}_{\text{C-lite}} = \text{BCE}(\hat\tau \text{ classification}) + \sum_{m \in \{nc, dac, ttc, c, ep\}} \text{BCE}(\hat{s}_m, s_m^{\text{GT}})$$

**推理**：`PDMS_pred(a_i) = w_nc · s_nc(a_i) · w_dac · s_dac(a_i) · ... `，`argmax` 选 anchor 输出。

**新增/改动代码**：

- `scripts/phase4/build_anchor_256.py`（~100 行）
- `scripts/phase4/score_anchors_highrisk.py`（~300 行）
- `ad_clients/UniAD_SIM/projects/mmdet3d_plugin/uniad/dense_heads/hydra_planning_head_lite.py`（~400 行）
- `scripts/phase4/finetune_C_lite.py`（~250 行）

**算力（benchmark-driven，**必须在升级前实测**）**：

- **U5 前置条件**：使用 Phase 3-A 的 `phase3_cost_profile.json` 实测吞吐，反推 `30k × 256 = 768 万 candidate eval` 的 wall-clock；**若估算 > 2.5 wall-clock days on 8 × A40，U5 判定失败，不得升级**（§5.1 见）
- v2.1 的估算"2 天"乐观，按 Phase 3 同口径（100ms × 8 step × 8 并行）重算实际 ≈ 8-10 天；这种量级直接吞掉 W7-W8
- **若 U5 通过**：anchor 打分 2-3 天 + 训练 2 天 = **~4-5 天**
- **若 U5 不通过**：即使 U1-U4 全满足也不升级，回落到 E-lite

**期望**：PDMS +0.05~0.10；相对 A+MPA-lite 的优势主要看 argmax policy 是否更稳。

---

### 方案 E-lite ｜ 冻结感知的低维 Offline IQL（补充 · **Phase 4 默认方案**）

> **[Ego-NPC 审计结论]** E-lite reward 成分已确认安全：nc/dac/ttc/c/pdms 全部基于 ego 规划轨迹评价（score_calculator.py），collision 只检测 ego-NPC 和 ego-background，rc 为 ego route completion。必须排除 `npc_metrics`（eval.json 中可能存在）和 `collision_type == npc_npc`（当前 env 不检测，不会出现）。

**定位**：**Phase 4 的默认路径**（满足 §5.1 gate G1-G3 即执行）。证明"闭环对抗数据 + offline RL"这条路径也有贡献；作为 MPA-lite 的另一个对照，同时算力风险最低（2-4 × A40 即可）。

**关键缩小**（v1 E 的主要差异）：

- **冻结 backbone + BEV encoder + perception head**
- 不做 pixel-to-control RL
- **动作空间 = 2-D `(acc, steer_rate)`**（直接来自 `infos.pkl`，无坐标系歧义）
- **状态空间 = 低维 planning state**：BEV-pooled feature (256-d) + ego_state (10-d) + command (3-d one-hot) = 269-d
- 算法：**IQL**（Kostrikov et al., ICLR 2022），不用 CQL（训练更稳）

**Replay Buffer**：

- 从 cache 构建 `(s_t, a_t, r_t, s_{t+1}, done_t)`
- `r_t_raw = 10·nc + 5·dac + 3·ttc + 2·c + 1·Δrc − 20·collision`（terminal penalty 已从 -100 降至 -20，见 §0.1bis E3）
- **Reward normalization / clipping（工程 3 · 必做）**：
  - 先对全 buffer 的 `r_t_raw` 做**离线一次性预计算** mean/std（`fit(all_raw_rewards)`），**不用在线 running stats**（消除遍历顺序依赖）
  - 然后 `r_t_norm = (r_t_raw − μ) / (σ + 1e-6)`，再 clip：`r_t = clip(r_t_norm, -10, 10)`
  - 原因：terminal -100 原始值比 per-step reward 量级大 50×，直接进 Q-learning 会让 value function 全部学终止状态，policy 退化到 "一直刹车避碰撞"
  - Ablation：`w/o clip` / `w/ clip only` / `w/ norm + clip`（必做）
- `done_t` = `t == collision_step` 或 `t == total_sim_steps - 1`
- 总 transitions ≈ 280k（可接受）

**IQL 训练**：

$$V(s) = \text{Expectile}(Q(s, a), \tau=0.7); \quad Q \leftarrow r + \gamma V(s'); \quad \pi \leftarrow \arg\max_\pi \mathbb{E}[\exp(\beta(Q-V)) \cdot \log \pi(a|s)]$$

- `τ = 0.7`（expectile），`β = 3.0`（advantage temperature），`γ = 0.98`
- 两个 MLP：`Q(s, a): R^{271} → R` 与 `π(a | s): R^{269} → R^{2 × 2}`（高斯 mean/std）
- 参考实现：[tinkoff-ai/CORL](https://github.com/tinkoff-ai/CORL) 的 IQL 单文件版本

**与 base policy 融合**：

- 推理时 `(acc, steer_rate) = π_IQL(s)` **或** `π_IQL(s)` 作为 residual 加到 `traj2control(τ0)` 的输出上（residual action，clip 到 ±20%，且设最小绝对 clip floor：acc ±0.05、steer_rate ±0.02，防止 base_ctrl 接近 0 时 residual 被压到无修正能力）

**新增/改动代码**：

- `scripts/phase4/build_replay_buffer.py`（~200 行）
- `posttrain/offline_rl_E/iql_trainer.py`（~350 行，基于 CORL）
- `posttrain/offline_rl_E/inference_hook.py`（~100 行）

**算力**：2-4 × A40 × 2-3 天（只训低维 MLP，其余全冻结）。

**期望**：PDMS +0.03~0.08，对抗碰撞率 -10~20%。风险最低。

---

### Future Work（不进入主线论文实验）

以下三条在 8 × A40 48GB 下**风险过高 / 工程量过大 / 调参周期过长**，只在论文 "future work" 段提及：

| 方案 | 不做的原因 |
|------|-----------|
| Full DriveDPO（K=8192 anchor vocab + NAVSIM 级打分） | 2.87 亿次 candidate eval；且 NAVSIM v2 是 pseudo-simulation，其 PDMS 90.0 外推到 HUGSIM 闭环无保证 |
| RAD-style 在线 RL（PPO/GRPO on pixel observation） | 按 v1 估算需 16 × A100 或 8 × H100；A40 带宽 36% 于 A100，pixel RL 不稳、易发散；工程量 ~2 月 |
| AD-R1 世界模型 critic | 依赖 D 已稳，且 world model 准确度是硬瓶颈；算力 + 调试门槛过高 |
| waymo / kitti360 / pandaset 跨数据集泛化 | 本轮论文先把 nuScenes+HUGSIM 对抗后训练做扎实；仅做零迁移验证作为未来点 |

---

## 四、总体实验矩阵（论文主表）

**严格只做这 6 组 + 1 组条件触发**：

| 实验编号 | 配置 | base model | 预期贡献 |
|----------|------|-----------|----------|
| E1 | UniAD 预训权重 | UniAD | baseline |
| E2 | VAD 预训权重 | VAD | baseline |
| E3 | G-revised on UniAD | UniAD | pipeline sanity + post-training 有效性 |
| E4 | A (B+ Replay-SFT) on UniAD | UniAD | 第一条主线结果 |
| E5 | **A + MPA-lite** on UniAD（**主方法**） | UniAD | 主创新 |
| E6 | A on VAD + MPA-lite on VAD | VAD | 主方法跨模型泛化 |
| E7 | Phase 4 产出（按 §5.1 决策树）：默认 **A + E-lite**；gate 触发升级为 **A + C-lite**；cut 时 E7 不存在 | UniAD | 补充对照（可为空） |

**不跑 LTF 训练，只做 zero-shot 评测**（算力优先给 UniAD / VAD）。

**VAD 范围限定**：VAD 只做 E4（A）+ E5（A + MPA-lite）的复现验证，证明跨模型泛化即可。**不为 VAD 单独开 E-lite / C-lite / G-revised 补线**，算力全部省下留给 UniAD 主线 ablation。

**主表的论文写法**：

- E7 存在（E-lite）：强调 "rerank vs offline-RL" 对照
- E7 存在（C-lite）：强调 "rerank vs argmax-classification" 对照
- E7 空缺（cut 分支）：主表只到 E6，在 future work 明确说明"C-lite / E-lite 留待更多算力后对比"

### Ablation table（仅 UniAD，跑在 val split）

**核心 ablation（必做，最多 4 组，直接支撑论文主张）**：

| Ablation | E5 变体 | 论文意义 |
|----------|--------|---------|
| Teacher source (A) | adv_survival-only / cross_model-only / ego_shield-only / mix | 证明混合 teacher 优于单一来源 |
| MPA-lite retrieval | structured-only vs global memory bank（主表） | 证明 retrieval 的边际贡献 |
| MPA-lite K | 16 vs 32 | 证明 K 选择的 trade-off |
| MPA-lite w/wo risk head | adapter-only vs adapter+risk head | 证明 risk head 的必要性 |

**可选 ablation（有余力再做，否则放附录或 future work）**：

| Ablation | E5 变体 | 优先级 |
|----------|--------|--------|
| NPC difficulty mix | passive(idm) 10% / 20% / 30% | 低（只评测不重训，1h 可出） |
| Control aux loss | w/wo `(acc, steer_rate)` | 低（需重训，投入产出比差） |
| E-lite reward（如有）| w/o clip / clip only / norm+clip | 仅当 Phase 4 走 E-lite 时 |
| Same-scene retrieval | same-scene vs global | 仅附录（val/test 本就是 unseen） |

### Split 专项报告

- By adv level：按 `adv_level_vocab.json.whitelist` 的 4 档 `{idm, attack, standard, mild}` 分别报 PDMS / collision rate / hdscore / route_completion（`aggressive` 磁盘仅 3 回合，合并进 `attack` 桶或独立标注但不作为 primary metric 列）
- By seen-vs-unseen scene：train_scenes / val_scenes / test_scenes 三档
- By collision type：`ego_npc / ego_static` 两档（来自 `infos.collision_type`；npc_npc 为保留空桶，当前 env 不检测，不作为主分组）

---

## 五、Staged Roadmap（8 周计划，8 × A40）

```mermaid
flowchart LR
    p0["Phase 0\n审计+Cache+Split\n1周"] --> p1
    p1["Phase 1\nG-revised\n1周"] --> p2
    p2["Phase 2\nA Replay-SFT\n2周"] --> p3
    p3["Phase 3\nMPA-lite 主创新\n2周"] --> p4
    p4["Phase 4\n可选C-lite或E-lite\n1周"] --> p5
    p5["Phase 5\nAblation+论文\n1周"]
```

| 周 | 任务 | 产出 |
|----|------|------|
| W1 | Phase 0：audit + cache 重构 + split_manifest | `audit_failed.json` 清零；cache ≤ 4 GB 元数据 + 可选 358 GB BEV 特征 |
| W2 | Phase 1：G-revised | val PDMS +0.02~0.05（sanity 通过） |
| W3-4 | Phase 2：A（EgoSafetyShield replay + 磁盘 teacher 提取 + UniAD 微调） | val 对抗碰撞率 -30%，UniAD 权重 checkpoint |
| W5 | Phase 3-A：throughput benchmark + 规模决策 | `phase3_cost_profile.json` + `phase3_scale_decision.json` |
| W6 | Phase 3-B：候选打分 + adapter + risk head + θ_col 校准 | val PDMS +0.05 over A |
| W7 | Phase 4：**按 §5.1 硬门槛决策树**执行 E-lite / C-lite / cut | 补充对照结果（或 0） |
| W8 | Phase 5：VAD 补跑 + ablation + test split 评测 + 论文表 | 主表 E1-E7 + ablation |

### 5.1 Phase 4 硬门槛决策树（在 W6 结束时判定）

**判定时点**：W6 结束（Phase 3 MPA-lite 在 val split 完成评测）。判定结果三选一，**不允许"待定 / 视情况"**。

```mermaid
flowchart TB
    decide["W6 结束<br/>读取 MPA-lite val 指标"]
    cut_check{"Cut gate 任一命中?"}
    upgrade_check{"Upgrade gate 全部命中?"}
    default_check{"Default gate 全部命中?"}
    cut_result["方案 CUT<br/>整个 Phase 4 取消<br/>W7 并入 VAD + ablation"]
    clite_result["方案 C-lite<br/>升级 argmax-policy 对照"]
    elite_result["方案 E-lite<br/>默认低维 IQL 对照"]
    none_result["回退：只做 VAD + ablation"]

    decide --> cut_check
    cut_check -->|yes| cut_result
    cut_check -->|no| upgrade_check
    upgrade_check -->|yes| clite_result
    upgrade_check -->|no| default_check
    default_check -->|yes| elite_result
    default_check -->|no| none_result
```

**Cut gate（任一命中即 cut）**：

- **C1**：W6 结束时 Phase 3 MPA-lite 尚未完成训练或 val 评测
- **C2**：MPA-lite 的 val PDMS 改善 < 0.02（相对 A） — 主创新未立住，应把时间投入挽救主线
- **C3**：W7 开始时仍需修 P0 / P1 基础设施 bug（`score_calculator.step_score`、`closed_loop.HugsimCloseloopRunner`、cache 加载等）

**Upgrade gate（全部满足才升级 C-lite）**：

- **U1**：MPA-lite 的 val PDMS 改善 ≥ **+0.06**（相对 A） — 证明 candidate-rerank 范式有价值，值得做 argmax 对照
- **U2**：W6 结束时硬件预算仍有 **8 × A40 × ≥ 4 天**可用（C-lite 打分约 2 天 + 训练 2 天）
- **U3**：`sim/utils/score_calculator.py:step_score()` 已通过 Phase 3 的实际调用验证稳定（复用接口给 C-lite 打分）
- **U4**：anchor k-means 在 val split 上的 in-cluster MSE < **0.3 m**（若 vocab 聚类质量太差，升级无益）
- **U5（硬点 4 · 实测吞吐 gate）**：基于 `phase3_cost_profile.json` 实测吞吐，外推 `30k × 256` 的总 wall-clock；**若 `T_clite > 2.5 wall-clock days on 8 × A40`，则即使 U1-U4 满足也不得升级**。计算方法：
  - 从 `results/phase3_cost_profile.json` 读 `state_per_sec_K32`（每秒完成多少个 state 的全 K=32 候选打分，8 卡并行）
  - 外推 K=256 吞吐：`state_per_sec_K256 = state_per_sec_K32 / (256 / 32)`（线性外推）
  - 计算：`T_clite = 30000 / state_per_sec_K256 / 86400`（wall-clock days）
  - 若 `T_clite > 2.5`（即 8 卡并行下墙钟时间超 2.5 天），gate 判定失败，回落 E-lite
  - 若接近边界（2.5-3.5 天），可降到 `20k × 256` 或 `30k × 128` 再判一次；仍不过即降级

**Default gate（全部满足才跑 E-lite）**：

- **G1**：Phase 3 MPA-lite 已成立（val PDMS 改善 ≥ **+0.03** 相对 A）
- **G2**：W6 结束时 Phase 3 已出 val 结果（不能 W7 才出）
- **G3**：W7 至少还有 **2 × A40 × 2 天**可用（E-lite 只训低维 MLP，用不上全部 8 × A40）

**决策优先级**：`cut > upgrade > default`。即只要 cut gate 命中就 cut，即使 upgrade gate 也同时命中也 cut（说明主线实际不稳，不值得再开 C-lite）。

**若三个 gate 都不满足**（罕见，但可能）：只做 VAD + ablation，记为"Phase 4 空缺 + 主论文仅 E1-E6"。

---

## 六、基础设施改动清单（精简）

### 6.1 必改

| 文件 | 改动 | 行数 | 用途 |
|------|------|------|------|
| `sim/hugsim_env/envs/hug_sim.py` | `step()` 返回 `info['reward_components'] = {nc, dac, ttc, c, delta_rc}`；新增 `step_score()` 入口 | ~80 | MPA-lite + E-lite |
| `sim/utils/score_calculator.py` | 新增 `step_score(env_state, horizon=8)` 做 2s 前瞻打分 | ~150 | MPA-lite / C-lite 候选打分 |
| `closed_loop.py` | 重构为 `HugsimCloseloopRunner` 类，暴露 `reset / step / close`；支持写 `ego_shield_corrected_traj` 与 `ego_shield_corrected_flag`（**ego 侧修正，非 NPC shield**） | ~200 | 所有方案 |
| `workdir/adversarial_impl/plan_adversarial.py` | [NPC 模块，不再用于 ego teacher] 原计划写磁盘日志已取消 | 0 | — |
| `ad_clients/UniAD_SIM/tools/closeloop/e2e.py` | 插入 MPA-lite inference hook 开关 | ~30 | E5 推理 |

### 6.2 新增目录

```
HUGSIM_PostTrain/                       # 项目根 /home/huakanghui/code/HUGSIM_PostTrain/
├── scripts/                            # 可执行脚本
│   ├── phase0_pre/                     # Phase 0-Pre
│   ├── phase0_a/                       # Phase 0-A 审计
│   ├── phase0_bc/                      # Phase 0-B Cache + Phase 0-C Split
│   ├── phase1/                         # Phase 1 G-revised
│   ├── phase2/                         # Phase 2 Replay-SFT
│   ├── phase3/                         # Phase 3 MPA-lite
│   ├── phase4/                         # Phase 4 Gate + E/C-lite
│   └── eval/                           # 统一评测
├── posttrain/                          # 核心 Python 包
│   ├── data/                           # Dataset + cache 相关
│   ├── baseline_G/                     # G-revised
│   ├── replay_sft_A/                   # 方案 A 训练
│   ├── mpa_lite/                       # 主方法
│   ├── hydra_lite/                     # C-lite（可选）
│   ├── offline_rl_E/                   # E-lite（可选）
│   └── eval/                           # 评测协议
├── modified_src/                       # 从 HUGSIM 复制并修改的文件
├── audit/                              # Phase 0 输出目录
├── cache/                              # Phase 0-B 输出
├── teacher_pool/                       # Phase 2 产出
└── results/                            # 评测 CSV + summary.md
```

### 6.3 依赖

- 已有：`hydra-core`、`mmdet3d`、`mmdet`
- 新增：
  - `wandb`（训练日志，强烈推荐）
  - `decord` 或 `torchvision>=0.15`（高效视频随机访问）
  - `parquet` 支持（`pyarrow`）

### 6.4 算力分配

| Phase | 硬件 | 时间 |
|-------|------|------|
| Phase 0 | CPU 为主 + 1 GPU 抽样 | 2-3 天 |
| Phase 1 G-revised | 8 × A40 | 1 天 |
| Phase 2 A（含 B+ 自适应 replay）| 8 × A40 | 3-4 天 |
| Phase 3 MPA-lite（含候选打分） | 8 × A40 | **6-10 天**（benchmark-driven，以 §MPA-lite 详细段为准） |
| Phase 4-默认 E-lite | 2-4 × A40（其余卡并行投给 Phase 5）| 2-3 天 |
| Phase 4-升级 C-lite（gate 触发时）| 8 × A40 | 4 天 |
| Phase 4-cut（gate 命中时）| 0（预算全部转 Phase 5）| 0 |
| Phase 5 ablation + VAD | 8 × A40 | 5-7 天（若 Phase 4 cut 则 +2 天） |

**总计**：约 **4-5 周实际 GPU 占用**（Phase 3 按 benchmark-driven 口径上调），落在 8 周日历内可完成；Phase 4 分支切换后总量不超预算。

---

## 七、评测协议（严格统一）

**主指标**：PDMS（全 split 平均）、碰撞回合比例、hdscore (= PDMS × rc)、route completion。

**次指标**：`eval.details` 的 NC / DAC / TTC / C 子分量平均。

**必做 split**（回合规模从 `adv_level_vocab.json.whitelist` 与 `split_manifest.json` 自动统计，禁止手写乘法）：

- **val**：31 scenes × 4 adv_level × 3 ad_model = **372** 回合（用于 Phase 1-4 的调参）
- **test**（hold-out）：30 scenes × 4 adv_level × 3 ad_model = **360** 回合（只在最后一次用于论文最终数字）
- 若 `adv_level_vocab.json.whitelist` 变化，上述数字自动更新；**所有回合规模、评测规模、主表行数均由 `split_manifest.json` 程序化统计生成**，不手动维护

**必做分组表**（每组 E1-E7 都要给）：

1. By `adv_level ∈ adv_level_vocab.whitelist = {idm, attack, standard, mild}`（`aggressive` 合并或独立标注但不作为 primary metric）
2. By `scene_category`（城市 / 郊区，nuScenes 原生 tag）
3. By `collision_type ∈ {ego_npc, ego_static}`（npc_npc 为保留空桶，当前 env 不检测，不作为主分组）

**必做 model-specific 原则**：

- UniAD 的 post-training 只用 UniAD 自己产出的回合 + EgoSafetyShield replay（cross_model_best 除外——该 teacher 类型本身就跨模型）
- VAD 的 post-training 只用 VAD 自己产出的回合 + EgoSafetyShield replay
- **不混 UniAD / VAD / LTF teacher**（cross_model_best 是唯一的跨模型 teacher，但仍然使用目标 AD 模型的帧索引）

**报告格式**：

- `results/{exp_id}/results.csv`（一行一回合）
- `results/{exp_id}/summary.md`（表格 + 分组对比）
- `results/comparison_main.csv`（主表）

---

## 八、风险与注意事项

1. **Phase 0 审计未过前不得训练**：planned_traj 维度与坐标系混淆一旦进入 trainer，结果全部无意义。
2. **teacher 必须经筛选**：有碰撞 / rc<0.8 的 teacher 轨迹直接弃用，禁止 "teacher 也死了但动作好看就用"。所有 teacher 必须是 ego 轨迹，禁止使用 NPC 侧 shield/guard 修正轨迹。
3. **NPC=IDM 条件 teacher 降权**：weight=0.3，总占比上限 20%（NPC=IDM 是低挑战度场景，非好 teacher）。
4. **label 坐标系不得混用**：ego/LiDAR (6, 2) vs global (5, 3) — 每个方案显式声明（§1.4 表）。
5. **Scene-based split 强制**：Phase 0-C 写入 `split_manifest.json` 后，所有 loader 必须从 manifest 读取，禁止自己切分。
6. **MPA-lite 推理开销**：K_infer=16 × risk head 前向约 5ms，HUGSIM 单步 200ms，总延迟可接受；**若仍不达标，K_infer 降到 8**。
7. **Model-specific 原则**：主表不混 AD 模型的 teacher；multi-policy pool 只作 ablation。
8. **结果数字外推保守**：我们不承诺 DriveDPO 级 PDMS 90.0；HUGSIM 闭环 base 在 0.4-0.5 水平，本方案目标 **A 后 0.55-0.60 / A + MPA-lite 后 0.60-0.65**，对抗碰撞率 -40~60%。
9. **不缓存原图** = 视频解码是训练带宽瓶颈：如果 I/O 压力大，先抽到 JPEG shard；极端情况下退而只训 `feat_bev/` 缓存（冻结 backbone）。
10. **可复现性**：每个 phase 的输出 checkpoint + cache hash 写入 `results/{exp_id}/version.json`；方便消融对齐。
11. **Phase 4 决策必须按 §5.1 gate 判定，不允许拖延**：W6 结束时读 val 指标后立即决定 cut / upgrade / default；禁止"先看看"把 W7 半途换方案。cut 分支下 W7-W8 全部投入 VAD + ablation + test split 评测。
12. **自适应补齐权重上限 15%**：adaptive_cross_model / pre_collision_best 类补齐 teacher 可靠性低于 adversarial_survival / cross_model_best / ego_shield_corrected，样本权重必须 clip；各类 `teacher_quality_flag` 可单独关掉做 ablation。
13. **label_starved key 必须记录**：如果某 key 补齐后仍 `N_safe < 3`，训练时 weight=0 但**要在评测时专门报告这部分场景的指标**——它们是方法的硬极限。
14. **adv_level 硬编码禁止**（硬点 2 衍生）：代码里**不得**出现 `{"idm", "mild", "standard", "aggressive", "attack"}` 这类字面量列表；所有 adv_level 使用必须 `json.load(audit/adv_level_vocab.json)['whitelist']`。违反此规则的 PR 必须 reject。磁盘上 `aggressive = 3 回合` 已确认为命名残留，不进入主流程。
15. **MPA-lite retrieval 主表与 ablation 分层**（硬点 5 衍生）：
    - **主表仅保留两行**：`MPA-lite (global memory bank retrieval)` 为**主指标**；`MPA-lite (structured-only)` 为**对照**
    - **ablation / 附录**：`MPA-lite (train-scene same-scene retrieval)` — 仅用于证明 retrieval 上限，不进主表
    - 理由：same-scene retrieval 本质不是 primary evaluation（val/test 全是 unseen scene），放主表会误导读者以为 val/test 能查同 scene teacher
    - 主表两行差异 > 5% PDMS 时要在文字讨论里解释原因；否则说明 retrieval 贡献可疑
16. **Phase 3-A benchmark 不得跳过**（硬点 3 衍生）：任何基于 v2.1 "3.3 GPU-day" 静态估算的工期 commit 一律作废；Phase 3-B 的 `N_state` 选定（K_train 恒为 32）必须附 `results/phase3_cost_profile.json` 证据（口径为 `state_per_sec_K32`）。若 benchmark 显示 30k 无法在 5 wall-clock days on 8 × A40 内完成，允许自动降到 20k 或 10k，不需要再次审批。
17. **C-lite U5 吞吐 gate 是硬门槛**（硬点 4 衍生）：即使 U1-U4 全满足，若 `T_clite > 2.5 wall-clock days on 8 × A40` 仍禁止升级；宁可 Phase 4 走 default E-lite 也不可压缩 W7-W8 的训练/评测时间。
18. **E-lite reward 必须先 normalize 再 clip**（工程 3）：`-100` 量级的 terminal penalty 绝对不能直接进 Q-learning；已在 §方案 E-lite 写死为**离线全 buffer 预计算 mean/std normalize** + clip ±10（不使用 running update，消除遍历顺序依赖）。若做 ablation 发现 `w/o clip` 版本碰撞率反而更低，要当作训练 bug 排查而不是结论。

---

## 九、Go / No-Go 条件与实现顺序

### 9.1 项目级 Go / No-Go 判定

整个项目"能否继续做论文主线"只看以下三个层级：

| 判定 | 条件 | 行动 |
|------|------|------|
| **Go** | Phase 0 通过 + E3 相比 E1 有稳定小提升 + E4 相比 E1 至少有明确碰撞率下降 | 继续主线 E5/E6/E7 |
| **Strong Go** | E5 相比 E4 有 PDMS ≥ +0.03 **或** collision 再降 ≥ 10% | MPA-lite 主线已成立，可冲 E6 + E7 |
| **No-Go / 收缩** | Phase 0 坐标回退失败且 teacher rerun 成本明显超预算 **或** E4 立不住 **或** Phase 3 benchmark 显示 MPA-lite 超出 10 天 | 不再纠缠 C-lite，直接收缩为 G-revised + A + E-lite + VAD transfer（仍可成一篇完整论文） |

### 9.2 代码实现顺序（先证伪、再扩展）

文件实现**严格按以下顺序**，不得颠倒。Phase 3 的任何代码不该在 Phase 0/2 稳定前开始。

| 序号 | 文件 | 对应 Phase | 验证条件 |
|------|------|-----------|---------|
| 1 | `scripts/phase0_pre/runtime_dump.py` | Phase 0-Pre | 120 回合 raw dump 完成 |
| 2 | `scripts/phase0_a/audit.py` | Phase 0-A | `audit_failed.json` 清零 |
| 3 | `audit/adv_level_vocab.json` | Phase 0-A | whitelist = {idm, attack, standard, mild} 确认 |
| 4 | `audit/label_recovery_policy.json` | Phase 0-Pre | mode 判定完成 |
| 5 | `cache/split_manifest.json` | Phase 0-C | scene-based split 通过不变量检查 |
| 6 | `cache/teacher_flag_vocab.json` | Phase 0-B | 枚举与下游一致 |
| 7 | `scripts/phase1/weighted_sft.py` | Phase 1 | G-revised val PDMS 有提升 |
| 8 | `scripts/phase2/replay_expert.py` | Phase 2 | 184 EgoSafetyShield rollouts + 磁盘 teacher 提取完成 + teacher_pool 可读 |
| 9 | `scripts/phase2/finetune_A.py` | Phase 2 | E4 碰撞率下降 |
| 10 | `scripts/phase3/throughput_benchmark.py` | Phase 3-A | `phase3_cost_profile.json` 可读 |
| 11 | `posttrain/mpa_lite/train_mpa.py` | Phase 3-B | E5 val PDMS 相比 E4 有提升 |
| 12 | `results/phase4_decision.json` | Phase 4 gate | cut / upgrade / default 三选一完成 |
