---
name: "PostTrain Phase 5: 评测 + VAD 复现 + Ablation + 论文"
overview: "最终评测阶段。包含 VAD 上复现 E4+E5、全面 ablation study、test split hold-out 评测、论文主表生成。工期约 1 周（若 Phase 4 cut 则 +2 天用于额外 ablation）。"
todos:
  - id: p5-vad-replay
    content: "在 VAD 上运行 Phase 2 (A) replay: 使用 VAD 自己的回合 + EgoSafetyShield replay + 磁盘 teacher 提取"
    status: pending
  - id: p5-vad-finetune
    content: "在 VAD 上微调 planning head (E6-A)"
    status: pending
  - id: p5-vad-mpa
    content: "在 VAD 上运行 MPA-lite (E6-MPA): 复用 adapter/risk_head 架构，重新训练"
    status: pending
  - id: p5-ablation-teacher
    content: "Ablation: Teacher source (adv_survival-only / cross_model-only / ego_shield-only / mix)"
    status: pending
  - id: p5-ablation-mix
    content: "Ablation: NPC difficulty mix (passive 10%/20%/30%)"
    status: pending
  - id: p5-ablation-K
    content: "Ablation: MPA-lite K (16 vs 32)，K=8 降为可选"
    status: pending
  - id: p5-ablation-retrieval
    content: "Ablation: Retrieval (structured-only vs global memory bank vs same-scene)"
    status: pending
  - id: p5-ablation-risk-head
    content: "Ablation: MPA-lite w/wo risk head (adapter-only vs adapter+risk)"
    status: pending
  - id: p5-ablation-ctrl
    content: "Ablation: Control aux loss w/wo"
    status: pending
  - id: p5-test-eval
    content: "Test split hold-out 评测 E1-E7（最终论文数字，只跑一次）"
    status: pending
  - id: p5-tables
    content: "生成论文主表 + 分组表 + ablation table"
    status: pending
  - id: p5-eval-protocol
    content: "实现统一评测协议: 所有指标从 adv_level_vocab + split_manifest 自动统计"
    status: pending
isProject: false
---

# PostTrain Phase 5: 评测 + VAD 复现 + Ablation + 论文

**定位**: 最终评测与论文产出阶段。
**前置**: Phase 1-4 全部完成（至少 E1-E5 已有 val 结果）。

---

## 1. VAD 跨模型复现（E6）

### 1.1 范围限定

**VAD 仅做 E4 (A) + E5 (A+MPA-lite) 的复现验证**，证明跨模型泛化即可。
**不为 VAD 单独开 E-lite / C-lite / G-revised 补线。**

### 1.2 VAD E6-A: Replay-SFT

| 步骤 | 细节 |
|------|------|
| Teacher 数据 | 使用 VAD 自己产出的 2338 回合（不混 UniAD/LTF） |
| Replay | VAD train_scenes × {attack, standard} × {ego_shield} + 磁盘 teacher 提取 |
| 微调 | VAD planning head，配置同 Phase 2 |
| 评测 | val split，VAD 专属 |

```bash
python scripts/phase2/finetune_A.py \
    --ad_model vad \
    --cache_dir cache/ \
    --teacher_pool_dir teacher_pool/ \
    --vad_ckpt /path/to/vad_pretrained.pth \
    --output_dir results/phase5_vad_A/
```

### 1.3 VAD E6-MPA: MPA-lite

- 复用 adapter / risk_head **架构**，但**重新训练**（使用 VAD 回合的打分数据）
- Memory bank 从 VAD train split teacher 构建
- theta_col / lambda 在 VAD val split 校准

### 1.4 注意事项

- **Model-specific**: VAD 的 post-training 只用 VAD 自己产出的回合 + EgoSafetyShield replay + 磁盘 teacher 提取
- **不混 teacher**: UniAD teacher 不能给 VAD 用（multi-policy pool 只做 ablation）
- **LTF**: 不训练，只做 zero-shot 评测

---

## 2. Ablation Study（仅 UniAD，跑在 val split）

### 2.1 核心 Ablation（必做，4 组，直接支撑论文主张）

| # | Ablation 维度 | 变体 | 对应实验 | 论文意义 |
|---|-------------|------|---------|---------|
| 1 | Teacher source (A) | adv_survival-only / cross_model-only / ego_shield-only / mix | E4 变体 | 证明混合 teacher 优于单一来源 |
| 2 | MPA-lite retrieval | structured-only vs global memory bank | E5 变体 | 证明 retrieval 的边际贡献 |
| 3 | MPA-lite K | 16 vs 32 | E5 变体 | 证明 K 选择的 trade-off |
| 4 | MPA-lite risk head | adapter-only vs adapter+risk head | E5 变体 | 证明 risk head 的必要性 |

### 2.2 可选 Ablation（有余力再做，否则放附录或 future work）

| # | Ablation 维度 | 变体 | 优先级 | 原因 |
|---|-------------|------|--------|------|
| 5 | NPC difficulty mix | passive(idm) 10% / 20% / 30% | 低 | 只评测不重训，1h 可出 |
| 6 | Control aux loss | w/ / w/o (acc, steer_rate) | 低 | 需重训，投入产出比差 |
| 7 | E-lite reward (如有) | w/o clip / clip only / norm+clip | 仅当 Phase 4 走 E-lite | 附录 |
| 8 | Same-scene retrieval | same-scene vs global | 仅附录 | val/test 本就是 unseen |

### 2.3 实现策略

每个 ablation 变体**只改一个因素**，其余保持 E4/E5 最优配置:

```bash
# 例: Teacher source ablation（核心 #1）
for source in adv_survival_only cross_model_only ego_shield_only mix; do
    python scripts/phase2/finetune_A.py \
        --teacher_source $source \
        --output_dir results/ablation/teacher_source_${source}/
done
```

### 2.4 Retrieval Ablation 特殊规则

| 配置 | 位置 | 说明 |
|------|------|------|
| Global memory bank | **主表** | Primary val/test 指标 |
| Structured-only | **主表** | 对照，证明 retrieval 边际贡献 |
| Same-scene retrieval | **仅可选 ablation/附录** | Train-scene sanity（证明 retrieval 上限） |

主表两行差异 > 5% PDMS 时在文字讨论里解释原因。

### 2.5 Ablation 算力

核心 4 组:
- Teacher source (#1): 需重训 → ~2 天（3 变体：adv_survival / cross_model / ego_shield）
- K / retrieval / risk head (#2-#4): 只需重评测 → ~0.5 天（共 4 变体）

可选:
- Adversarial mix ratio (#5): 只评测 → ~1 小时
- Control aux loss (#6): 需重训 → ~1 天
- E-lite reward (#7): 需重训 → ~1 天

**核心 ablation 总计**: ~2-3 天
**含可选 ablation**: ~3-5 天（可部分并行）

---

## 3. 统一评测协议

### 3.1 `posttrain/eval/protocol.py`

**主指标**: PDMS（全 split 平均）、碰撞回合比例、hdscore (PDMS × rc)、route completion
**次指标**: NC / DAC / TTC / C 子分量平均

### 3.2 必做 split

| Split | 场景数 | 回合数 | 用途 |
|-------|--------|--------|------|
| val | 31 | 31 × 4 adv × 3 ad = 372 | Phase 1-4 调参 |
| test | 30 | 30 × 4 adv × 3 ad = 360 | 最终论文数字（只用一次） |

**回合规模从 `adv_level_vocab.json` + `split_manifest.json` 自动统计，禁止手写乘法。**

### 3.3 必做分组表

| 分组维度 | 类别 |
|---------|------|
| adv_level | {idm, attack, standard, mild} (从 vocab whitelist) |
| scene_category | 城市 / 郊区 (nuScenes 原生 tag) |
| collision_type | {ego_npc, ego_static}（npc_npc 为保留空桶，当前 env 不检测，不作为主分组） |
| seen/unseen | train_scenes / val_scenes / test_scenes |

### 3.4 `scripts/eval/evaluate_all.py`

```python
def evaluate(checkpoint, split, ad_model, output_dir):
    manifest = json.load(open('cache/split_manifest.json'))
    vocab = json.load(open('audit/adv_level_vocab.json'))

    results = []
    for scene_id in manifest[f'{split}_scenes']:
        for adv_level in vocab['whitelist']:
            for ad in [ad_model]:  # model-specific
                scenario = find_scenario(scene_id, adv_level, ad)
                metrics = run_closed_loop_eval(checkpoint, scenario)
                results.append({
                    'scene_id': scene_id,
                    'adv_level': adv_level,
                    'ad_model': ad,
                    'pdms': metrics['pdms'],
                    'collision': metrics['collision'],
                    'hdscore': metrics['hdscore'],
                    'rc': metrics['rc'],
                    'nc': metrics['nc'],
                    'dac': metrics['dac'],
                    'ttc': metrics['ttc'],
                    'c': metrics['c'],
                    'collision_type': metrics.get('collision_type'),
                })

    df = pd.DataFrame(results)
    df.to_csv(f'{output_dir}/results.csv', index=False)
    generate_summary(df, output_dir)
    return df
```

### 3.5 `scripts/eval/generate_tables.py`

```python
def generate_main_table(results_dir):
    """生成论文主表 E1-E7。"""
    experiments = ['E1_uniad_pretrained', 'E2_vad_pretrained',
                   'E3_g_revised', 'E4_replay_sft',
                   'E5_mpa_lite', 'E6_vad_mpa_lite', 'E7_phase4']

    rows = []
    for exp in experiments:
        csv_path = f'{results_dir}/{exp}/results.csv'
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            rows.append({
                'Experiment': exp,
                'PDMS': df['pdms'].mean(),
                'Collision%': df['collision'].mean() * 100,
                'HDScore': df['hdscore'].mean(),
                'RC': df['rc'].mean(),
            })

    main_table = pd.DataFrame(rows)
    main_table.to_csv(f'{results_dir}/comparison_main.csv', index=False)
    main_table.to_markdown(f'{results_dir}/comparison_main.md')

def generate_group_tables(results_dir, exp_id):
    """生成分组表。"""
    df = pd.read_csv(f'{results_dir}/{exp_id}/results.csv')

    # By adv_level
    by_adv = df.groupby('adv_level').agg({
        'pdms': 'mean', 'collision': 'mean', 'hdscore': 'mean', 'rc': 'mean'
    })
    by_adv.to_csv(f'{results_dir}/{exp_id}/by_adv_level.csv')

    # By collision_type
    collision_episodes = df[df['collision'] == True]
    if len(collision_episodes) > 0:
        by_type = collision_episodes.groupby('collision_type').size()
        by_type.to_csv(f'{results_dir}/{exp_id}/by_collision_type.csv')
```

---

## 4. Test Split Hold-out 评测

### 4.1 执行规则

- **Test split 只跑一次**（用于论文最终数字）
- 所有 E1-E7 使用 val split 上选出的最优配置
- 不允许在 test 结果出来后再调参重跑

### 4.2 执行

```bash
for exp in E1 E2 E3 E4 E5 E6 E7; do
    python scripts/eval/evaluate_all.py \
        --checkpoint results/${exp}/best_checkpoint.pth \
        --split test \
        --output_dir results/${exp}/test_eval/
done
```

---

## 5. 论文主表

### 5.1 主表结构（E1-E7）

| Exp | Config | Base | PDMS | Collision% | HDScore | RC |
|-----|--------|------|------|-----------|---------|-----|
| E1 | UniAD pretrained | UniAD | -- | -- | -- | -- |
| E2 | VAD pretrained | VAD | -- | -- | -- | -- |
| E3 | G-revised on UniAD | UniAD | -- | -- | -- | -- |
| E4 | A (Replay-SFT) on UniAD | UniAD | -- | -- | -- | -- |
| E5 | **A + MPA-lite on UniAD** | UniAD | -- | -- | -- | -- |
| E6 | A + MPA-lite on VAD | VAD | -- | -- | -- | -- |
| E7 | Phase 4 (E-lite or C-lite) | UniAD | -- | -- | -- | -- |

### 5.2 Ablation Table

| Ablation | Variant | PDMS | Collision% | Delta |
|----------|---------|------|-----------|-------|
| Teacher source | adv_survival-only | -- | -- | -- |
| | cross_model-only | -- | -- | -- |
| | ego_shield-only | -- | -- | -- |
| | **mix (default)** | -- | -- | -- |
| MPA-lite K | **16 (default)** | -- | -- | -- |
| | 32 | -- | -- | -- |
| Retrieval | **global memory bank** | -- | -- | -- |
| | structured-only | -- | -- | -- |
| ... | ... | ... | ... | ... |

### 5.3 Split 专项报告

| adv_level | E1 PDMS | E4 PDMS | E5 PDMS | Delta E5-E1 |
|-----------|---------|---------|---------|-------------|
| idm | -- | -- | -- | -- |
| attack | -- | -- | -- | -- |
| standard | -- | -- | -- | -- |
| mild | -- | -- | -- | -- |

---

## 6. 可复现性

### 6.1 每个 Phase 的 version.json

```json
{
    "exp_id": "E5_mpa_lite",
    "phase": 3,
    "checkpoint": "results/phase3_mpa_lite/checkpoint.pth",
    "checkpoint_hash": "sha256:abc123...",
    "cache_hash": "sha256:def456...",
    "split_manifest_hash": "sha256:ghi789...",
    "config": {"K_infer": 16, "theta_col": 0.28, "lambda": 0.3},
    "val_pdms": 0.62,
    "timestamp": "2026-05-15T14:30:00"
}
```

### 6.2 输出目录结构

```
results/
├── comparison_main.csv          # 主表
├── comparison_main.md           # Markdown 主表
├── phase1_g_revised/            # E3
│   ├── checkpoint.pth
│   ├── eval_val.csv
│   ├── eval_test.csv            # 最终
│   ├── version.json
│   └── summary.md
├── phase2_replay_sft/           # E4
│   └── ...
├── phase3_mpa_lite/             # E5
│   └── ...
├── phase4_elite/                # E7 (if default)
│   └── ...
├── phase4_clite/                # E7 (if upgrade)
│   └── ...
├── phase5_vad_A/                # E6-A
│   └── ...
├── phase5_vad_mpa/              # E6-MPA
│   └── ...
├── ablation/                    # Ablation 结果
│   ├── teacher_source_adv_survival_only/
│   ├── teacher_source_cross_model_only/
│   ├── teacher_source_ego_shield_only/
│   ├── npc_difficulty_passive20/
│   ├── npc_difficulty_passive30/
│   ├── mpa_K8/
│   ├── mpa_K32/
│   ├── retrieval_structured_only/
│   ├── retrieval_same_scene/      # 仅附录
│   ├── risk_head_adapter_only/
│   └── ctrl_loss_without/
└── phase4_decision.json
```

---

## 7. 算力预算

| 子阶段 | 硬件 | 预计时间 |
|--------|------|---------|
| VAD replay + 训练 | 8 × A40 | 3-4 天 |
| VAD MPA-lite | 8 × A40 | 2-3 天 |
| Ablation (需重训) | 4-8 × A40 | 3-5 天 |
| Ablation (只需评测) | 1-2 GPU | 1 天 |
| Test split 评测 | 1-2 GPU | 1 天 |
| 表格生成 | CPU | 1 小时 |
| **总计** | — | **5-7 天** |
| 若 Phase 4 cut | — | **+2 天**（额外 ablation） |

---

## 8. Go / No-Go 最终判定

| 判定 | 条件 | 论文定位 |
|------|------|---------|
| **Strong paper** | E5 相比 E1 PDMS +0.15 以上 + 碰撞率降 40%+ | 投顶会 |
| **Solid paper** | E5 相比 E1 有一致性提升 + E6 跨模型验证 | 投 workshop / 期刊 |
| **Minimal paper** | E4 成立 + E5 有边际改善 | 偏重分析与 ablation |
| **收缩** | E4 不成立 | 只发 G-revised + 分析报告 |

---

## 9. Phase 5 产出物清单

| 产出 | 路径 | 用途 |
|------|------|------|
| 主表 CSV | `results/comparison_main.csv` | 论文 Table 1 |
| 分组表 | `results/{exp}/by_adv_level.csv` | 论文 Table 2 |
| Ablation 表 | `results/ablation/summary.csv` | 论文 Table 3 |
| Test 评测 | `results/{exp}/eval_test.csv` | 论文最终数字 |
| Version JSON | `results/{exp}/version.json` | 可复现性 |
| VAD 结果 | `results/phase5_vad_*/` | E6 跨模型 |
