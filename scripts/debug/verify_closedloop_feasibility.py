#!/usr/bin/env python3
"""T5.0: Closed-loop feasibility verification.

Checks:
  1. Checkpoint structure + state_dict key alignment
  2. Single-frame forward smoke (Phase2PlanningModel)
  3. Output shape (B, 6, 2) and coordinate range sanity
  4. can_bus format from TCB converter A
"""

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'links'))

from scripts.phase2.finetune_A import Phase2PlanningModel
from posttrain.utils.canbus_bridge import build_canbus_training_style

CKPT_PATH = PROJECT_ROOT / 'results' / 'phase2_replay_sft' / 'checkpoint_last.pth'
CACHE_DIR = PROJECT_ROOT / 'cache' / 'frames' / 'uniad'

checks_passed = 0
checks_failed = 0


def check(name, condition, detail=""):
    global checks_passed, checks_failed
    if condition:
        checks_passed += 1
        print(f"  [PASS] {name}")
    else:
        checks_failed += 1
        print(f"  [FAIL] {name}: {detail}")


def test_checkpoint_structure():
    print("\n=== Test 1: Checkpoint Structure ===")
    ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)

    check("has model_state_dict", 'model_state_dict' in ckpt)
    check("has optimizer_state_dict", 'optimizer_state_dict' in ckpt)
    check("has config", 'config' in ckpt)
    check("has epoch", 'epoch' in ckpt)

    sd = ckpt['model_state_dict']
    print(f"  state_dict keys ({len(sd)}):")
    for k in sorted(sd.keys()):
        print(f"    {k}: {sd[k].shape}")

    model = Phase2PlanningModel(use_bev_surrogate=True)
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(sd.keys())

    missing = model_keys - ckpt_keys
    extra = ckpt_keys - model_keys
    check("no missing keys", len(missing) == 0,
          f"missing: {missing}")
    check("no extra keys", len(extra) == 0,
          f"extra: {extra}")

    model.load_state_dict(sd, strict=True)
    check("strict load_state_dict succeeds", True)

    return ckpt, model


def test_forward_smoke(model):
    print("\n=== Test 2: Forward Smoke ===")
    model.eval()

    sample_files = sorted(CACHE_DIR.glob("*.pt"))[:5]
    if not sample_files:
        check("cache files exist", False, "no .pt files in cache")
        return

    cache = torch.load(sample_files[0], map_location='cpu', weights_only=False)
    print(f"  Sample: {sample_files[0].name}")
    print(f"  Cache keys: {list(cache.keys())}")
    T = cache['command'].shape[0]
    print(f"  Frames: {T}")

    t = min(5, T - 1)
    can_bus = cache['can_bus'][t:t+1].float()
    ego_state = cache['ego_state'][t:t+1].float()
    command = cache['command'][t:t+1].long()

    check("can_bus shape (1,18)", can_bus.shape == (1, 18),
          f"got {can_bus.shape}")
    check("ego_state shape (1,10)", ego_state.shape == (1, 10),
          f"got {ego_state.shape}")

    with torch.no_grad():
        pred_traj = model(can_bus, ego_state, command)

    check("output shape (1,6,2)", pred_traj.shape == (1, 6, 2),
          f"got {pred_traj.shape}")
    check("no NaN in output", not torch.isnan(pred_traj).any(),
          f"NaN count: {torch.isnan(pred_traj).sum()}")
    check("no Inf in output", not torch.isinf(pred_traj).any(),
          f"Inf count: {torch.isinf(pred_traj).sum()}")

    traj = pred_traj[0].numpy()
    max_disp = np.abs(traj).max()
    check("output range reasonable (<100m)", max_disp < 100,
          f"max displacement: {max_disp:.1f}m")

    print(f"  Predicted traj (ego frame, 6x2):")
    for i, (x, y) in enumerate(traj):
        print(f"    step {i}: dx={x:+.3f} dy={y:+.3f}")

    return pred_traj


def test_batch_forward(model):
    print("\n=== Test 3: Batch Forward (B=8) ===")
    model.eval()

    sample_files = sorted(CACHE_DIR.glob("*.pt"))[:8]
    can_buses, ego_states, commands = [], [], []
    for f in sample_files:
        c = torch.load(f, map_location='cpu', weights_only=False)
        t = 0
        can_buses.append(c['can_bus'][t])
        ego_states.append(c['ego_state'][t])
        commands.append(c['command'][t])

    B = len(can_buses)
    can_bus = torch.stack(can_buses).float()
    ego_state = torch.stack(ego_states).float()
    command = torch.stack(commands).long()

    with torch.no_grad():
        pred = model(can_bus, ego_state, command)

    check(f"batch output shape ({B},6,2)", pred.shape == (B, 6, 2),
          f"got {pred.shape}")
    check("batch no NaN", not torch.isnan(pred).any())

    variance = pred.var(dim=0).mean().item()
    check("inter-sample variance > 0", variance > 1e-6,
          f"variance={variance:.6f} (model may be collapsed)")
    print(f"  Inter-sample variance: {variance:.6f}")


def test_canbus_bridge_compatibility():
    print("\n=== Test 4: can_bus Bridge Compatibility ===")

    import pickle
    infos_files = sorted(
        (PROJECT_ROOT / 'links' / 'outputs' / 'simulation' /
         'iteropt_baseline_uniad').rglob('infos.pkl'))

    if not infos_files:
        infos_files = sorted(
            (PROJECT_ROOT / 'links' / 'outputs' / 'simulation' /
             'uniad').rglob('infos.pkl'))

    if not infos_files:
        check("infos.pkl available", False)
        return

    with open(infos_files[0], 'rb') as f:
        infos = pickle.load(f)
    info0 = infos[0]

    bridge_canbus, bridge_ego = build_canbus_training_style(info0)
    check("bridge can_bus shape (18,)",
          bridge_canbus.shape == (18,),
          f"got {bridge_canbus.shape}")
    check("bridge ego_state shape (10,)",
          bridge_ego.shape == (10,),
          f"got {bridge_ego.shape}")

    cb_t = torch.from_numpy(bridge_canbus).float().unsqueeze(0)
    es_t = torch.from_numpy(bridge_ego).float().unsqueeze(0)
    cmd_t = torch.tensor([0], dtype=torch.long)

    model = Phase2PlanningModel(use_bev_surrogate=True)
    model.eval()
    with torch.no_grad():
        out = model(cb_t, es_t, cmd_t)

    check("bridge inputs produce valid output",
          out.shape == (1, 6, 2) and not torch.isnan(out).any())
    print(f"  Output from bridge inputs: {out[0].numpy()}")


def main():
    print("T5.0: Closed-loop Feasibility Verification")
    print(f"Checkpoint: {CKPT_PATH}")

    if not CKPT_PATH.exists():
        print(f"ERROR: checkpoint not found: {CKPT_PATH}")
        sys.exit(1)

    ckpt, model = test_checkpoint_structure()
    test_forward_smoke(model)
    test_batch_forward(model)
    test_canbus_bridge_compatibility()

    print(f"\n{'='*50}")
    print(f"Results: {checks_passed} passed, {checks_failed} failed")
    if checks_failed == 0:
        print("T5.0 PASSED — feasibility verified")
    else:
        print("T5.0 HAS FAILURES — review before proceeding")
    sys.exit(1 if checks_failed > 0 else 0)


if __name__ == '__main__':
    main()
