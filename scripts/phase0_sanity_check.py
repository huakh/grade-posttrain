#!/usr/bin/env python3
"""Phase 0 Sanity Check: verify all Phase 0 outputs exist and are valid.

All conditions must pass before any trainer (Phase 1+) can start.

Usage:
    python scripts/phase0_sanity_check.py [--posttrain_root /path/to/HUGSIM_PostTrain]
"""

import argparse
import json
import os
import sys

POSTTRAIN_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..'))


def check(name, condition, detail=''):
    status = 'PASS' if condition else 'FAIL'
    msg = f"  [{status}] {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    return condition


def main():
    parser = argparse.ArgumentParser(description='Phase 0 Sanity Check')
    parser.add_argument('--posttrain_root', type=str, default=POSTTRAIN_ROOT)
    args = parser.parse_args()
    root = args.posttrain_root

    print(f"{'='*60}")
    print(f"Phase 0 Sanity Check")
    print(f"Root: {root}")
    print(f"{'='*60}\n")

    results = []

    # 1. audit_failed.json exists and has no non-ignored failures
    failed_path = os.path.join(root, 'audit', 'audit_failed.json')
    if os.path.exists(failed_path):
        with open(failed_path) as f:
            failed = json.load(f)
        non_ignored = [e for e in failed if not e.get('ignored', False)]
        n_ignored = len(failed) - len(non_ignored)
        if len(non_ignored) == 0 and n_ignored > 0:
            detail = f'clean ({n_ignored} known failures marked as ignored)'
        elif len(non_ignored) == 0:
            detail = 'clean'
        else:
            detail = f'{len(non_ignored)} unresolved failures ({n_ignored} ignored)'
        results.append(check(
            'audit/audit_failed.json — no unresolved failures',
            len(non_ignored) == 0,
            detail))
    else:
        results.append(check('audit/audit_failed.json exists', False, 'NOT FOUND'))

    # 2. adv_level_vocab.json whitelist (must contain canonical 4, extras OK)
    vocab_path = os.path.join(root, 'audit', 'adv_level_vocab.json')
    if os.path.exists(vocab_path):
        with open(vocab_path) as f:
            vocab = json.load(f)
        wl = set(vocab.get('whitelist', []))
        required = {'idm', 'attack', 'standard', 'mild'}
        results.append(check(
            'adv_level_vocab.json whitelist',
            required.issubset(wl),
            f'got {sorted(wl)} ({len(wl)} levels), '
            f'required {sorted(required)} all present'))
    else:
        results.append(check('audit/adv_level_vocab.json exists', False, 'NOT FOUND'))

    # 3. label_recovery_policy.json mode is determined
    policy_path = os.path.join(root, 'audit', 'label_recovery_policy.json')
    if os.path.exists(policy_path):
        with open(policy_path) as f:
            policy = json.load(f)
        mode = policy.get('mode', '')
        valid_modes = {'disk_recover', 'down_weight', 'teacher_rerun_only'}
        results.append(check(
            'label_recovery_policy.json mode',
            mode in valid_modes,
            f'mode={mode}'))
    else:
        results.append(check(
            'audit/label_recovery_policy.json exists', False, 'NOT FOUND'))

    # 4. raw_plan_dump_report.json exists
    report_path = os.path.join(root, 'audit', 'raw_plan_dump_report.json')
    results.append(check(
        'audit/raw_plan_dump_report.json exists',
        os.path.exists(report_path)))

    # 5. meta_index.csv exists
    meta_csv = os.path.join(root, 'audit', 'meta_index.csv')
    results.append(check(
        'audit/meta_index.csv exists',
        os.path.exists(meta_csv)))

    # 6. split_manifest.json invariant
    manifest_path = os.path.join(root, 'cache', 'split_manifest.json')
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        n_total = (manifest.get('n_train', 0) +
                   manifest.get('n_val', 0) +
                   manifest.get('n_test', 0))
        results.append(check(
            'cache/split_manifest.json scene split',
            n_total > 0,
            f'train={manifest.get("n_train")}, '
            f'val={manifest.get("n_val")}, '
            f'test={manifest.get("n_test")}'))
    else:
        results.append(check(
            'cache/split_manifest.json exists', False, 'NOT FOUND'))

    # 7. cache/frames/ has .pt files
    frames_dir = os.path.join(root, 'cache', 'frames')
    pt_count = 0
    if os.path.isdir(frames_dir):
        for dirpath, _, filenames in os.walk(frames_dir):
            pt_count += sum(1 for f in filenames if f.endswith('.pt'))
    results.append(check(
        'cache/frames/*.pt files',
        pt_count > 0,
        f'{pt_count} .pt files found'))

    # 8. cache/meta_index.parquet is readable
    parquet_path = os.path.join(root, 'cache', 'meta_index.parquet')
    parquet_ok = False
    parquet_detail = 'NOT FOUND'
    if os.path.exists(parquet_path):
        try:
            import pandas as pd
            df = pd.read_parquet(parquet_path)
            parquet_ok = len(df) > 0
            parquet_detail = f'{len(df)} rows, columns={list(df.columns)}'
        except Exception as e:
            parquet_detail = f'read error: {e}'
    results.append(check(
        'cache/meta_index.parquet readable', parquet_ok, parquet_detail))

    # 9. cache/teacher_flag_vocab.json exists
    tfv_path = os.path.join(root, 'cache', 'teacher_flag_vocab.json')
    results.append(check(
        'cache/teacher_flag_vocab.json exists',
        os.path.exists(tfv_path)))

    # 10. HugsimCloseloopRunner importable
    runner_ok = False
    runner_detail = ''
    try:
        sys.path.insert(0, os.path.join(root, 'links'))
        sys.path.insert(0, root)
        from modified_src.closed_loop_runner import HugsimCloseloopRunner
        runner_ok = True
        runner_detail = 'import successful'
    except Exception as e:
        runner_detail = f'import failed: {e}'
    results.append(check(
        'HugsimCloseloopRunner importable', runner_ok, runner_detail))

    # Summary
    n_pass = sum(results)
    n_total = len(results)
    print(f"\n{'='*60}")
    print(f"Result: {n_pass}/{n_total} checks passed")
    print(f"{'='*60}")

    if n_pass == n_total:
        print("\n>>> Phase 0 COMPLETE — all sanity checks passed. <<<")
        print(">>> You may now proceed to Phase 1. <<<")
        sys.exit(0)
    else:
        print(f"\n>>> BLOCKED: {n_total - n_pass} checks failed. <<<")
        print(">>> Fix failures before starting any trainer. <<<")
        sys.exit(1)


if __name__ == '__main__':
    main()
