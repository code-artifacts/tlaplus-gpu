#!/usr/bin/env python3
"""Freeze environment, evidence hashes and protection checks for this task.

This records absence of GPU measurements; it never converts prior performance
or fake event tests into a new benchmark result.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / 'tlatools/org.lamport.tlatools/src'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def finalize(root, report):
    out = root / 'final'
    out.mkdir(exist_ok=False)
    commands = []
    for name, cmd in [
            ('git-head', ['git', 'rev-parse', 'HEAD']),
            ('git-status', ['git', 'status', '--short']),
            ('java-version', ['/usr/local/jdk/jdk-12/bin/java', '-version']),
            ('cuda-version', ['/usr/local/cuda-12.4/bin/nvcc', '--version']),
            ('cuda-tools', ['/usr/local/cuda-12.4/bin/compute-sanitizer', '--version']),
            ('nvidia-smi', ['nvidia-smi']),
            ('device-nodes', ['ls', '-ld', '/dev/nvidia0', '/dev/nvidia1', '/dev/nvidiactl', '/dev/nvidia-uvm']),
            ('driver', ['cat', '/proc/driver/nvidia/version']),
            ('os', ['uname', '-a']), ('cpu', ['lscpu']),
            ('memory', ['free', '-b']), ('disk', ['df', '-B1', str(root)])]:
        result = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out / (name + '.log')).write_bytes(result.stdout)
        commands.append(dict(name=name, argv=cmd, exit_code=result.returncode))
    (out / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    original = json.loads((root / 'baseline/manifest.json').read_text())
    current = {str(p.relative_to(SRC)): sha(p) for p in SRC.rglob('*') if p.is_file()}
    differences = sorted(k for k in current.keys() | original['source'].keys()
                         if current.get(k) != original['source'].get(k))
    current_patch = subprocess.check_output(['git', 'diff', '--binary'], cwd=REPO)
    patch_preserved = current_patch == (root / 'baseline/dirty.patch').read_bytes()
    old_untracked = [line[3:] for line in (root / 'baseline/status.txt').read_text().splitlines()
                     if line.startswith('?? ') and line[3:] != 'tools/gpu_profile/']
    untracked_present = all((REPO / p).exists() for p in old_untracked)
    protection = dict(production_source_files=len(current), changed_production_sources=differences,
        original_tracked_patch_preserved=patch_preserved, original_untracked_paths_present=untracked_present,
        protected={p: dict(expected=h, actual=sha(Path(p)), matches=h == sha(Path(p)))
                   for p, h in original['protected'].items()},
        accepted_artifacts={p: dict(expected=h, actual=sha(Path(p)), matches=h == sha(Path(p)))
                            for p, h in original['artifacts'].items()})
    assert not differences and patch_preserved and untracked_present
    assert all(r['matches'] for key in ['protected', 'accepted_artifacts'] for r in protection[key].values())
    (out / 'protection.json').write_text(json.dumps(protection, indent=2) + '\n')
    tools = out / 'tool-source'
    shutil.copytree(Path(__file__).resolve().parent, tools,
                    ignore=shutil.ignore_patterns('__pycache__'))
    index = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
        status='RETAIN_EXPERIMENTS_NO_ACCEPTED_OPTIMIZATION_GPU_UNAVAILABLE',
        head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
        report=str(report), report_sha256=sha(report),
        source_baseline=str(root / 'baseline/manifest.json'),
        product_manifests=[str(root / p / 'manifest.json') for p in ['observer', 'launch-experiment']
                           if (root / p / 'manifest.json').exists()],
        host_contracts=str(root / 'host-validation-complete/result.json'),
        existing_junit_independent=str(root / 'host-junit/result.json'),
        product_audit=str(root / 'product-audit/result.json'),
        device_resource_comparison=str(root / 'product-audit/resource-comparison.json'),
        cpu_cli_attempts=[str(root / p / 'results.json') for p in
                         ['cpu-reference', 'cpu-reference-corrected', 'cpu-reference-with-dependencies']],
        cpu_cli_result='NOT_COMPLETED: final attempt blocked by RMI socket sandbox prohibition',
        protection=str(out / 'protection.json'),
        pending_gpu_plans=str(root / 'pending-gpu-plans.json'),
        new_gpu_runs=0, new_ordinary_performance_samples=0, accepted_production_changes=0,
        not_validated=['generation vs compaction bottleneck ordering and actual cost shares',
            'observer overhead/completeness on a real device', '16/32/64-block correctness and resources',
            'Medium full GPU CPU successor multiset/VIEW/stable-ID oracle for experimental products',
            'memcheck/initcheck/racecheck/synccheck', 'new full AB/BA/AB measurements',
            'nonrecursive model performance', 'new CPU CLI complete model checking'],
        not_run='Large intentionally not run; recursive VIEW/higher-order recursive args/generative recursive actions not broadened')
    (root / 'delivery-index.json').write_text(json.dumps(index, indent=2) + '\n')
    hashes = {str(p.relative_to(root)): sha(p) for p in root.rglob('*')
              if p.is_file() and p.name != 'evidence-sha256.json'}
    (root / 'evidence-sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
    print(root / 'delivery-index.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    finalize(a.root.resolve(), a.report.resolve())
