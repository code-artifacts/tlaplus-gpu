#!/usr/bin/env python3
"""Balanced fresh-process read-only replays; never explores or inserts visited."""
import argparse
import os
from pathlib import Path
from run_four_model_current import MODELS, run, save


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    ap.add_argument('--memcheck', action='store_true')
    ap.add_argument('--binary-root', default='canonical-current')
    ap.add_argument('--tag', default='canonical')
    args = ap.parse_args()
    out = args.out.resolve()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', LC_ALL='C', TMPDIR=str(out))
    binary = out/args.binary_root/'replay'
    rows = []
    for model in args.models:
        fixture = out/('fixtures-'+model+'-01-probe/output/replay.bin')
        for pair in range(1, 2 if args.memcheck else 4):
            for observe in ([1] if args.memcheck else ([0, 1] if pair % 2 else [1, 0])):
                name = '%s-%s-%d-%d%s' % (args.tag, model, pair, observe, '-memcheck' if args.memcheck else '')
                cmd = [binary, fixture, out/name/'rows.tsv', str(observe)]
                if args.memcheck:
                    cmd = ['/usr/local/cuda-12.4/bin/compute-sanitizer', '--tool', 'memcheck',
                           '--error-exitcode', '99', '--leak-check', 'full'] + cmd
                row = run(out, name, cmd, env, 600)
                rows.append(row)
                save(out/(args.tag+('-memcheck-results.json' if args.memcheck else '-results.json')), rows)
                if row['exit_code']:
                    raise SystemExit(1)


if __name__ == '__main__':
    main()
