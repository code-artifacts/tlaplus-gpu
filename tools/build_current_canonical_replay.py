#!/usr/bin/env python3
"""Generate a read-only observer from the current recursive production helpers.

Only generated copies under /data/tmp are instrumented. No production .so is built.
"""
import argparse
import difflib
import os
from pathlib import Path
import shutil
from run_four_model_current import REPO, digest, run, save


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Expected exactly one source hook: ' + old)
    return text.replace(old, new)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tag', default='canonical-current')
    ap.add_argument('--factor', action='store_true',
                    help='Build read-only digest-cost isolation; never changes production identity')
    args = ap.parse_args()
    out = args.out.resolve()
    if not str(out).startswith('/data/tmp/'):
        raise ValueError('Use an isolated /data/tmp directory')
    root = out/args.tag
    root.mkdir()
    production = REPO/'tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu'
    old = production.read_text()
    prefix = '''struct SymReplayStats {
    unsigned long long compares,selectionCompares,selectionCycles;
    unsigned long long fpCycles,digestCycles,fpCompares,digestCompares;
    int selecting,maxDepth,maxFrames;
};
static __device__ SymReplayStats* symReplayStats;
static __device__ __forceinline__ SymReplayStats* symStats() {
    return symReplayStats ? symReplayStats + blockIdx.x * blockDim.x + threadIdx.x : nullptr;
}
'''
    text = prefix + old
    text = replace(text,
        'const GpuSemanticRef& right, int depth, int* comparison) {\n    if (depth > 128)',
        '''const GpuSemanticRef& right, int depth, int* comparison) {
    if (auto s = symStats()) {
        s->compares++; if (s->selecting==1) s->selectionCompares++;
        if (s->selecting==2) s->fpCompares++;
        if (s->selecting==3) s->digestCompares++;
        if (depth>s->maxDepth) s->maxDepth=depth;
        s->maxFrames=-1; // Recursive implementation: explicit workspace frames are not applicable.
    }
    if (depth > 128)''')
    text = replace(text, '    int best = 0;\n    for (int permutation = 1;',
        '''    SymReplayStats* sym=symStats();
    unsigned long long symStart=sym?clock64():0;
    if(sym) sym->selecting=1;
    int best = 0;
    for (int permutation = 1;''')
    text = replace(text,
        '    unsigned long long fp = dSemanticFpPolynomial;\n    unsigned long long secondary',
        '''    if(sym){sym->selectionCycles+=clock64()-symStart;sym->selecting=0;}
    unsigned long long fp = dSemanticFpPolynomial;
    unsigned long long secondary''')
    text = replace(text,
        '        if (!semanticValueFingerprint(value, fp, 0, &fp)) return false;\n        if (digest != NULL && !semanticValueFingerprint(value, secondary, 0,\n                &secondary, true)) return false;',
        '''        unsigned long long tick=sym?clock64():0;
        if(sym) sym->selecting=2;
        if (!semanticValueFingerprint(value, fp, 0, &fp)) return false;
        if(sym){sym->fpCycles+=clock64()-tick;sym->selecting=3;tick=clock64();}
        if (digest != NULL && !semanticValueFingerprint(value, secondary, 0,
                &secondary, true)) return false;
        if(sym){sym->digestCycles+=clock64()-tick;sym->selecting=0;}''')
    saved = root/'GPUCheckedTla.cu'
    saved.write_text(text)
    shutil.copy2(production, root/'GPUCheckedTla.original.cu')
    harness = 'GpuCurrentDigestFactor.cu' if args.factor else 'GpuCurrentCanonicalReplay.cu'
    shutil.copy2(REPO/'tools'/harness, root/'replay.cu')
    if args.factor:
        shutil.copy2(REPO/'tools/GpuCurrentCanonicalReplay.cu', root/'base-replay.cu')
    (root/'source.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True), text.splitlines(True))))
    env = dict(os.environ, LC_ALL='C', TMPDIR=str(out))
    cmd = ['/usr/local/cuda-12.4/bin/nvcc', '-O3', '-lineinfo', '-std=c++17', '-Xptxas=-v',
           '-I/usr/local/jdk/jdk-12/include', '-I/usr/local/jdk/jdk-12/include/linux',
           '-DSYMMETRY_SOURCE="'+str(saved)+'"', root/'replay.cu', '-o', root/'replay']
    row = run(out, 'nvcc-'+args.tag, cmd, env, 600)
    save(root/'artifact.json', dict(source_hash=digest(production),
         hashes={str(p):digest(p) for p in root.iterdir() if p.is_file()}, exit_code=row['exit_code']))
    raise SystemExit(row['exit_code'])


if __name__ == '__main__':
    main()
