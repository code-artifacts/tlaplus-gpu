#!/usr/bin/env python3
"""Compile production helpers as host code for byte-stream/error-path parity."""
import argparse
from pathlib import Path
from run_four_model_current import REPO, run, save, digest
from run_shared_fingerprint import environment

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--runtime',type=Path)
    p.add_argument('--tag',default='')
    p.add_argument('--source-name',default='candidate',choices=['candidate','shared'])
    a=p.parse_args();root=a.out.resolve()
    if not str(root).startswith('/data/tmp/'):raise ValueError('isolated root')
    build=root/('host-pair'+a.tag);build.mkdir()
    source=root/a.source_name/'GPUCheckedTla.cu';text=source.read_text()
    sections={
        'semantic_tags.inc':text[text.index('static const int GPU_TLA_TAG_NULL'):text.index('static const size_t GPU_TLA_DEFAULT_STACK_BYTES')],
        'semantic_headers.inc':text[text.index('__host__ __device__ __forceinline__ int gpuTlaTag('):text.index('__host__ __device__ __forceinline__ long long gpuTlaHeader(')],
        'semantic_body.inc':text[text.index('struct GpuSemanticRef {'):text.index('static const int GPU_TLA_IR_LOAD_CONST')]}
    for name,body in sections.items():(build/name).write_text(body)
    cmd=['g++','-std=c++11','-O1','-g','-fsanitize=undefined','-fno-sanitize-recover=all','-c',
         '-I'+str(build),REPO/'tools/GpuSharedFingerprintHost.cpp','-o',build/'host-test.o']
    env=environment(root);row=run(root,'host-pair-build'+a.tag,cmd,env,60)
    rows=[row]
    if not row['exit_code']:
        flags=[a.runtime,'-Wl,-rpath,'+str(a.runtime.parent)] if a.runtime else ['-fsanitize=undefined']
        rows.append(run(root,'host-pair-link'+a.tag,['g++',build/'host-test.o']+flags+['-o',build/'host-test'],env,60))
        if not rows[-1]['exit_code']: rows.append(run(root,'host-pair-test'+a.tag,[build/'host-test'],env,60))
    save(root/('host-pair'+a.tag+'.json'),dict(results=rows,source_sha256=digest(source),
        files={str(f):digest(f) for f in build.iterdir()},scope='host-only UBSan; not CUDA or independent TLC proof'))
    raise SystemExit(int(any(r['exit_code'] for r in rows)))

if __name__=='__main__':main()
