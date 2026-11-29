#!/usr/bin/env python3
"""Freeze the already fully rebuilt Java, compile identical CUDA source for this P100.

No PTX fallback, production overwrite, source optimization or identity change.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
from run_four_model_current import run,save,digest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--from-build',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();src=a.from_build.resolve();out=a.out.resolve()
    if not str(out).startswith('/data/tmp/') or out.exists():raise ValueError('new isolated build required')
    out.mkdir()
    for name in ('source','classes'):shutil.copytree(src/name,out/name)
    shutil.copy2(src/'current.jar',out/'current.jar');(out/'native').mkdir()
    env={k:v for k,v in os.environ.items() if not k.startswith('TLC_GPU_')}
    env.update(LC_ALL='C',CUDA_VISIBLE_DEVICES='1',TMPDIR=str(out))
    row=run(out,'nvcc',['/usr/local/cuda-12.4/bin/nvcc','-O3','-lineinfo','-std=c++17','-Xptxas=-v',
        '-gencode=arch=compute_60,code=sm_60','-shared','-Xcompiler','-fPIC',
        '-I/usr/local/jdk/jdk-12/include','-I/usr/local/jdk/jdk-12/include/linux',
        out/'source/tlc2/tool/gpu/GPUCheckedTla.cu','-o',out/'native/libtlc_gpu_checked_semantic.so'],env,1200)
    manifest=json.loads((src/'build-manifest.json').read_text())
    manifest.update(artifact_hashes={str(p):digest(p) for p in (out/'current.jar',out/'native/libtlc_gpu_checked_semantic.so') if p.exists()},
        java='Bit-for-bit reuse of the complete clean 1092-class source rebuild; all class files copied intact, no overlay.',
        java_build_provenance=str(src/'javac-production/command.json'),java_jar_sha256=digest(src/'current.jar'),
        native='Identical frozen CUDA source, sm60 cubin only, no PTX/JIT fallback. P100-specific.',native_result=row)
    save(out/'build-manifest.json',manifest)
    if row['exit_code']:raise SystemExit(row['exit_code'])
    for label,args in [('native-elf',['--list-elf']),('native-ptx',['--list-ptx']),('native-resources',['--dump-resource-usage'])]:
        run(out,label,['/usr/local/cuda-12.4/bin/cuobjdump']+args+[out/'native/libtlc_gpu_checked_semantic.so'],env,60)


if __name__=='__main__':main()
