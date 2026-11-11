#!/usr/bin/env python3
"""Artifact-specific acceptance; reports failures without relabeling other builds."""
import argparse
from pathlib import Path
from run_shared_fingerprint import environment
from run_four_model_current import REPO, JAR, JDK, PROPS, digest, run, save

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=('compile','exact','regress','targeted','sanitizer','csr-debug'), required=True)
    p.add_argument('--tool', choices=('memcheck','initcheck','racecheck','synccheck'), default='memcheck')
    p.add_argument('--depth', type=int, choices=range(1,13), default=12)
    p.add_argument('--tag', default='')
    p.add_argument('--model', choices=('MultiPaxos','KVStore'), default='MultiPaxos')
    p.add_argument('--artifact', choices=('baseline','candidate'), default='candidate')
    p.add_argument('--case', choices=('live','fair-live','fair-empty','gpu-action','host-action','accepted','visited','empty'))
    args = p.parse_args(); root = args.out.resolve()
    if not str(root).startswith('/data/tmp/'): raise ValueError('isolated root required')
    classes = root/'classes'; classes.mkdir(exist_ok=True)
    prior = Path('/data/tmp/tlc-four-model-e45f948.p4M4fp/classes')
    lib = REPO/'tlatools/org.lamport.tlatools/lib'
    cp = ':'.join(map(str,[classes,prior,JAR,lib/'junit-4.12.jar',lib/'hamcrest-core-1.3.jar']))
    env = environment(root)
    if args.stage == 'compile':
        testdir = REPO/'tlatools/org.lamport.tlatools/test/tlc2/tool/gpu'
        inputs = [REPO/'tools/GpuSharedCandidateOracle.java',REPO/'tools/GpuSharedTestMethod.java',
                  REPO/'tools/GpuCurrentFrontierOracle.java',REPO/'tools/GpuModelWorkloadProbe.java',
                  REPO/'tools/GpuSharedRuntimeChecks.java']
        inputs += [testdir/(n+'.java') for n in ('AbstractGpuCheckedSimpleModelTest',
            'GpuCheckedUnifiedDeviceTest','GpuCheckedSemanticDeviceTest','GpuCheckedSemanticRuntimeTest')]
        row = run(root,'javac-shared'+args.tag,[JDK/'javac','-source','8','-target','8','-implicit:none',
            '-sourcepath','','-cp',cp,'-d',classes]+inputs,env,60)
        save(root/('java-build'+args.tag+'.json'),dict(result=row,inputs={str(f):digest(f) for f in inputs},
            dependencies={str(f):digest(f) for f in (JAR,lib/'junit-4.12.jar',lib/'hamcrest-core-1.3.jar')},
            classes={str(f):digest(f) for f in classes.rglob('*.class')},
            scope='test classes only; pre-existing runtime JAR, not a complete Java build'))
        raise SystemExit(row['exit_code'])
    rows = []
    if args.stage == 'exact':
        trace = root/('exact-%02d-traces'%args.depth+args.tag); trace.mkdir()
        env['TLC_SHARED_TRACE_DIR'] = str(trace)
        workloads = [('exact-%02d'%args.depth+args.tag,'trace','tlc2.tool.gpu.GpuSharedCandidateOracle',
                      [str(args.depth),root/('exact-%02d-output'%args.depth+args.tag)])]
    elif args.stage == 'regress':
        workloads = []
        for method in ('mixedChecksAndSymmetricInitialStatesShareOneVisited',
                'cpuLabelsAndCpuSccConsumeTheCanonicalGraph',
                'mixedHostActionAndLiveChecksIncludeSyntheticStuttering',
                'hostInvariantFailureDoesNotCommitTheFailingLayer',
                'gpuInvariantFailureDoesNotFallBackToHost'):
            workloads.append(('regress-'+method,'candidate','tlc2.tool.gpu.GpuSharedTestMethod',
                ['tlc2.tool.gpu.GpuCheckedUnifiedDeviceTest',method]))
        workloads += [('regress-independent-nested-fp64','candidate','tlc2.tool.gpu.GpuSharedTestMethod',
            ['tlc2.tool.gpu.GpuCheckedSemanticDeviceTest','deviceCanonicalizationAndSetToSeqMatchTlc'])]
    elif args.stage == 'csr-debug':
        workloads = [('csr-debug','candidate','tlc2.tool.gpu.GpuModelWorkloadProbe',
            ['probe',REPO/'gpu_generic_tests','GGpuSharedChecks','GGpuSharedLive','1',root/'csr-debug-output'])]
    elif args.stage == 'targeted':
        workloads = [('targeted-'+case,'candidate','tlc2.tool.gpu.GpuSharedRuntimeChecks',[case])
                     for case in ('live','fair-live','fair-empty','gpu-action','host-action','accepted','visited','empty')
                     if args.case is None or args.case==case]
    else:
        folder,module = ('MultiPaxos-SMR','MultiPaxos_MC') if args.model=='MultiPaxos' else ('KVStore','MCKVsnap')
        label='candidate-'+args.tool+'-%02d'%args.depth+('' if args.model=='MultiPaxos' else '-'+args.model)
        workloads = [(label,'candidate','tlc2.tool.gpu.GpuModelWorkloadProbe',
            ['gpu',REPO/'experiment/simple'/folder,module,module,str(args.depth),root/(label+'-output')])]
        if args.case:
            workloads=[('candidate-'+args.tool+'-'+args.case,'candidate','tlc2.tool.gpu.GpuSharedRuntimeChecks',[args.case])]
    for label, artifact, main_class, arguments in workloads:
        if args.artifact != 'candidate':
            artifact = args.artifact
            label += '-'+artifact
            if main_class.endswith('GpuModelWorkloadProbe'):
                arguments=arguments[:-1]+[Path(str(arguments[-1])+'-'+artifact)]
        if args.stage == 'targeted': label += args.tag
        settings = dict(PROPS, **{'java.library.path':str(root/artifact), 'java.io.tmpdir':str(root),
            'tlc.gpu.checked.test.device':'true', 'tlc.gpu.checked.performance.report':'false'})
        if args.stage == 'csr-debug': settings['tlc.gpu.generic.debug.actions']='true'
        command = [JDK/'java','-Xms128m','-Xmx4g','-XX:+UseParallelGC']
        command += ['-D%s=%s'%v for v in settings.items()]
        command += ['-cp',cp,main_class]+arguments
        if args.stage == 'sanitizer':
            command = ['/usr/local/cuda-12.4/bin/compute-sanitizer','--tool',args.tool,'--error-exitcode','99'] + (
                ['--leak-check','full'] if args.tool=='memcheck' else []) + command
        row = run(root,label,command,env,600)
        rows.append(row); save(root/('acceptance-'+args.stage+('-'+args.tool+'-'+args.model if args.stage=='sanitizer' else '')
                              +('-'+args.artifact if args.artifact!='candidate' else '')+args.tag+'.json'),rows)
        if args.stage == 'exact' and row['exit_code']: raise SystemExit(row['exit_code'])
    raise SystemExit(int(any(r['exit_code'] for r in rows)))

if __name__ == '__main__': main()
