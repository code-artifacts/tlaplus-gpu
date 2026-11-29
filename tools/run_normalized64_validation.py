#!/usr/bin/env python3
"""Artifact-specific normalized64 gates. No installation, retries or unbounded runs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess

from run_four_model_current import REPO, JDK, PROPS, digest, save, run
from build_shared_trace import GLOBALS, CAPTURE, BEGIN, FLUSH

SRC = REPO / 'tlatools/org.lamport.tlatools'


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('nonunique generated diagnostic anchor: ' + old[:90])
    return source.replace(old, new)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('stage', choices=('compile', 'gates', 'trace-build', 'exact', 'regress', 'sanitizer', 'perf', 'profile', 'status'))
    a = ap.parse_args()
    out = a.out.resolve()
    if not str(out).startswith('/data/tmp/'): raise ValueError('isolated path required')
    shutil.copy2(Path(__file__),out/(a.stage+'-runner.py'))
    env = {k:v for k,v in os.environ.items() if not k.startswith('TLC_GPU_')
           and k not in ('CLASSPATH','JAVA_TOOL_OPTIONS','JDK_JAVA_OPTIONS','_JAVA_OPTIONS',
                         'CUDA_LAUNCH_BLOCKING','CUDA_INJECTION64_PATH','CUDA_PROFILE')}
    env.update(LC_ALL='C', CUDA_VISIBLE_DEVICES='1', TMPDIR=str(out),
               LD_LIBRARY_PATH='/usr/local/cuda-12.4/lib64:' + str(out/'native'))
    deps = [SRC/'lib'/p for p in ('junit-4.12.jar','hamcrest-core-1.3.jar','gson/gson-2.8.6.jar')]
    cp = ':'.join(map(str, [out/'test-classes',out/'current.jar']+deps))
    props = dict(PROPS, **{'java.library.path':str(out/'native'), 'java.io.tmpdir':str(out),
                         'tlc.gpu.checked.test.device':'true', 'tlc.gpu.checked.performance.report':'false'})
    small = {'tlc.gpu.generic.batch.states':'1024','tlc.gpu.generic.frontier.segment.max.states':'1024',
             'tlc.gpu.generic.gpu.segment.accepted.max.states':'4096',
             'tlc.gpu.generic.gpu.segment.output.max.states':'1024',
             'tlc.gpu.generic.gpu.segment.output.heap.words':'1048576',
             'tlc.gpu.generic.gpu.segment.share.capacity':'4096','tlc.gpu.generic.max.states':'1024',
             'tlc.gpu.generic.hash.capacity':'8192','tlc.gpu.generic.heap.extra.words':'1048576',
             'tlc.gpu.checked.edge.max.states':'8192'}
    rows=[]

    def case(name, cls, args=(), mode='normalized64', overrides=None, extra_env=None,
             expected=0, required=None, sanitizer=None, timeout=300):
        settings=dict(props, **{'tlc.gpu.checked.identity':mode}); settings.update(overrides or {})
        child_env=dict(env,**(extra_env or {}))
        cmd=[JDK/'java','-Xms128m','-Xmx4g','-XX:+UseParallelGC']
        cmd+=['-D%s=%s'%p for p in settings.items()]
        cmd+=['-cp',cp,'tlc2.tool.gpu.'+cls]+list(args)
        if sanitizer:
            cmd=['/usr/local/cuda-12.4/bin/compute-sanitizer','--tool',sanitizer,'--error-exitcode','99']+(
                 ['--leak-check','full'] if sanitizer=='memcheck' else [])+cmd
        row=run(out,name,cmd,child_env,timeout)
        if extra_env:
            command_file=out/name/'command.json'
            manifest=json.loads(command_file.read_text());manifest['environment'].update(extra_env)
            save(command_file,manifest)
        log=(out/name/'run.log').read_text()
        row['acceptance']='PASS' if row['exit_code']==expected and (not required or required in log) else 'FAIL'
        row['expected_exit']=expected; row['mode']=mode; rows.append(row)
        save(out/(a.stage+'-results.json'),rows)
        if row['acceptance']!='PASS' and a.stage in ('gates','regress','sanitizer','perf','profile'):
            raise SystemExit('STOP: '+name+' failed; retain all evidence, no escalation')
        return row

    def require_gate(stage):
        data=json.loads((out/(stage+'-results.json')).read_text())
        expected_rows={'gates':10,'exact':4,'regress':29,'sanitizer':7}
        if len(data)!=expected_rows[stage] or any(r['acceptance']!='PASS' for r in data):
            raise SystemExit('STOP: prerequisite '+stage+' is not PASS')

    if a.stage=='compile':
        tests=out/'test-source';tests.mkdir();(out/'test-classes').mkdir()
        helpers=['GpuNormalized64Checks','GpuNormalizedFrontierLimit','GpuLegacy64Checks','GpuCurrentFrontierOracle','GpuModelWorkloadProbe',
                 'GpuSharedRuntimeChecks','GpuRepairFailures','GpuSharedTestMethod']
        for name in helpers: shutil.copy2(REPO/'tools'/(name+'.java'),tests)
        probe=tests/'GpuModelWorkloadProbe.java'
        probe.write_text(once(probe.read_text(),'                GpuCheckedAutoFrontier.finishInitial();',
            '                GpuCheckedAutoFrontier.finishInitial();\n'
            '                System.out.println("WORKLOAD_EFFECTIVE_CONFIG " + java.util.Arrays.toString(GPUCheckedKernel.semanticValidationIdentityConfig()));'))
        for name in ('AbstractGpuCheckedSimpleModelTest','GpuCheckedSemanticDeviceTest','GpuCheckedUnifiedDeviceTest'):
            shutil.copy2(SRC/'test/tlc2/tool/gpu'/(name+'.java'),tests)
        cpu=(REPO/'tools/GpuCurrentFrontierOracle.java').read_text()
        cpu=once(cpu,'public final class GpuCurrentFrontierOracle','public final class GpuNormalizedCpuOracle')
        cpu=once(cpu,'Map<Long,TLCState> next=new TreeMap<>();long generated=0;',
            'Map<Long,TLCState> next=new TreeMap<>();long generated=0;\n'
            '                    java.io.BufferedWriter candidates=Files.newBufferedWriter(out.resolve(String.format("candidates-%02d.records",depth)));')
        cpu=once(cpu,'TLCState s=states.elementAt(i);if(!tool.isGoodState(s))',
            'TLCState s=states.elementAt(i);\n'
            '                                candidates.write(plain(source)+"\\t"+java.util.Arrays.asList(tool.getActions()).indexOf(action)+"\\t"+plain(s));candidates.newLine();\n'
            '                                if(!tool.isGoodState(s))')
        cpu=once(cpu,'cpuDump(tool,next.values(),out,depth);frontier=next;',
                     'candidates.close();cpuDump(tool,next.values(),out,depth);frontier=next;')
        (tests/'GpuNormalizedCpuOracle.java').write_text(cpu)
        # Preserve the existing oracle; specialize only a generated isolated copy to original MCno.
        source=(REPO/'tools/GpuSharedCandidateOracle.java').read_text()
        source=once(source,'public final class GpuSharedCandidateOracle','public final class GpuNormalizedCandidateOracle')
        source=once(source,'"MultiPaxos_MC", "MultiPaxos_MC",','"MultiPaxos_MC", "MultiPaxos_MCno",')
        source=once(source,'&& tool.hasSymmetry() &&','&& !tool.hasSymmetry() &&')
        source=once(source,'                                    identity(ids, reverse, orbit, row[5]);',
            '                                    require(row[4] == 0 && row[3] == GpuNormalized64Checks.hash(GpuNormalized64Checks.events(target)), "normalized64 target oracle");\n'
            '                                    identity(ids, reverse, orbit, row[5]);')
        source=once(source,'                visited.addAll(next); expectedFrontier = next;',
            '                GpuCurrentFrontierOracle.gpuDump(tool, prototype, out, depth);\n'
            '                Set<String> published = new HashSet<>(Files.readAllLines(out.resolve(String.format("accepted-%02d.states", depth))));\n'
            '                require(published.equals(next), "published accepted content");\n'
            '                visited.addAll(next); expectedFrontier = next;')
        source=source.replace('numeric_TLC_FP64_compat=SEPARATE_KNOWN_FAILURE','identity=normalized64 numeric_TLC_FP64=SEPARATE_DEFAULT_ORACLE')
        (tests/'GpuNormalizedCandidateOracle.java').write_text(source)
        row=run(out,'javac-tests',[JDK/'javac','--release','11','-encoding','UTF-8','-implicit:none',
                    '-sourcepath','','-cp',cp,'-d',out/'test-classes']+sorted(tests.glob('*.java')),env,120)
        save(out/'test-build.json',dict(result=row,sources={str(p):digest(p) for p in tests.glob('*.java')},
                                       dependencies={str(p):digest(p) for p in deps},runtime_classpath=cp))
        raise SystemExit(row['exit_code'])
    if a.stage=='gates':
        original=['config','experiment/simple/MultiPaxos-SMR','MultiPaxos_MC','MultiPaxos_MCno']
        case('config-mcno','GpuLegacy64Checks',original,overrides=small,required='LEGACY_CONFIG_ACCEPTED')
        case('config-unknown','GpuLegacy64Checks',original,mode='unknown',expected=1,required='unknown tlc.gpu.checked.identity',overrides=small)
        case('config-symmetry','GpuLegacy64Checks',original[:-1]+['MultiPaxos_MC'],expected=1,required='does not support SYMMMETRY'.replace('SYMMMETRY','SYMMETRY'),overrides=small)
        case('config-view','GpuLegacy64Checks',['config','gpu_generic_tests','GGpuView','GGpuView'],expected=1,required='does not support SYMMETRY or VIEW',overrides=small)
        for name,p in [('legacy-fast',{'tlc.gpu.generic.execution.profile':'legacy-fast'}),('host',{'tlc.gpu.checked.semantic.backend':'host'})]:
            case('config-reject-'+name,'GpuLegacy64Checks',original,expected=1,required='normalized64 requires checked-auto/unified',overrides=dict(small,**p))
        case('default-fp64','GpuSharedTestMethod',['tlc2.tool.gpu.GpuCheckedSemanticDeviceTest','deviceCanonicalizationAndSetToSeqMatchTlc'],mode='fp64-digest',overrides=small,required='failures=0')
        case('legacy-oracle','GpuLegacy64Checks',['oracle',str(out/'legacy-oracle-records')],mode='legacy64',overrides=small,required='LEGACY_CHECK_PASS')
        case('default-representations','GpuLegacy64Checks',['representations',str(out/'default-records')],mode='fp64-digest',overrides=small,required='LEGACY_CHECK_PASS')
        case('normalized-oracle','GpuNormalized64Checks',[str(out/'normalized-records')],overrides=small,required='NORMALIZED_CHECK_PASS')
        return
    if a.stage=='trace-build':
        # Compilation is independent of device acceptance. Actual exact runs still require all gates.
        trace=out/'trace';trace.mkdir(exist_ok=True)
        source=(out/'source/tlc2/tool/gpu/GPUCheckedTla.cu').read_text()
        anchor='template<bool HasView>\n__device__ int genericCheckedStageExplicitEdge('
        source=once(source,anchor,GLOBALS+'\n'+anchor)
        source=once(source,'        bool* inserted) {\n    if (edgeControl != NULL','        bool* inserted, int traceBranch = -1) {\n    if (edgeControl != NULL')
        anchor='    return targetId;\n}\n\ntemplate<bool HasView>\n__global__ void genericCheckedStageStuttering'
        capture=CAPTURE.replace('checkedStateFingerprint(heap,','checkedStateFingerprint<HasView>(heap,')
        source=once(source,anchor,capture+anchor)
        for n in (24,20):
            old='\n'+' '*n+'statusOut, edgeControl, &inserted) < 0)'
            source=once(source,old,old.replace('&inserted)','&inserted, b)'))
        anchor='    const int sourceTop = fixedPrefixWords + dynamicWords;\n    const int threads = 128;'
        source=once(source,anchor,BEGIN+'\n'+anchor)
        anchor='    gGpuSegmentedDistinctCount += (unsigned long long) acceptedCount;\n\n    if (gGpuCompactEdges'
        source=once(source,anchor,FLUSH+'\n'+anchor)
        source=once(source,'static void freeSemanticRuntime() {',
            'static long long* sharedTraceRecords = NULL;\nstatic int* sharedTraceCount = NULL;\nstatic void freeSemanticRuntime() {\n'
            '    if (sharedTraceRecords) cudaFree(sharedTraceRecords);\n    if (sharedTraceCount) cudaFree(sharedTraceCount);\n'
            '    sharedTraceRecords = NULL; sharedTraceCount = NULL;')
        (trace/'GPUCheckedTla.cu').write_text(source)
        row=run(out,'nvcc-trace',['/usr/local/cuda-12.4/bin/nvcc','-O3','-lineinfo','-std=c++17','-Xptxas=-v','-shared','-Xcompiler','-fPIC',
            *(['-gencode=arch=compute_60,code=sm_60'] if '-gencode=arch=compute_60,code=sm_60' in json.loads((out/'nvcc/command.json').read_text())['argv'] else []),
            '-I/usr/local/jdk/jdk-12/include','-I/usr/local/jdk/jdk-12/include/linux',trace/'GPUCheckedTla.cu','-o',trace/'libtlc_gpu_checked_semantic.so'],env,1200)
        save(out/'trace-build.json',dict(result=row,source_sha256=digest(trace/'GPUCheckedTla.cu'),
             artifact_sha256=digest(trace/'libtlc_gpu_checked_semantic.so') if row['exit_code']==0 else None))
        raise SystemExit(row['exit_code'])
    model=[str(REPO/'experiment/simple/MultiPaxos-SMR'),'MultiPaxos_MC','MultiPaxos_MCno']
    if a.stage=='exact':
        require_gate('gates')
        # Bound every diagnostic segment to 1024 sources; full MCno per-layer count remains unchanged.
        diag={'java.library.path':str(out/'trace'),'tlc.gpu.generic.batch.states':'1024',
              'tlc.gpu.generic.frontier.segment.max.states':'1024',
              'tlc.gpu.generic.gpu.segment.output.max.states':'1024'}
        usage=shutil.disk_usage(out)
        if usage.free<20*1024**3: raise SystemExit('diagnostic disk preflight <20GiB')
        def earlier(name):
            p=out/name/'result.json'
            if not p.exists():return None
            row=json.loads(p.read_text());row['acceptance']='PASS' if row['exit_code']==0 and 'ACCEPTED_VALUES_COMPLETE' in (p.parent/'run.log').read_text() else 'FAIL'
            row['reused_unchanged_input_run']=True;rows.append(row);return row
        row=earlier('cpu-mcno-12') or case('cpu-mcno-12','GpuNormalizedCpuOracle',['cpu']+model+['12',str(out/'cpu-accepted')],mode='fp64-digest',required='ACCEPTED_VALUES_COMPLETE',timeout=600)
        if row['acceptance']!='PASS':return
        row=earlier('normal-mcno-12') or case('normal-mcno-12','GpuCurrentFrontierOracle',['gpu']+model+['12',str(out/'gpu-accepted')],required='ACCEPTED_VALUES_COMPLETE',timeout=600)
        if row['acceptance']!='PASS':return
        traces=out/'candidate-traces';traces.mkdir()
        # TLC_SHARED_TRACE_DIR is diagnostic-only; the general runner's environment manifest records it below.
        row=case('exact-mcno-12','GpuNormalizedCandidateOracle',['12',str(out/'exact-output')],overrides=diag,
                 extra_env={'TLC_SHARED_TRACE_DIR':str(traces)},required='SHARED_EXACT_COMPLETE',timeout=1800)
        if row['acceptance']!='PASS':return
        equal=True
        for d in range(1,13):
            for directory in ('gpu-accepted','exact-output'):
                equal &= (out/'cpu-accepted'/('accepted-%02d.states'%d)).read_bytes()==(out/directory/('accepted-%02d.states'%d)).read_bytes()
            paths=[]
            for label,raw in [('cpu',out/'cpu-accepted'/('candidates-%02d.records'%d)),
                              ('gpu',out/'exact-output'/('gpu-%02d.records'%d))]:
                sorted_path=raw.with_suffix('.sorted');paths.append(sorted_path)
                r=run(out,'sort-%s-%02d'%(label,d),['sort','-S128M','-T',out,'-o',sorted_path,raw],env,300)
                if r['exit_code']:raise SystemExit('external exact sort failed')
            r=run(out,'cmp-candidates-%02d'%d,['cmp',str(paths[0]),str(paths[1])],env,30)
            equal &= r['exit_code']==0
        row={'name':'independent-accepted-exact','acceptance':'PASS' if equal else 'FAIL','exit_code':0 if equal else 1}
        rows.append(row);save(out/'exact-results.json',rows)
        return
    if a.stage in ('regress','sanitizer'):
        require_gate('gates');require_gate('exact')
        if a.stage=='sanitizer':require_gate('regress')
        for mode in ('fp64-digest','normalized64'):
            if a.stage=='regress':
                for test in ('gpu-action','host-action','accepted','visited','fair-empty','fair-live'):
                    case(mode+'-runtime-'+test,'GpuSharedRuntimeChecks',[test],mode,small,required='SHARED_RUNTIME_PASS')
                for test in ('before','after','csr','accepted-capacity','heap'):
                    extra={'TLC_GPU_CHECKED_TEST_HOOKS':'1','TLC_GPU_CHECKED_TEST_COMMIT':test} if test in ('before','after') else {}
                    case(mode+'-failure-'+test,'GpuRepairFailures',[test],mode,small,extra_env=extra,required='REPAIR_FAILURE_PASS')
                case(mode+'-frontier-output-limit','GpuNormalizedFrontierLimit',mode=mode,overrides=small,required='NORMALIZED_FRONTIER_LIMIT_PASS')
            else:
                for tool in ('memcheck','initcheck'):
                    case(tool+'-'+mode+'-csr','GpuSharedRuntimeChecks',['fair-live'],mode,small,sanitizer=tool,required='ERROR SUMMARY: 0 errors',timeout=600)
        if a.stage=='regress':
            row=case('default-mcno-accepted-12','GpuCurrentFrontierOracle',['gpu']+model+['12',str(out/'default-mcno-accepted')],
                     mode='fp64-digest',required='ACCEPTED_VALUES_COMPLETE',timeout=600)
            if row['acceptance']=='PASS':
                equal=all((out/'cpu-accepted'/('accepted-%02d.states'%d)).read_bytes()==
                          (out/'default-mcno-accepted'/('accepted-%02d.states'%d)).read_bytes() for d in range(13))
                rows.append(dict(name='default-mcno-accepted-exact',acceptance='PASS' if equal else 'FAIL',exit_code=0 if equal else 1))
                save(out/'regress-results.json',rows)
            for method in ('mixedChecksAndSymmetricInitialStatesShareOneVisited',
                           'hostInvariantFailureDoesNotCommitTheFailingLayer','gpuInvariantFailureDoesNotFallBackToHost'):
                case('default-unified-'+method,'GpuSharedTestMethod',['tlc2.tool.gpu.GpuCheckedUnifiedDeviceTest',method],
                     mode='fp64-digest',overrides=small,required='failures=0')
        if a.stage=='sanitizer':
            case('memcheck-normalized-oracle','GpuNormalized64Checks',[str(out/'memcheck-records')],overrides=small,sanitizer='memcheck',required='ERROR SUMMARY: 0 errors',timeout=600)
            case('memcheck-normalized-csr-failure','GpuRepairFailures',['csr'],overrides=small,sanitizer='memcheck',required='ERROR SUMMARY: 0 errors',timeout=600)
            case('memcheck-mcno-3','GpuModelWorkloadProbe',['gpu']+model+['3',str(out/'memcheck-mcno-output')],sanitizer='memcheck',required='ERROR SUMMARY: 0 errors',timeout=300)
        return
    if a.stage in ('perf','profile'):
        for stage in ('gates','exact','regress','sanitizer'):require_gate(stage)
        order=['fp64-digest','normalized64','normalized64','fp64-digest']*(3 if a.stage=='perf' else 1)
        save(out/(a.stage+'-protocol.json'),dict(order=order,timeout=600,no_outlier_exclusion=True,
             paired_orders='AB BA AB BA AB BA',scope='MCno12 bounded driver, not production TLC speedup',
             attribution='opt-in CUDA events on existing compute stream; fused generation only' if a.stage=='profile' else None))
        # No post-hoc outlier removal. Reject different work or leaked diagnostics.
        reference=None
        for i,mode in enumerate(order):
            # Smi sampling is kept out of performance samples; collect a pre/post snapshot instead.
            run(out,'%s-device-before-%02d'%(a.stage,i),['nvidia-smi','-q','-i','1'],env,30)
            name='%s-%02d-%s'%(a.stage,i,mode)
            row=case(name,'GpuModelWorkloadProbe',['gpu']+model+['12',str(out/(name+'-output'))],mode,
                overrides={'tlc.gpu.checked.performance.report':'true' if a.stage=='profile' else 'false'},
                extra_env={'TLC_GPU_NORMALIZED64_EVENTS':'1'} if a.stage=='profile' else {},
                required='WORKLOAD_BOUNDED_COMPLETE',timeout=600)
            log=(out/name/'run.log').read_text()
            signature=[(x['depth'],x['sources'],x['generated'],x['accepted'],x['distinct']) for x in row['layers']]
            if reference is None:reference=signature
            valid=(len(signature)==12 and signature==reference
                   and ('WORKLOAD_EFFECTIVE_CONFIG [%d, 98304, 1048576, 1]'%(0 if mode=='fp64-digest' else 2)) in log
                   and 'SHARED_TRACE' not in log
                   and (a.stage=='profile' or 'NORMALIZED_FUSED_EVENT' not in log))
            if not valid:
                row['acceptance']='FAIL';row['reason']='workload/config/diagnostic mismatch';save(out/(a.stage+'-results.json'),rows)
                raise SystemExit('STOP: performance workload/config mismatch')
            run(out,'%s-device-after-%02d'%(a.stage,i),['nvidia-smi','-q','-i','1'],env,30)
            if row['acceptance']!='PASS':break
        return
    if a.stage=='status':
        baseline=json.loads((out.parent/'baseline.json').read_text())
        stages={s:json.loads((out/(s+'-results.json')).read_text()) if (out/(s+'-results.json')).exists() else []
                for s in ('gates','exact','regress','sanitizer','perf','profile')}
        build=json.loads((out/'build-manifest.json').read_text())
        import zipfile
        with zipfile.ZipFile(out/'current.jar') as jar:
            classes=list((out/'classes').rglob('*.class'))
            all_classes_rebuilt=(len(classes)==sum(n.endswith('.class') for n in jar.namelist())
                and all(jar.read(str(p.relative_to(out/'classes')))==p.read_bytes() for p in classes))
        changed_sources={str(SRC/'src/tlc2/tool/gpu'/name) for name in ('GPUCheckedTla.cu','GpuCheckedIdentity.java')}
        unchanged_inputs={n:digest(n)==h for n,h in baseline['hashes'].items() if n not in changed_sources}
        legacy=json.loads((out.parent/'legacy-evidence-verification.json').read_text())
        legacy_unchanged=all(digest(n)==h for n,h in legacy['hashes'].items())
        delivery=[REPO/name for name in (
            'tools/run_normalized64_validation.py','tools/build_normalized64_sm60.py',
            'tools/summarize_normalized64.py','tools/GpuNormalized64Checks.java',
            'tools/GpuNormalizedFrontierLimit.java',
            'gpu_generic_tests/GGpuNormalizedFrontierLimit.tla',
            'gpu_generic_tests/GGpuNormalizedFrontierLimit.cfg',
            'docs/performance/Unified_GPU_Normalized64_Experiment.md')]
        (out/'delivery-tools').mkdir(exist_ok=True)
        for path in delivery:shutil.copy2(path,out/'delivery-tools'/path.name)
        save(out/'delivery-source-hashes.json',{str(p):digest(p) for p in delivery})
        save(out/'unchanged-baseline-inputs.json',unchanged_inputs)
        (out/'delivery-worktree-status.txt').write_text(subprocess.check_output(
            ['git','status','--short'],cwd=REPO,text=True))
        (out/'delivery-dirty.diff').write_text(subprocess.check_output(
            ['git','diff','--no-ext-diff'],cwd=REPO,text=True))
        save(out/'status.json',dict(stages=stages,protected={p:dict(before=h,after=digest(p),unchanged=h==digest(p)) for p,h in baseline['protected'].items()},
             artifacts={str(p):digest(p) for p in [out/'current.jar',out/'native/libtlc_gpu_checked_semantic.so']},
             all_jar_classes_rebuilt=all_classes_rebuilt,class_count=len(classes),
             production_sources_match_frozen_build=all(digest(SRC/'src'/str(Path(n).relative_to('source')))==h for n,h in build['source_hashes'].items()),
             unchanged_baseline_inputs_preserved=all(unchanged_inputs.values()),
             legacy_evidence_unchanged=legacy_unchanged,
             build_dependencies_unchanged=all(digest(n)==h for n,h in build['dependency_hashes'].items()),
             original_multipaxos_files_unchanged=all(digest(n)==h for n,h in baseline['hashes'].items() if '/experiment/simple/MultiPaxos-SMR/' in n),
             decision=json.loads((out/'analysis.json').read_text())['decision'] if (out/'analysis.json').exists()
                      else 'EXPERIMENT_ONLY_PENDING_ALL_GATES_AND_RELIABLE_PERFORMANCE'))


if __name__=='__main__':main()
