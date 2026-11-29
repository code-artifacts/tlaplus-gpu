#!/usr/bin/env python3
"""Make a diagnostic full-candidate trace variant, never a performance product."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from prepare_focused_profile import CU, body, once, sha

GLOBALS = r'''
__device__ long long* focusedTraceData;
__device__ int* focusedTraceCount;
static long long* focusedTraceHostData = NULL;
static int* focusedTraceHostCount = NULL;
static const int focusedTraceCapacity = 131072;
'''
BEGIN = r'''
    if (!focusedTraceHostData) {
        cudaError_t traceError = cudaMalloc(&focusedTraceHostData,
                (size_t) focusedTraceCapacity * (5 + 2 * gGenericVarCount) * 8);
        if (traceError == cudaSuccess) traceError = cudaMalloc(&focusedTraceHostCount, sizeof(int));
        if (traceError == cudaSuccess) traceError = cudaMemcpyToSymbol(focusedTraceData, &focusedTraceHostData, sizeof(void*));
        if (traceError == cudaSuccess) traceError = cudaMemcpyToSymbol(focusedTraceCount, &focusedTraceHostCount, sizeof(void*));
        if (traceError != cudaSuccess) { gpuCsrCycleInvalid(env, "focused trace allocation failed"); return false; }
    }
    cudaMemsetAsync(focusedTraceHostCount, 0, sizeof(int), gGpuComputeStream);
'''
CAPTURE = r'''
    const int traceIndex = atomicAdd(focusedTraceCount, 1);
    if (traceIndex < focusedTraceCapacity) {
        long long* traceRow = focusedTraceData + (size_t) traceIndex * (5 + 2 * varCount);
        traceRow[0] = sourceOrdinal;
        traceRow[1] = targetFp;
        traceRow[2] = targetDigest;
        traceRow[3] = targetId;
        traceRow[4] = *inserted;
        for (int v = 0; v < varCount; ++v) {
            traceRow[5 + v] = currentRoots[v];
            traceRow[5 + varCount + v] = nextRoots[v];
        }
    }
'''
FLUSH = r'''
    {
        int count = 0;
        cudaError_t traceError = cudaMemcpy(&count, focusedTraceHostCount, sizeof(int), cudaMemcpyDeviceToHost);
        if (count < 0 || count > focusedTraceCapacity) traceError = cudaErrorInvalidValue;
        std::vector<long long> traceHeap((size_t)generatedTop);
        std::vector<long long> traceRows((size_t)(count<0 || count>focusedTraceCapacity ? 0 : count) * (5+2*gGenericVarCount));
        std::vector<int> traceIndices(stateCount), traceRootTable((size_t)stateCount*gGenericVarCount);
        if(traceError==cudaSuccess)traceError=cudaMemcpy(traceHeap.data(),gGenericHeap,traceHeap.size()*8,cudaMemcpyDeviceToHost);
        if(traceError==cudaSuccess)traceError=cudaMemcpy(traceRows.data(),focusedTraceHostData,traceRows.size()*8,cudaMemcpyDeviceToHost);
        if(traceError==cudaSuccess)traceError=cudaMemcpy(traceIndices.data(),gGenericCurrent,stateCount*sizeof(int),cudaMemcpyDeviceToHost);
        int highest=-1;
        for(int index:traceIndices)if(index>highest)highest=index;
        if(highest>=gGenericMaxStates || highest<0)traceError=cudaErrorInvalidValue;
        std::vector<int> allTraceRoots((size_t)(highest<0 ? 0 : highest+1)*gGenericVarCount);
        if(traceError==cudaSuccess)traceError=cudaMemcpy(allTraceRoots.data(),gGenericStateRoots,allTraceRoots.size()*sizeof(int),cudaMemcpyDeviceToHost);
        for(int s=0;s<stateCount && traceError==cudaSuccess;++s) {
            if(traceIndices[s]<0){traceError=cudaErrorInvalidValue;break;}
            for(int v=0;v<gGenericVarCount;++v)traceRootTable[(size_t)s*gGenericVarCount+v]=allTraceRoots[(size_t)traceIndices[s]*gGenericVarCount+v];
        }
        const char* directory=getenv("TLC_FOCUSED_TRACE_DIR");
        static int sequence=0;
        char path[4096];int length=snprintf(path,sizeof(path),"%s/segment-%06d.bin",directory?directory:"",sequence++);
        FILE* file=traceError==cudaSuccess && directory && length>0 && length<(int)sizeof(path)?fopen(path,"wbx"):NULL;
        long long header[8]={0x4650524f46494c31LL,gGenericVarCount,generatedTop,5+2*gGenericVarCount,count,sourceBase,stateCount,gGenericDepth+1};
        bool written=file && fwrite(header,8,8,file)==8
            && fwrite(traceHeap.data(),8,traceHeap.size(),file)==traceHeap.size()
            && fwrite(traceRootTable.data(),sizeof(int),traceRootTable.size(),file)==traceRootTable.size()
            && fwrite(traceRows.data(),8,traceRows.size(),file)==traceRows.size();
        if(file && fclose(file)!=0)written=false;
        if(!written){gpuCsrCycleInvalid(env,"focused trace write/coverage failed");return false;}
        fprintf(stderr,"FOCUSED_CANDIDATE_TRACE depth=%d sources=%d candidates=%d\n",gGenericDepth+1,stateCount,count);
    }
'''


def prepare(root):
    out=root/'trace';out.mkdir(exist_ok=False);(out/'native').mkdir()
    shutil.copytree(root/'profile/source',out/'source')
    source=(out/'source'/CU).read_text()
    source=once(source,'// This workspace is independent',GLOBALS+'\n// This workspace is independent')
    source=body(source,'freeSemanticRuntime',lambda s: '''
    if(focusedTraceHostData)cudaFree(focusedTraceHostData);
    if(focusedTraceHostCount)cudaFree(focusedTraceHostCount);
    focusedTraceHostData=NULL;focusedTraceHostCount=NULL;
'''+s)
    source=body(source,'genericCheckedStageExplicitEdge',lambda s: once(s,'    return targetId;',CAPTURE+'\n    return targetId;'))
    source=body(source,'gpuSegmentProcessInput',lambda s: once(s,'    const int sourceTop = fixedPrefixWords + dynamicWords;',BEGIN+'\n    const int sourceTop = fixedPrefixWords + dynamicWords;'))
    source=body(source,'gpuSegmentProcessInput',lambda s: once(s,'    if (generatedTop > gGenericPeakHeapWords)',FLUSH+'\n    if (generatedTop > gGenericPeakHeapWords)'))
    (out/'source'/CU).write_text(source)
    command=json.loads((root/'profile/command.json').read_text())
    command=[x.replace(str(root/'profile'),str(out)) for x in command]
    (out/'command.json').write_text(json.dumps(command,indent=2))


def build(root):
    command=json.loads((root/'trace/command.json').read_text());started=time.monotonic()
    with (root/'trace-build.log').open('w') as log:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=proc.wait(timeout=2400)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            try:rc=proc.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);rc=proc.wait()
    info=dict(argv=command,exit_code=rc,seconds=time.monotonic()-started)
    if rc==0:info['sha256']=sha(Path(command[-1]))
    (root/'trace-build.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
    raise SystemExit(rc)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('action',choices=['prepare','build'])
    a=parser.parse_args()
    if not str(a.root.resolve()).startswith('/data/tmp/'):raise ValueError('isolated root required')
    if a.action=='prepare':prepare(a.root)
    else:build(a.root)
