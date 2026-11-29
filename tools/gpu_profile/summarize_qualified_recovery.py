#!/usr/bin/env python3
"""Inspect this stage's component evidence without making TLC timing claims."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3


def summarize(root):
    database = root/'component/api-trace/capture.sqlite'
    connection = sqlite3.connect('file:'+str(database)+'?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    rows = [dict(row) for row in connection.execute(
        'SELECT s.value AS name,r.start,r.end,r.correlationId,r.returnValue '
        'FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id '
        'ORDER BY r.start')]
    copies = [dict(row) for row in connection.execute(
        'SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start')]
    kernels = [dict(row) for row in connection.execute(
        'SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start')]
    windows = []
    begin = None
    for index, row in enumerate(rows):
        if begin is None and row['name'].startswith('cudaMemsetAsync'):
            begin = index
        if begin is not None and row['name'].startswith('cudaStreamSynchronize'):
            window = rows[begin:index+1]
            transfers = [x for x in window if x['name'].startswith('cudaMemcpyAsync')]
            forbidden = [x for x in window if x['name'].startswith((
                'cudaMalloc', 'cudaHostAlloc', 'cudaMemcpyToSymbol',
                'cudaMemcpyFromSymbol', 'cudaDeviceSynchronize', 'cudaFree'))
                or x['name'].split('_')[0] == 'cudaMemcpy']
            correlated = [copy for copy in copies if copy['correlationId'] in
                          [transfer['correlationId'] for transfer in transfers]]
            launches = [x['correlationId'] for x in window if x['name'].startswith('cudaLaunchKernel')]
            kernel_streams = sorted({k['streamId'] for k in kernels if k['correlationId'] in launches})
            copy_streams = sorted({copy['streamId'] for copy in correlated})
            passed = (len(transfers) == 1 and len(correlated) == 1 and
                      not forbidden and row['returnValue'] == 0 and
                      kernel_streams == copy_streams and len(copy_streams) == 1 and
                      all(copy['end'] <= row['end'] for copy in correlated))
            windows.append(dict(api=window, transfers=correlated,
                kernel_streams=kernel_streams, forbidden=forbidden,
                fence_covers_copy=passed))
            begin = None
    recovery = {}
    for mode in ['off-0','count-0','count-127','cycles-0']:
        text = (root/'component/runs'/mode/'run.log').read_text()
        recovery[mode] = [dict(depth=int(m[1]), copy_event_ms=float(m[2]),
            reset_enqueue_ns=int(m[3]),copy_enqueue_ns=int(m[4]),host_emit_ns=int(m[5]))
            for m in re.finditer(r'QUALIFIED_RECOVERY depth=(\d+) copy_event_ms=([\d.]+) '
                r'reset_enqueue_ns=(\d+) copy_enqueue_ns=(\d+) host_emit_ns=(\d+)',text)]
    result = dict(scope='COMPONENT_ONLY_NOT_CALIBRATION',
        database_sha256=hashlib.sha256(database.read_bytes()).hexdigest(),
        windows=windows, all_three_pass=len(windows)==3 and all(w['fence_covers_copy'] for w in windows),
        recovery=recovery, runtime_api=rows,
        caveat='Nsight/component data confirms ordering, not TLC overlap or low overhead.')
    output = root/'component-recovery-audit.json'
    with output.open('x') as target:
        json.dump(result,target,indent=2);target.write('\n')
    print(json.dumps(dict(output=str(output),all_three_pass=result['all_three_pass'],recovery=recovery),indent=2))
    if not result['all_three_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    summarize(parser.parse_args().root)
