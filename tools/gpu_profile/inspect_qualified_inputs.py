#!/usr/bin/env python3
"""Bounded offline structural inventory; not a state/identity or replay oracle."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

TRACE = Path('/data/tmp/tlc-bounded-oracle17-20261106.1GMd0x/level-17/diagnostic-results/layer-comparisons/depth-000017')
TAGS = {0:'NULL',1:'BOOL',2:'INT',3:'MODEL',4:'TUPLE',5:'SET',6:'FUNCTION',7:'RECORD',8:'INTERVAL',9:'STRING',255:'OPAQUE'}


def inspect(path):
    with path.open('rb') as file:
        raw = file.read(88); h = struct.unpack('<11q',raw)
        magic,version,_,variables,perms,models,count,width,words,status,overflow = h
        if (magic != 0x4750555452433031 or version != 1 or not 0 < variables <= 128 or
                not 0 < perms <= 4096 or not 0 < models <= 4096 or not 0 < count <= 1048576 or
                width != 8+2*variables+3*perms or words <= 0 or status or overflow):
            raise ValueError('unsupported/incomplete old trace')
        record_start = 8*(11+perms*models+2*models)
        heap_start = record_start+8*count*width
        if heap_start+8*words != path.stat().st_size:raise ValueError('old trace length mismatch')
        cache = {}; reads = 0
        def word(offset):
            nonlocal reads
            if not 0 <= offset < words:raise ValueError('heap offset outside recorded heap')
            if offset not in cache:
                reads += 1
                if reads > 262144:raise ValueError('2MiB per-file read budget')
                file.seek(heap_start+offset*8);b=file.read(8)
                if len(b)!=8:raise ValueError('truncated word')
                cache[offset] = struct.unpack('<q',b)[0]
            return cache[offset]
        def summarize(roots):
            visited=set();by_tag=Counter();by_arity={};depth_max=0;visits=0
            def walk(offset,depth,ancestors):
                nonlocal visits,depth_max
                visits+=1
                if visits>100000 or depth>128 or offset in ancestors:raise ValueError('traversal bound/cycle')
                header=word(offset)&((1<<64)-1);tag=header>>56;arity=(header>>32)&0xffffff;aux=header&0xffffffff
                if tag not in TAGS or arity>1048576:raise ValueError('unsupported tag/arity')
                visited.add(offset);by_tag[TAGS[tag]]+=1;depth_max=max(depth_max,depth)
                by_arity[TAGS[tag]]=max(by_arity.get(TAGS[tag],0),arity)
                if tag in [4,5]:first,n=offset+1,arity
                elif tag==7:first,n=offset+1+arity,arity
                elif tag==6:first,n=(offset+3,arity) if aux==1 else (offset+1,2*arity)
                else:return
                if first+n>words:raise ValueError('payload outside heap')
                for i in range(n):walk(word(first+i),depth+1,ancestors|{offset})
            for root in roots:walk(root,0,set())
            return dict(reference_visits=visits,unique_offsets=len(visited),max_depth=depth_max,
                        tag_visits=dict(by_tag),max_arity_by_tag=by_arity)
        selections=[]
        for index in sorted({0,count//2,count-1}):
            file.seek(record_start+index*width*8);record=struct.unpack('<'+'q'*width,file.read(width*8))
            if record[2]!=4 or record[4] not in [0,1] or record[5]<=0:
                raise ValueError('incomplete selected candidate')
            selections.append(dict(index=index,action=((record[0]>>48)&65535)-1,
                inserted=record[4],observed_id=record[5],
                source_structure=summarize(record[8:8+variables]),
                target_structure=summarize(record[8+variables:8+2*variables])))
        return dict(path=str(path),bytes=path.stat().st_size,header_sha256=hashlib.sha256(raw).hexdigest(),
                    variables=variables,permutations=perms,model_values=models,candidates=count,
                    selected_records=selections,heap_bytes_actually_read=reads*8,
                    payload_sha256='NOT_COMPUTED: bounded offline access',
                    selection='first/middle/last record per file; not random, quantile or tail coverage')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    output=a.root/'deep-proxy-structure.json'
    if output.exists():raise ValueError('do not overwrite existing inventory')
    result=dict(traces=[inspect(p) for p in sorted(TRACE.glob('gpu-trace-*.bin'))],
                scope='Offline old symmetric-model structural inventory only; no GPU, no current semantics verification, no visited replay')
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(files=len(result['traces']),selected_records=sum(len(t['selected_records']) for t in result['traces']),
                         bytes_read=sum(t['heap_bytes_actually_read'] for t in result['traces']))))
