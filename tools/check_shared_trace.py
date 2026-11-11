#!/usr/bin/env python3
"""Strict, bounded offline validation of the preserved native diagnostic segments."""
import argparse
import mmap
from pathlib import Path
import struct
from run_four_model_current import save, digest

def check(directory, layers=12):
    paths=sorted(directory.glob('segment-*.bin'))
    if len(paths)!=layers: raise ValueError('missing/extra segment')
    identities={}; reverse={}; rows=[]
    for sequence,path in enumerate(paths):
        if path.name!='segment-%06d.bin'%sequence: raise ValueError('sequence/name mismatch')
        with path.open('rb') as file, mmap.mmap(file.fileno(),0,access=mmap.ACCESS_READ) as data:
            if len(data)<64 or len(data)>536870912: raise ValueError('snapshot budget')
            magic,variables,words,width,count,base,sources,ordinal=struct.unpack_from('=8q',data)
            if (magic!=0x5348504149523031 or ordinal!=sequence or variables<1 or variables>128
                    or words<0 or width!=8+2*variables or count<0 or count>131072
                    or base!=0 or sources<1 or len(data)!=64+8*words+8*width*count):
                raise ValueError('shape/sequence/completeness')
            inserts=0; covered=set(); local={}
            for index in range(count):
                offset=64+8*words+8*width*index
                source,branch,permutation,fp,secondary,stable,inserted,source_id=struct.unpack_from('=8q',data,offset)
                if (source<0 or source>=sources or branch<0 or permutation<0 or stable<=0
                        or source_id<=0 or inserted not in (0,1)):
                    raise ValueError('invalid record')
                pair=(fp,secondary); previous=identities.setdefault(stable,pair)
                if previous!=pair or reverse.setdefault(pair,stable)!=stable: raise ValueError('pair/ID inconsistent')
                local[pair]=local.get(pair,0)+inserted
                if local[pair]>1: raise ValueError('duplicate accepted')
                covered.add(source); inserts+=inserted
                for root in struct.unpack_from('=%dq'%(2*variables),data,offset+64):
                    if root<0 or root>=words: raise ValueError('root outside snapshot')
            if len(covered)!=sources: raise ValueError('incomplete source coverage')
            rows.append(dict(sequence=sequence,sources=sources,candidates=count,accepted=inserts,
                             bytes=len(data),sha256=digest(path)))
    return dict(status='PASS',layers=rows,distinct_target_ids=len(identities),
                scope='single-segment-per-layer fixtures; exact record/ID validation; no sampling')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    p.add_argument('--layers',type=int,default=12);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); result=check(a.directory,a.layers);save(a.output,result)
    print(result['status'],len(result['layers']),result['distinct_target_ids'])

if __name__=='__main__':main()
