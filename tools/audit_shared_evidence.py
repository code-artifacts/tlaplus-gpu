#!/usr/bin/env python3
"""Inventory existing full-run claims; preserve failed and incomparable records."""
import argparse
import json
from pathlib import Path
from run_four_model_current import REPO, JAR, digest, save

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); out=args.out.resolve()
    if not str(out).startswith('/data/tmp/'): raise ValueError('isolated root required')
    rows=[]; scanned=0
    for root in (REPO/'experiment',Path('/data/tmp')):
        for log in root.rglob('run.log'):
            if not log.is_file() or log.stat().st_size>16777216: continue
            scanned+=1
            text=log.read_text(errors='replace')
            if 'TLC2 Version' not in text: continue
            models=[name for name,token in [('Dijkstra','/Dijkstra/MC.tla'),('KVStore','MCKVsnap.tla'),
                    ('CoffeeCan','CoffeeCan.tla')] if token in text]
            if not models: continue
            commands={}
            for name in ('command.json','result.json','command.sh'):
                f=log.parent/name
                if f.is_file(): commands[name]=f.read_text(errors='replace')
            rows.append(dict(log=str(log),models=models,log_sha256=digest(log),
                complete_success='Model checking completed. No error has been found.' in text,
                failure='Error:' in text or 'Exception' in text,
                final_lines=text.splitlines()[-15:],commands=commands,
                caveat='completion text alone does not establish equal checks or artifact provenance'))
    protected=[JAR,REPO/'libtlc_gpu_checked_semantic.so']
    protected+=list((REPO/'experiment/simple').glob('Dijkstra/*.cfg'))
    protected+=list((REPO/'experiment/simple').glob('KVStore/*.cfg'))
    protected+=list((REPO/'experiment/simple').glob('CoffeeCan/*.cfg'))
    protected+=list((REPO/'experiment/simple').glob('MultiPaxos-SMR/*.cfg'))
    save(out/'full-run-audit.json',dict(scanned_small_run_logs=scanned,records=rows,
        successful_completion_claims=sum(r['complete_success'] for r in rows),
        scope='run.log under experiment and /data/tmp, <=16MiB; other log names/locations UNKNOWN',
        protected={str(f):digest(f) for f in protected}))
    print(json.dumps(dict(scanned=scanned,full_tlc_records=len(rows),success_claims=sum(r['complete_success'] for r in rows))))

if __name__=='__main__':main()
