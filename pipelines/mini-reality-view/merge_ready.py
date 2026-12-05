"""Release inference when all generator members pass ZIP CRC, across both transfers."""
import os,time,zipfile,json
from pathlib import Path
from generator_members import materialize
root=Path('/work')
dest=root/'generator-exact.zip'
full=root/'models/causvid/bidirectional_checkpoint2/model.pt'
parts=full.parent/(full.name+'.parts')
g=root/'generator.pt'
meta=json.loads((root/'generator-ranges.json').read_text())
need=set(meta['entries'])
part_size=24*2**20
copied={}
with dest.open('r+b',buffering=0) as out:
    while need and not g.exists() and not full.exists():
        for i in meta['parts']:
            p=parts/f'{i:04}';candidates=[]
            for q in (p,p.with_suffix('.partial'),p.with_suffix('.xet')):
                try:candidates.append((q.stat().st_size,q))
                except FileNotFoundError:continue
            if not candidates:continue
            size,q=max(candidates)
            done=copied.get(i,0)
            if done>=size:continue
            try:
                with q.open('rb') as src:
                    src.seek(done)
                    while done<size:
                        b=src.read(min(1024*1024,size-done))
                        if not b:break
                        os.pwrite(out.fileno(),b,i*part_size+done);done+=len(b)
                copied[i]=done
            except FileNotFoundError:continue
        with zipfile.ZipFile(dest) as archive:
            for name in list(need):
                try:
                    with archive.open(name) as src:
                        while src.read(2**20):pass
                    need.remove(name)
                except (zipfile.BadZipFile,RuntimeError,EOFError):pass
        print('generator records passing CRC',len(meta['entries'])-len(need),'/',len(meta['entries']),flush=True)
        if need:time.sleep(20)
if not need and not g.exists() and not full.exists():materialize(dest,g)
