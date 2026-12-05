"""Read the generator tensors from verified members of the pinned original PyTorch ZIP."""
import json,os,re,shutil,time,zipfile
from pathlib import Path
import torch
root=Path('/work')
state=root/'models/causvid/bidirectional_checkpoint2/model.pt'
meta=json.loads((root/'generator-ranges.json').read_text())
chunks=set(meta['parts'])
sparse=root/'model-sparse.pt'
parts=state.parent/(state.name+'.parts')
last=0
with sparse.open('r+b',buffering=0) as out:
    while chunks and not state.exists():
        found=[]
        for i in sorted(chunks):
            p=parts/f'{i:04}'
            if not p.is_file():continue
            try:
                with p.open('rb') as f:
                    out.seek(i*24*1024**2)
                    shutil.copyfileobj(f,out,1024*1024)
            except FileNotFoundError:continue
            found.append(i)
        chunks.difference_update(found)
        if time.monotonic()-last>60 or not chunks:
            print('generator ranges remaining',len(chunks),flush=True);last=time.monotonic()
        if chunks:time.sleep(5)
if state.exists():raise SystemExit(0)
from generator_members import materialize
if not (root/'generator.pt').exists():materialize(sparse,root/'generator.pt')
