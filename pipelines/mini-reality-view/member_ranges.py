"""Complete the original generator's ZIP members from local chunks and pinned HTTP byte ranges."""
import concurrent.futures as cf
import json
import os
import time
import zipfile
from pathlib import Path
import requests
from generator_members import materialize

root=Path('/work');full=root/'models/causvid/bidirectional_checkpoint2/model.pt'
parts=full.parent/(full.name+'.parts'); target=root/'generator.pt'
meta=json.loads((root/'generator-ranges.json').read_text())
n=meta['archive_size'];required=set(meta['entries'])
chunk=24*2**20
url='https://huggingface.co/tianweiy/CausVid/resolve/b545eb2728fc9d1515023a270b847f7b24b3aa89/bidirectional_checkpoint2/model.pt'
def ranges():
    with zipfile.ZipFile(root/'model-sparse.pt') as z:
        infos=sorted(z.infolist(),key=lambda x:x.header_offset)
        intervals=[]
        for k,info in enumerate(infos):
            if info.filename.startswith('model/data/') and info.filename not in required:continue
            a=info.header_offset;b=infos[k+1].header_offset if k+1<len(infos) else z.start_dir
            while a<b:
                end=min(b,(a//chunk+1)*chunk,a+2*2**20)
                intervals.append((a,end));a=end
    return intervals

def read_local(a,b):
    base=parts/f'{a//chunk:04}'
    result=b''
    for f in [base,base.with_suffix('.partial'),base.with_suffix('.xet')]:
        try:
            with f.open('rb') as src:
                src.seek(a%chunk)
                buf=src.read(b-a)
        except FileNotFoundError:continue
        if len(buf)>len(result):result=buf
        if len(result)==b-a:break
    return result

def main():
    if target.exists() or full.exists():return
    file=root/'generator-exact.zip'
    with file.open('w+b') as dst:
        dst.truncate(n)
        tail=(root/'zip-tail').read_bytes()
        os.pwrite(dst.fileno(),tail,n-len(tail))
        missing=[]
        for a,b in ranges():
            local=read_local(a,b)
            if local:os.pwrite(dst.fileno(),local,a)
            if a+len(local)<b:missing.append((a+len(local),b))
        print('remaining generator bytes',sum(b-a for a,b in missing),'across',len(missing),'ranges',flush=True)
        def fill(pair):
            if target.exists() or full.exists():return
            a,b=pair
            for i in range(12):
                local=read_local(a,b)
                if local:os.pwrite(dst.fileno(),local,a);a+=len(local)
                if a==b:return
                try:
                    with requests.get(url+f'?generator-range={a}-{b-1}&retry={i}',
                                      headers={'Range':f'bytes={a}-{b-1}'},timeout=(10,30),stream=True) as r:
                        r.raise_for_status()
                        assert r.headers.get('Content-Range')==f'bytes {a}-{b-1}/{n}'
                        for buf in r.iter_content(128*1024):
                            os.pwrite(dst.fileno(),buf,a);a+=len(buf)
                        assert a==b
                    return
                except (AssertionError, requests.RequestException): time.sleep(.5)
            raise RuntimeError((a,b))
        # Most of the center is already receiving complete 24 MiB ranges. Work
        # backwards from the highest requested byte to meet those downloads.
        with cf.ThreadPoolExecutor(28) as pool:
            for k,_ in enumerate(pool.map(fill,reversed(missing))):
                if k%250==0:print('finished',k+1,'/',len(missing),flush=True)
    if not target.exists() and not full.exists():materialize(file,target)
if __name__=='__main__':main()
