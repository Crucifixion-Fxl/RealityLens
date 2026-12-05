"""Resume and validate public model files, prioritizing video codec and generator weights."""
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

root = Path(sys.argv[1])/'models'
vace = 'Wan-AI/Wan2.1-VACE-1.3B-diffusers'
causvid = 'tianweiy/CausVid'
chunk = 24*1024**2
def metadata(repo, rev):
    r=requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',timeout=25)
    r.raise_for_status()
    assert r.json()['sha'] == rev
    return r.json()['siblings']

def download_part(task):
    f, start, end, size, url, alt = task
    length=end-start+1
    if f.is_file() and f.stat().st_size==length:return
    tmp=f.with_suffix('.partial')
    last=None
    for i in range(12):
        pos=tmp.stat().st_size if tmp.exists() else 0
        if pos == length:break
        if pos > length:raise ValueError((f,pos,length))
        s=start+pos
        try:
            use=alt if i%3==2 else url
            with requests.get(use+f'?range={s}-{end}&rev=2&retry={i}',headers={'Range':f'bytes={s}-{end}'},
                              stream=True, timeout=(12,40)) as r:
                r.raise_for_status()
                if r.headers.get('Content-Range')!=f'bytes {s}-{end}/{size}' and not (r.status_code==200 and s==0 and end==size-1):
                    raise ValueError((r.status_code,r.headers.get('Content-Range')))
                with tmp.open('ab') as out:
                    for data in r.iter_content(256*1024):out.write(data)
        except (ValueError,requests.RequestException) as e:last=type(e).__name__;time.sleep(min(5,i))
    if tmp.stat().st_size!=length:raise RuntimeError((f,last))
    tmp.replace(f)

def file(job):
    repo,rev,dest,item,n=job
    size=item['size'];name=item['rfilename'];path=root/dest/name
    path.parent.mkdir(parents=True,exist_ok=True)
    def validate(p):
        digest=hashlib.sha256();git=hashlib.sha1(f'blob {size}'.encode()+b'\0')
        with p.open('rb') as fh:
            for b in iter(lambda:fh.read(8*1024**2),b''):digest.update(b);git.update(b)
        if item.get('lfs'):assert digest.hexdigest()==item['lfs']['sha256']
        else:assert git.hexdigest()==item['blobId']
        print('verified',name,digest.hexdigest(),flush=True)
    if path.exists():validate(path);return
    url=f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
    alt=url.replace('huggingface.co','hf-mirror.com') if dest=='causvid' else url
    if dest=='vace':url=f'https://www.modelscope.cn/models/{repo}/resolve/master/{name}'
    parts=path.parent/(path.name+'.parts');parts.mkdir(exist_ok=True)
    tasks=[(parts/f'{i//chunk:04}',i,min(size,i+chunk)-1,size,url,alt) for i in range(0,size,chunk)]
    print('fetch',name,'chunks',len(tasks),'workers',n,flush=True)
    queue=tasks
    if dest=='causvid':
        important=set(json.loads((root.parent/'generator-ranges.json').read_text())['parts'])
        queue=sorted(tasks,key=lambda t:(int(t[0].name) not in important, int(t[0].name)))
    with cf.ThreadPoolExecutor(n) as p:list(p.map(download_part,queue))
    tmp=path.with_suffix(path.suffix+'.partial')
    with tmp.open('wb') as out:
        for f,*_ in tasks:
            with f.open('rb') as r:
                for b in iter(lambda:r.read(4*1024**2),b''):out.write(b)
    validate(tmp);tmp.replace(path)
    for f,*_ in tasks:f.unlink()
    parts.rmdir()

jobs=[]
for repo,rev,dest in [(vace,'ec4d2cb062b548996b179d493fdd05340de702a1','vace'),
                      (causvid,'b545eb2728fc9d1515023a270b847f7b24b3aa89','causvid')]:
    for item in metadata(repo,rev):
        name=item['rfilename']
        if dest=='causvid' and name!='bidirectional_checkpoint2/model.pt':continue
        if dest=='vace' and not name.startswith(('vae/','transformer/')):continue
        jobs.append((repo,rev,dest,item,72 if dest=='causvid' else 12))
with cf.ThreadPoolExecutor(len(jobs)) as p:
    for f in cf.as_completed([p.submit(file,j) for j in jobs]):f.result()
