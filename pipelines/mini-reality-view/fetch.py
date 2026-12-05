"""Fetch public pinned model files by verified ranges and validate their LFS digest."""
import concurrent.futures as cf
import hashlib,json,os,requests,sys,time
from pathlib import Path

w=Path(sys.argv[1])/'models'
VACE='Wan-AI/Wan2.1-VACE-1.3B-diffusers'
repos=[('venshow/drivingforward','121e38edbda76849d654c15eb4b5101c691620b7',['weights_SF.zip'],'df'),
       (VACE,'ec4d2cb062b548996b179d493fdd05340de702a1',['vae/','transformer/'],'vace'),
       ('tianweiy/CausVid','b545eb2728fc9d1515023a270b847f7b24b3aa89',['bidirectional_checkpoint2/model.pt'],'causvid')]
chunk=24*1024**2

def fetch_part(task):
    f,url,size,start,end=task
    if f.exists() and f.stat().st_size==end-start+1:return
    for attempt in range(6):
        try:
            r=requests.get(url+'?r='+str(start)+'&v='+str(time.time_ns()),headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(12,60))
            with r:
                r.raise_for_status()
                cr=r.headers.get('Content-Range')
                if cr!=f'bytes {start}-{end}/{size}' and not (r.status_code==200 and start==0 and end==size-1):raise ValueError((r.status_code,cr))
                tmp=f.with_suffix('.partial')
                with tmp.open('wb') as fh:
                    for buf in r.iter_content(1024**2):fh.write(buf)
                if tmp.stat().st_size!=end-start+1:raise ValueError('length')
                tmp.replace(f)
            return
        except Exception as e:
            if attempt==5:raise RuntimeError((f.name,type(e).__name__)) from None
            time.sleep(1+attempt)
def fetch_repo(spec):
    repo,rev,prefixes,dest=spec
    j=requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',timeout=25);j.raise_for_status()
    assert j.json()['sha']==rev
    for item in j.json()['siblings']:
        name=item['rfilename']
        if not any(name==p or (p.endswith('/') and name.startswith(p)) for p in prefixes):continue
        size=item['size'];sha=item.get('lfs',{}).get('sha256')
        path=w/dest/name
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists() and path.stat().st_size==size:continue
        url=f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
        if dest=='vace':
            url=f'https://www.modelscope.cn/models/{repo}/resolve/master/{name}'
        parts=path.parent/(path.name+'.parts');parts.mkdir(exist_ok=True)
        tasks=[(parts/f'{i//chunk:04}',url,size,i,min(size,i+chunk)-1) for i in range(0,size,chunk)]
        print('start',dest,name,size,flush=True)
        with cf.ThreadPoolExecutor(48 if dest=='causvid' else 6) as pool:list(pool.map(fetch_part,tasks))
        digest=hashlib.sha256(); git=hashlib.sha1(b'blob '+str(size).encode()+b'\0')
        temp=path.with_suffix(path.suffix+'.partial')
        with temp.open('wb') as out:
            for f,*_ in tasks:
                b=f.read_bytes();out.write(b);digest.update(b);git.update(b)
        if sha:assert digest.hexdigest()==sha
        else:assert git.hexdigest()==item['blobId']
        temp.replace(path)
        for f,*_ in tasks:f.unlink()
        parts.rmdir()
        print('verified',dest,name,digest.hexdigest(),flush=True)
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(fetch_repo,repos))
