from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,requests,shutil,time
base=Path('/work/models/vace/transformer')
p=base/'diffusion_pytorch_model-00002-of-00002.safetensors'
if p.exists():raise SystemExit()
d=base/(p.name+'.parts')
rev='ec4d2cb062b548996b179d493fdd05340de702a1'
repo='Wan-AI/Wan2.1-VACE-1.3B-diffusers'
mf=requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',timeout=15).json()
item=next(v for v in mf['siblings'] if v['rfilename'].endswith(p.name))
chunk=24*2**20
n=item['size']
def fetch(t):
 start,end=t
 for i in range(4):
  try:
   if i%2:url=f'https://huggingface.co/{repo}/resolve/{rev}/{item["rfilename"]}'
   else:url=f'https://www.modelscope.cn/models/{repo}/resolve/master/{item["rfilename"]}'
   r=requests.get(url+f'?range=finish{start}&n={i}',headers={'Range':f'bytes={start}-{end}'},timeout=(6,18))
   assert r.headers.get('Content-Range')==f'bytes {start}-{end}/{n}'
   assert len(r.content)==end-start+1
   return r.content
  except (ValueError,AssertionError,requests.RequestException):continue
 raise RuntimeError((start,end))
for part in sorted(d.glob('*.partial')):
 try:
  with part.open('rb') as fd:data=fd.read()
 except FileNotFoundError:continue
 ix=int(part.stem);st=ix*chunk;end=min(n,st+chunk)
 tasks=[(a,min(a+1024**2,end)-1) for a in range(st+len(data),end,1024**2)]
 with ThreadPoolExecutor(8) as ex:tail=b''.join(ex.map(fetch,tasks))
 q=d/part.stem
 if not q.exists():
  tmp=d/(part.stem+'.rescue');tmp.write_bytes(data+tail);tmp.replace(q)
if p.exists():raise SystemExit()
if not all((d/f'{i:04}').exists() for i in range((n+chunk-1)//chunk)):raise SystemExit()
digest=hashlib.sha256();tmp=base/(p.name+'.verified')
with tmp.open('wb') as out:
 for i in range((n+chunk-1)//chunk):
  data=(d/f'{i:04}').read_bytes();out.write(data);digest.update(data)
assert digest.hexdigest()==item['lfs']['sha256']
tmp.replace(p)
print('independent VACE shard verified',digest.hexdigest(),flush=True)
