from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,hashlib,shutil,sys,time
src = Path('tmp/chase-v2/lib/gsplat/cuda/csrc/third_party/glm')
dst = Path(sys.argv[1])/'raster/third_party/glm'
rev = '5c46b9c07008ae65cb81ab79cd677ecc1934b903'
rows = requests.get(f'https://api.github.com/repos/g-truc/glm/git/trees/{rev}?recursive=1',timeout=20).json()['tree']
def fetch(x):
 p=dst/x['path']; local=src/x['path']
 b=local.read_bytes() if local.is_file() else b''
 def ok(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==x['sha']
 for n in range(4):
  if ok(b):break
  r=requests.get(f'https://raw.githubusercontent.com/g-truc/glm/{rev}/'+x['path'],timeout=20);r.raise_for_status();b=r.content
 assert ok(b)
 p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
with ThreadPoolExecutor(18) as pool:list(pool.map(fetch,[x for x in rows if x['type']=='blob' and x['path'].startswith('glm/')]))
print('glm verified',flush=True)
