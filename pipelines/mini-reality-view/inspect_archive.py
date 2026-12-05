"""Read storage ranges from the pinned PyTorch ZIP without unpickling classes."""
from collections import OrderedDict
import io,json,pickle,requests,struct,sys,zipfile
from pathlib import Path
root=Path(sys.argv[1])
base=root/'models/causvid/bidirectional_checkpoint2/model.pt.parts'
size=11352649716
url='https://huggingface.co/tianweiy/CausVid/resolve/b545eb2728fc9d1515023a270b847f7b24b3aa89/bidirectional_checkpoint2/model.pt'
def read_tail():
 tail=root/'zip-tail'
 if not tail.exists():
  begin=size-384*1024
  r=requests.get(url+'?range=zip-tail-384k',headers={'Range':f'bytes={begin}-{size-1}'},timeout=30)
  r.raise_for_status();assert len(r.content)==size-begin
  tail.write_bytes(r.content)
 return tail.read_bytes()
tail=read_tail(); dest=root/'model-sparse.pt'
with dest.open('wb') as f:
 f.write((base/'0000').read_bytes());f.seek(size-len(tail));f.write(tail)
class Metadata(pickle.Unpickler):
 def persistent_load(self,obj):
  assert obj[0]=='storage'
  return obj[2]
 def find_class(self,module,name):
  return {('collections','OrderedDict'):OrderedDict,('torch._tensor','_rebuild_from_type_v2'):lambda fn,cls,args,state:fn(*args),
          ('torch._utils','_rebuild_tensor_v2'):lambda storage,*args:storage,('torch','Tensor'):object,
          ('torch','FloatStorage'):object}[(module,name)]
with zipfile.ZipFile(dest) as z:
 data=Metadata(io.BytesIO(z.read('model/data.pkl'))).load()
 entries=[z.getinfo(f'model/data/{s}') for s in sorted(set(data['generator'].values()))]
 chunk=24*1024**2
 ids=set()
 for e in entries:
  n=len(e.filename)
  begin=e.header_offset
  end=begin+30+n+100+e.file_size
  ids.update(range(begin//chunk,1+end//chunk))
 rows=dict(entries=[e.filename for e in entries],parts=sorted(ids),archive_size=size,tail_len=len(tail))
 (root/'generator-ranges.json').write_text(json.dumps(rows))
 print('verified ZIP directory. generator tensors',len(data['generator']),'storages',len(entries),'needed part count',len(ids),'min/max',min(ids),max(ids),'parts 0:20',sorted(ids)[:20],'last',sorted(ids)[-12:],flush=True)
 print('payload bytes',sum(e.file_size for e in entries),'crc entries',sum(bool(e.CRC) for e in entries))
