"""Materialize only original 'generator' tensors from their CRC-verified ZIP records."""
from collections import OrderedDict
from pathlib import Path
import io
import os
import pickle
import sys
import zipfile
import torch

class GeneratorMetadata(pickle.Unpickler):
    def persistent_load(self, obj):
        assert obj[0] == 'storage' and obj[1] == 'float32'
        return obj[2],obj[4]

    def find_class(self, module, name):
        return {
            ('collections','OrderedDict'): OrderedDict,
            ('torch._tensor','_rebuild_from_type_v2'): lambda fn,cls,args,state: fn(*args),
            ('torch._utils','_rebuild_tensor_v2'): lambda storage,offset,size,stride,*rest: (storage,offset,size,stride),
            ('torch','Tensor'): object,
            ('torch','FloatStorage'): 'float32',
        }[(module,name)]

def materialize(path,output):
    state={}
    with zipfile.ZipFile(path) as archive:
        meta=GeneratorMetadata(io.BytesIO(archive.read('model/data.pkl'))).load()['generator']
        assert len(meta)==825 and sys.byteorder=='little'
        for name,((key,n),offset,size,stride) in meta.items():
            entry=archive.getinfo(f'model/data/{key}')
            assert entry.CRC and entry.file_size==4*n
            # zipfile validates each complete member's CRC32 before providing the bytes.
            storage=torch.frombuffer(bytearray(archive.read(entry)),dtype=torch.float32)
            state[name]=storage.as_strided(tuple(size),tuple(stride),int(offset))
    tmp=output.with_suffix(f'.{os.getpid()}.from-members.tmp')
    torch.save(state,tmp);os.replace(tmp,output)
    print(len(state),'original generator tensor records verified',flush=True)

if __name__=='__main__':
    materialize(Path(sys.argv[1]),Path(sys.argv[2]))
