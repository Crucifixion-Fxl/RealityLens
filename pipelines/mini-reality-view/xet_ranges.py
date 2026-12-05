import concurrent.futures as cf, json,sys,time
from pathlib import Path
import hf_xet
root=Path('/work'); target=root/'models/causvid/bidirectional_checkpoint2/model.pt.parts'
u='https://huggingface.co/api/models/tianweiy/CausVid/xet-read-token/b545eb2728fc9d1515023a270b847f7b24b3aa89'
s=hf_xet.XetSession()
group=s.new_download_stream_group(token_refresh_url=u)
size=11352649716
info=hf_xet.XetFileInfo('be5c1a6aa394d85e69fb47dedd75635d5fd4647420b59c425bb288354405303a',size)
chunk=24*1024**2
def download(i):
  path=target/f'{i:04}'
  if path.exists() or path.with_suffix('.partial').exists():return
  begin=i*chunk;end=min(size,begin+chunk)
  st=time.monotonic()
  temp=path.with_suffix('.xet')
  with temp.open('wb') as f:
    for b in group.download_stream(info,start=begin,end=end): f.write(b)
  assert temp.stat().st_size==end-begin
  if path.exists():temp.unlink()
  else:temp.replace(path)
  print(i,'size',end-begin,'seconds',round(time.monotonic()-st,2),flush=True)
if sys.argv[1]=='test':ids=[446,445,444,441]
else:ids=sorted(json.loads((root/'generator-ranges.json').read_text())['parts'],reverse=True)
with cf.ThreadPoolExecutor(4 if sys.argv[1]=='test' else 24) as p:list(p.map(download,ids))
group.finish()
