"""Mirror every object in the three AV2 Sensor splits, with a separate lane for training-critical files."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
from threading import local
import time
from urllib.parse import quote
import xml.etree.ElementTree as ET

import requests


S3 = 'https://argoverse.s3.amazonaws.com/'
PREFIX = 'datasets/av2/sensor/'
session = local()


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=p.parent, delete=False) as f:
        json.dump(obj, f, separators=(',', ':'))
        f.write('\n')
    Path(f.name).replace(p)


def get(url, params=None):
    if not hasattr(session,'http'):
        session.http = requests.Session()
    for attempt in range(7):
        try:
            r = session.http.get(url, params=params, timeout=(12,90))
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 6:
                raise
            time.sleep(min(45,2**attempt))


def listing(prefix, delimiter=False):
    params = {'list-type':'2','prefix':prefix}
    if delimiter:
        params['delimiter'] = '/'
    while True:
        doc = ET.fromstring(get(S3, params).content)
        yield doc
        if doc.findtext('{*}IsTruncated') == 'false':
            break
        params['continuation-token'] = doc.findtext('{*}NextContinuationToken')
        if not params['continuation-token']:
            raise ValueError('Incomplete S3 listing')


def roster(state):
    path = state/'official.json'
    if path.exists():
        return read(path)
    result = {}
    for split,n in [('train',700),('val',150),('test',150)]:
        prefix = PREFIX+split+'/'
        ids = sorted(p.findtext('{*}Prefix')[len(prefix):].strip('/') for doc in listing(prefix,True)
                     for p in doc.findall('{*}CommonPrefixes'))
        if len(set(ids)) != n or len(ids) != n:
            raise ValueError((split,len(ids)))
        result[split] = ids
    assert len(set().union(*result.values())) == 1000
    write(path,result)
    return result


def catalog(state,split,log):
    path = state/'catalog'/split/(log+'.json')
    if path.exists(): return read(path)
    prefix = PREFIX+split+'/'+log+'/'
    records = {}
    for doc in listing(prefix):
        for p in doc.findall('{*}Contents'):
            key = p.findtext('{*}Key')[len(prefix):]
            if not key or key.endswith('/'): continue
            if key.startswith('/') or '..' in Path(key).parts: raise ValueError(key)
            records[key] = [int(p.findtext('{*}Size')),p.findtext('{*}ETag').strip('"')]
    if not records: raise ValueError('Empty official route: '+log)
    write(path,records)
    return records


def prepare_index(args):
    official = roster(args.state)
    def index(job):
        split,log = job
        records=catalog(args.state,split,log)
        city=[Path(k).stem.split('____')[-1] for k in records if '_ground_height_surface____' in k]
        if len(city)>1: raise ValueError((log,city))
        return dict(log=log,source=split,city=city[0] if city else 'unknown',objects=len(records),
                    bytes=sum(x[0] for x in records.values()),labels='annotations.feather' in records)
    def jobs(split): return [(split,log) for log in official[split]]
    with ThreadPoolExecutor(26) as pool:
        val=list(pool.map(index,jobs('val')))
        splitfile=args.fit/'split.json'
        if splitfile.is_file():
            seen=set(read(splitfile)['previously_viewed_val'])
        else:
            seen=set()
            old=read(args.scratch/'scaled/eval-split.json')
            for g in old['routes'].values(): seen.update(g)
            seen.update(p.name for p in args.legacy.iterdir() if p.is_dir())
            seen &= set(official['val'])
        buckets=defaultdict(list)
        for v in val: buckets[v['city']].append(v['log'])
        # Largest remainders give exactly 75 validation drives while preserving each city's representation.
        quotas={c:len(ids)//2 for c,ids in buckets.items()}
        for c in sorted((c for c in quotas if len(buckets[c])%2), key=lambda c:(-len(buckets[c]),c))[:75-sum(quotas.values())]:
            quotas[c]+=1
        dev=[]
        for c,ids in sorted(buckets.items()):
            known=sorted(seen.intersection(ids))
            rest=sorted(set(ids)-seen); random.Random('av2-full-v1:'+c).shuffle(rest)
            assert len(known)<=quotas[c]
            dev.extend(known+rest[:quotas[c]-len(known)])
        groups=dict(train=official['train'],val=sorted(dev),test=sorted(set(official['val'])-set(dev)),official_test=official['test'])
        assert [len(set(v)) for v in groups.values()]==[700,75,75,150] and len(set().union(*groups.values()))==1000
        splitinfo=dict(routes=groups,previously_viewed_val=sorted(seen),seed='av2-full-v1',val_source='official val',test_source='official val',city_quota_val=quotas)
        if splitfile.exists() and read(splitfile)!=splitinfo: raise ValueError('Frozen split mismatch')
        write(splitfile,splitinfo)
        rows=val+list(pool.map(index,jobs('train')+jobs('test')))
    result=dict(routes=len(rows),objects=sum(r['objects'] for r in rows),bytes=sum(r['bytes'] for r in rows),logs=rows)
    write(args.fit/'source-inventory.json',result)
    print('INDEX',result['routes'],result['objects'],result['bytes'],flush=True)


class Mirror:
    def __init__(self,args,split,log):
        self.root=args.raw/split/log
        self.remote=S3+PREFIX+split+'/'+log+'/'
        self.records=catalog(args.state,split,log)
        self.old=[args.scratch/split/log,args.scratch/'scaled'/split/log,args.legacy/log]
        for p in (args.scratch/'five-step600').glob('*/plan.json'):
            if read(p).get('log_id')==log: self.old.append(p.parent/'source')
        self.split=split
        self.log=log

    def file(self,key,verify_existing=False):
        size,etag=self.records[key]
        dest=self.root/key
        # Published files in this private mirror are always verified before atomic rename.
        if dest.is_file() and dest.stat().st_size==size:
            if not verify_existing or hashlib.md5(dest.read_bytes()).hexdigest()==etag: return
        dest.parent.mkdir(parents=True,exist_ok=True)
        data=None
        for directory in self.old:
            p=directory/key
            if not p.is_file() or p.stat().st_size!=size: continue
            candidate=p.read_bytes()
            if hashlib.md5(candidate).hexdigest()!=etag: continue
            try:
                os.link(p,dest)
                return
            except OSError as err:
                if err.errno not in (errno.EXDEV,errno.EEXIST,errno.EPERM): raise
            data=candidate
            break
        while shutil.disk_usage(self.root).free < 35*(1024**3):
            print('Waiting for 35 GiB filesystem headroom',flush=True)
            time.sleep(60)
        url=self.remote+quote(key,safe='/')
        if data is not None:
            checksum=etag
        elif '-' in etag:
            count=int(etag.rsplit('-',1)[1])
            parts=[get(url,{'partNumber':i}).content for i in range(1,count+1)]
            checksum=hashlib.md5(b''.join(hashlib.md5(p).digest() for p in parts)).hexdigest()+'-'+str(count)
            data=b''.join(parts)
        else:
            data=get(url).content
            checksum=hashlib.md5(data).hexdigest()
        if len(data)!=size or checksum!=etag: raise IOError('Failed S3 size/ETag: '+url)
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
            f.write(data)
        Path(f.name).replace(dest)


def mirror_drive(args,split,log,workers=24):
    marker=args.state/'raw-ready'/(log+'.json')
    if marker.exists(): return
    source=Mirror(args,split,log)
    with ThreadPoolExecutor(workers) as pool: list(pool.map(lambda k:source.file(k,verify_existing=True),source.records))
    n=sum(s for s,_ in source.records.values())
    write(marker,dict(split=split,log=log,objects=len(source.records),bytes=n))
    print('RAW',split,log,n,flush=True)


def download(args):
    official=roster(args.state)
    done=args.state/'raw-ready'
    # Start with the unlabelled split while the priority lane stages labelled ring-camera inputs.
    queue=[(g,k) for g in ('test','train','val') for k in official[g]]
    def retry_drive(job):
        while True:
            try:
                mirror_drive(args,*job)
                return
            except (requests.RequestException, OSError) as err:
                print('RETRY RAW',job,repr(err),flush=True)
                time.sleep(45)
    with ThreadPoolExecutor(6) as pool: list(pool.map(retry_drive,queue))
    rows=[read(done/(log+'.json')) for _,log in queue]
    totals=dict(routes=len(rows),bytes=sum(x['bytes'] for x in rows),objects=sum(x['objects'] for x in rows))
    while not (args.fit/'source-inventory.json').exists(): time.sleep(20)
    plan=read(args.fit/'source-inventory.json')
    if any(plan[k]!=v for k,v in totals.items()): raise ValueError('Completed mirror differs from the official inventory')
    write(args.fit/'download-complete.json',totals)


def reuse_local(args):
    official=roster(args.state)
    by_id={log:split for split,ids in official.items() for log in ids}
    sources=[(p.name,p) for base in [args.legacy,args.scratch/'train',args.scratch/'scaled/val']
             for p in base.glob('*') if p.is_dir() and p.name in by_id]
    sources.extend((read(p)['log_id'],p.parent/'source') for p in (args.scratch/'five-step600').glob('*/plan.json'))
    def seed(item):
        log,directory=item
        split=by_id[log]
        local=[args.state/'catalog'/split/(log+'.json'),args.scratch/'selection'/(log+'.objects.json'),
               args.scratch/'scaled/selection'/(log+'.objects.json')]
        records=next((read(p) for p in local if p.is_file()),None)
        if records is None: records=catalog(args.state,split,log)
        for k,(n,h) in records.items():
            src=directory/k; dst=args.raw/split/log/k
            if not src.is_file() or src.stat().st_size!=n or dst.exists(): continue
            if hashlib.md5(src.read_bytes()).hexdigest()!=h: continue
            dst.parent.mkdir(parents=True,exist_ok=True)
            try: os.link(src,dst)
            except FileExistsError: pass
    with ThreadPoolExecutor(5) as pool: list(pool.map(seed,sources))
    print('Finished local checksum reuse',len(sources),'route directories',flush=True)


def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['index','mirror','reuse'])
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--scratch',type=Path,required=True)
    p.add_argument('--fit',type=Path,required=True)
    p.add_argument('--legacy',type=Path,required=True)
    a=p.parse_args(); a.state=a.scratch/'full'
    return a


if __name__=='__main__':
    a=arguments()
    with (a.state/(a.action+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'index':prepare_index,'mirror':download,'reuse':reuse_local}[a.action](a)
