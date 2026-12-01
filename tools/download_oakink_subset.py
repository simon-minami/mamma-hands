"""Select 24 complete four-view groups by fixed byte positions, before inference."""
from pathlib import Path
import io,json,pickle,tarfile,hashlib,concurrent.futures
import requests,numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/oakink-small'
REPO='JubSteven/POEM-v2'

def fetch(task):
    revision,shard,size,fraction=task
    start=int(size*fraction)//512*512
    stem=f'shard{shard:02d}-part{int(fraction*4)}';dest=OUT/stem
    if (dest/'sample.json').exists():return json.loads((dest/'sample.json').read_text())
    url=f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/Oakink_mv/Oakink_mv_test-{shard:06d}.tar'
    response=requests.get(url,headers={'Range':f'bytes={start}-{min(size-1,start+12*1024**2-1)}'},timeout=120)
    response.raise_for_status();assert response.status_code==206
    data=response.content;assert response.headers['Content-Range'].startswith(f'bytes {start}-')
    groups={};pos=0
    while pos+512<=len(data):
        try:info=tarfile.TarInfo.frombuf(data[pos:pos+512],'utf-8','strict')
        except (tarfile.HeaderError,UnicodeError,ValueError):pos+=512;continue
        end=pos+512+info.size
        if not info.isfile() or '.' not in info.name:pos+=512;continue
        if end>len(data):break
        key,field=info.name.split('.',1)
        groups.setdefault(key,{})[field]=data[pos+512:end]
        if all(k in groups[key] for k in ['label.pyd']+[f'image_{i}.png' for i in range(4)]):
            sample=groups[key];label=pickle.loads(sample['label.pyd'])
            assert len(label['verts_3d'])==4 and not label.get('request_flip',False)
            dest.mkdir(parents=True,exist_ok=True)
            for i in range(4):(dest/f'image_{i}.png').write_bytes(sample[f'image_{i}.png'])
            np.savez_compressed(dest/'geometry.npz',**{k:np.asarray(label[k]) for k in ['cam_extr','cam_intr','joints_2d','joints_3d','verts_3d','raw_size']})
            record=dict(stem=stem,shard=shard,fraction=fraction,range_start=start,key=key,url=url,revision=revision,
                image_paths=label['image_path'],cameras=label['cam_serial'],
                sha256={k:hashlib.sha256(v).hexdigest() for k,v in sample.items()})
            (dest/'sample.json').write_text(json.dumps(record,indent=2));print('SELECTED',stem,label['image_path'][0],flush=True)
            return record
        pos+=512+((info.size+511)//512)*512
    raise RuntimeError(f'No full sample in requested range: {stem}')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    revision='d6f16d9c28652e2916624256734a89159f5ccf39'
    tree=requests.get(f'https://huggingface.co/api/datasets/{REPO}/tree/{revision}/Oakink_mv?limit=1000',timeout=45);tree.raise_for_status()
    sizes={x['path']:x['size'] for x in tree.json()}
    tasks=[(revision,s,sizes[f'Oakink_mv/Oakink_mv_test-{s:06d}.tar'],f) for s in [0,9,18,27,36,45] for f in [0,.25,.5,.75]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(fetch,tasks))
    assert len({tuple(r['image_paths']) for r in rows})==24
    (OUT/'selection.json').write_text(json.dumps(dict(source=REPO,revision=revision,selection='First complete four-view sample at 0%, 25%, 50%, 75% byte offsets of test shards 0,9,18,27,36,45. Fixed before inference; convenience sample, not official benchmark.',samples=rows),indent=2))
    print('COMPLETE',len(rows),flush=True)

if __name__=='__main__':main()
