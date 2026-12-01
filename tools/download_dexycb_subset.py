"""Stream official subject archives; retain only a small deterministic RGB/GT subset."""
from pathlib import Path
import requests,re,tarfile,json,hashlib,time
import yaml
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]/'outputs/dexycb-small'
SUBJECTS={'20200709-subject-01':'1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk','20200813-subject-02':'1Uo7MLqTbXEa-8s7YQZ3duugJ1nXFEo62'}
def stream(fid):
 s=requests.Session();r=s.get('https://drive.google.com/uc',params={'export':'download','id':fid},stream=True,timeout=60);r.raise_for_status()
 if 'text/html' in r.headers.get('Content-Type',''):
  params=dict(re.findall(r'name="([^"]+)" value="([^"]*)"',r.text));r.close()
  r=s.get('https://drive.usercontent.google.com/download',params=params,stream=True,timeout=120);r.raise_for_status()
 if 'text/html' in r.headers.get('Content-Type',''):raise RuntimeError('Archive unavailable')
 return r

def save(name,data):
 p=ROOT/name
 if not p.resolve().is_relative_to(ROOT.resolve()):raise ValueError(name)
 p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)

def subject(pair):
 subject,fid=pair;done=ROOT/(subject+'-download.json')
 if done.exists():return
 selected={};files={};start=time.monotonic()
 with stream(fid) as response:
  with tarfile.open(fileobj=response.raw,mode='r|gz') as archive:
   for member in archive:
    parts=Path(member.name).parts
    if len(parts)<2:continue
    seq='/'.join(parts[:2])
    if seq not in selected and len(selected)>=3:break
    if not member.isfile():continue
    if parts[-1]=='meta.yml':
     data=archive.extractfile(member).read();meta=yaml.safe_load(data)
     n=meta['num_frames'];frames=sorted(set(round((n-1)*f) for f in [.2,.4,.6,.8]))
     selected[seq]=dict(frames=frames,metadata=meta);save(member.name,data)
     print('SELECT',seq,frames,meta,flush=True)
    elif seq in selected and len(parts)==4:
     match=re.fullmatch(r'(color|labels)_(\d+)\.(jpg|npz)',parts[-1])
     if match and int(match[2]) in selected[seq]['frames']:
      data=archive.extractfile(member).read();save(member.name,data);files[member.name]=hashlib.sha256(data).hexdigest()
 for seq,entry in selected.items():
  for c in entry['metadata']['serials']:
   for f in entry['frames']:
    for prefix,ext in [('color','jpg'),('labels','npz')]:assert (ROOT/seq/c/f'{prefix}_{f:06d}.{ext}').exists(),(seq,c,f,prefix)
 done.write_text(json.dumps(dict(source='https://drive.google.com/file/d/'+fid,selection='First 3 sequences in official archive order, 20/40/60/80% of each sequence; chosen before predictions',sequences=selected,sha256=files,seconds=time.monotonic()-start),indent=2))
 print('DOWNLOAD COMPLETE',subject,len(files),flush=True)

if __name__=='__main__':
 ROOT.mkdir(parents=True,exist_ok=True)
 with stream('1UAwVKT4Rgb1fLcFoa1o71_-0NtSvvLAQ') as r:
  with tarfile.open(fileobj=r.raw,mode='r|gz') as t:
   for m in t:
    if m.isfile():save(m.name,t.extractfile(m).read())
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(subject,SUBJECTS.items()))
