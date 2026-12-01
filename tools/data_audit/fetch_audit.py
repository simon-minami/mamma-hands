"""Fetch sparse full-source ARCTIC audit previews via authenticated ZIP ranges.
Never marks a frame or interval clean. Retains exact source frame identities.
"""
import os,json,io,struct,zipfile,zlib,binascii,time,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('AUDIT_ROOT','/dev/shm/mamma-pilot-audit'));OUT.mkdir(parents=True,exist_ok=True)
DATA=Path(__import__('os').environ.get('ARCTIC_DATA_ROOT', '/mnt/nas/clay4d/arctic/arctic_data/data'))
auth={'username':os.environ.get('ARCTIC_USERNAME'),'password':os.environ.get('ARCTIC_PASSWORD')}
BASE='https://download.is.tue.mpg.de/download.php?domain=arctic&resume=1&sfile=arctic_release/c7216c3b205186106a1f8326ed7b948f838e4907e69b21c8b3c87bb69d87206e/v1_0/data/images_zips/'
local=threading.local()
def get(url,range_):
 if not all(auth.values()):raise RuntimeError('Set ARCTIC_USERNAME and ARCTIC_PASSWORD for downloads')
 if not hasattr(local,'session'):local.session=requests.Session()
 for attempt in range(4):
  try:
   r=local.session.post(url,data=auth,headers={'Range':'bytes='+range_},timeout=(15,60));r.raise_for_status()
   if r.status_code!=206:raise RuntimeError('Server did not honor byte range')
   return r
  except Exception:
   if attempt==3:raise
   time.sleep(1+attempt)
def directory(seq):
 path=OUT/seq/'directory.json';path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():return json.loads(path.read_text())
 url=BASE+seq+'.zip';r=get(url,'-65536');tail=r.content;i=tail.rfind(b'PK\x05\x06')
 if i<0:raise ValueError('ZIP EOCD missing')
 fields=struct.unpack_from('<4s4H2LH',tail,i);size,offset=fields[5:7]
 if offset==0xffffffff or size==0xffffffff:raise ValueError('ZIP64 needs explicit handling')
 cd=get(url,f'{offset}-{offset+size-1}').content
 # Rebase the directory offset in EOCD so ZipFile parses an in-memory directory.
 end=bytearray(tail[i:i+22+fields[7]]);struct.pack_into('<L',end,16,0)
 z=zipfile.ZipFile(io.BytesIO(cd+end));items={}
 for x in z.infolist():
  if x.filename.endswith('.jpg'):items[x.filename]={'offset':x.header_offset,'size':x.compress_size,'method':x.compress_type,'crc':x.CRC}
 path.write_text(json.dumps(items));return items
def fetch_raw(seq,cam,frame,items):
 suffix=f'/{cam}/{frame:05d}.jpg';matches=[k for k in items if ('/'+k).endswith(suffix)]
 if len(matches)!=1:raise ValueError(f'{seq} {suffix}: {len(matches)} matches')
 x=items[matches[0]];b=get(BASE+seq+'.zip',f"{x['offset']}-{x['offset']+x['size']+1023}").content
 if b[:4]!=b'PK\x03\x04':raise ValueError('Bad local header')
 nl,el=struct.unpack_from('<HH',b,26);payload=b[30+nl+el:30+nl+el+x['size']]
 raw=zlib.decompress(payload,-15) if x['method']==8 else payload
 if binascii.crc32(raw)&0xffffffff!=x['crc']:raise ValueError('CRC mismatch')
 return raw
def fetch_image(seq,cam,frame,items):
 p=OUT/seq/f'{frame:05d}_{cam}.jpg'
 if p.exists():return
 raw=fetch_raw(seq,cam,frame,items)
 im=Image.open(io.BytesIO(raw)).convert('RGB');im.thumbnail((1000,1000));im.save(p,quality=90)
def main():
 cfg=json.loads((ROOT/'configs/pilot_data_proposal.json').read_text());meta=json.loads((DATA/'meta/misc.json').read_text());records=[]
 for subject,names in cfg['sequences'].items():
  for name in names:
   seq=subject+'/'+name;raw=np.load(DATA/f'raw_seqs/{seq}.mano.npy',allow_pickle=True).item();n=len(raw['right']['rot']);offset=int(meta[subject]['ioi_offset'])
   frames=np.linspace(max(0,10-offset),n-1,16).round().astype(int)+offset
   records.append(dict(sequence=seq,split='validation' if subject=='s05' else 'train',gt_count=n,offset=offset,source_frames=frames.tolist(),status='unreviewed',approved_ranges=[]))
 (OUT/'inventory.json').write_text(json.dumps(records,indent=2))
 for rec in records:
  seq=rec['sequence']
  try:
   items=directory(seq)
   with ThreadPoolExecutor(max_workers=4) as pool:
    jobs=[pool.submit(fetch_image,seq,c,f,items) for f in rec['source_frames'] for c in [1,7]]
    for job in as_completed(jobs):job.result()
   # Camera 7 timeline, portrait previews show interaction and support surfaces.
   sheet=Image.new('RGB',(1600,1600),'#202020');draw=ImageDraw.Draw(sheet)
   for i,f in enumerate(rec['source_frames']):
    im=Image.open(OUT/seq/f'{f:05d}_7.jpg');im.thumbnail((400,375));x=i%4*400;y=i//4*400;sheet.paste(im,(x,y+25));draw.text((x+4,y+5),f'{seq} source {f}',fill='white')
   sheet.save(OUT/seq/'timeline.jpg',quality=90)
   print(seq,'timeline ready',flush=True)
  except Exception as e:print(seq,'ERROR',type(e).__name__,str(e),flush=True)
if __name__=='__main__':main()
