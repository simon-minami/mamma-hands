"""Resumable full ARCTIC sequence ZIP downloads; credentials remain environment-only."""
import subprocess,sys
import argparse,json,os,re,time,zipfile,threading,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests
from fetch_audit import BASE
P=argparse.ArgumentParser();P.add_argument('--workers',type=int,default=2);P.add_argument('--scratch-dir',type=Path)
P.add_argument('--inventory',type=Path,default=Path('/mnt/nas/clay4d/arctic/experiments/mamma-hands-pilot-audit/inventory.json'))
P.add_argument('--status-name',default='pilot-download-status');P.add_argument('--reserve-gib',type=float,default=200)
P.add_argument('--scratch-reserve-gib',type=float,default=.5)
P.add_argument('--local-status',type=Path);P.add_argument('--verified-archive-hook',type=Path);P.add_argument('--source-audit',type=Path)
args=P.parse_args()
DEST=Path(__import__('os').environ.get('ARCTIC_IMAGE_ARCHIVES', '/mnt/nas/clay4d/arctic/downloads/images'));STATUS=DEST/args.status_name
if not args.local_status:STATUS.mkdir(exist_ok=True)
ROWS=json.load(open(args.inventory));SOURCE_AUDIT={r['sequence']:r for r in json.load(open(args.source_audit))['sequences']} if args.source_audit else {};AUTH={'username':os.environ['ARCTIC_USERNAME'],'password':os.environ['ARCTIC_PASSWORD']}
ROOTS=[Path('/mnt/nas/clay4d/arctic/arctic_data/data/images'),Path('/mnt/nas/sminami/arctic/arctic_data/data/images')]
lock=threading.Lock()
LOCAL_STATUS=args.local_status or ((args.scratch_dir/'status') if args.scratch_dir else STATUS)
LOCAL_STATUS.mkdir(parents=True,exist_ok=True)
def report(seq,**state):
 state.update(sequence=seq,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
 roots=[LOCAL_STATUS]
 if LOCAL_STATUS!=STATUS and state.get('status') in ['complete','failed']:roots.append(STATUS)
 for root in roots:
  p=root/(seq.replace('/','-')+'.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)
def complete_images(row):
 seq=row['sequence'];first=max(1,int(row['offset']));last=int(row['gt_count'])-1+int(row['offset']);needed={f'{f:05d}.jpg' for f in range(first,last+1)}
 for root in ROOTS:
  if not(root/seq).is_dir():continue
  if all(needed.issubset({p.name for p in (root/seq/str(c)).glob('*.jpg')}) for c in range(1,9)):return str(root/seq)
 return None
def publish(part,dest):
 if args.verified_archive_hook:
  seq=str(dest.relative_to(DEST)).removesuffix('.zip')
  print('PREPARING FROM VERIFIED ARCHIVE',seq,flush=True)
  result=subprocess.run([sys.executable,str(args.verified_archive_hook),seq,str(part)])
  if result.returncode:print('REVIEW HOOK DEFERRED',seq,result.returncode,flush=True)
 dest.parent.mkdir(parents=True,exist_ok=True)
 while shutil.disk_usage(DEST).free < args.reserve_gib*1024**3 + part.stat().st_size:
  print('WAITING FOR NAS RESERVE',dest.stem,flush=True);time.sleep(30)
 if not args.scratch_dir:part.replace(dest);return
 print('PUBLISHING',dest.stem,flush=True)
 temp=dest.with_suffix('.zip.uploading');shutil.copyfile(part,temp)
 assert temp.stat().st_size==part.stat().st_size and zipfile.is_zipfile(temp)
 temp.replace(dest);part.unlink()
 durable_partial=dest.with_suffix('.zip.part')
 if durable_partial.exists():durable_partial.unlink()

def download(row):
 seq=row['sequence'];dest=DEST/(seq+'.zip');part=dest.with_suffix('.zip.part');known=SOURCE_AUDIT.get(seq);receipt=LOCAL_STATUS/(seq.replace('/','-')+'.json')
 if known and receipt.exists():
  state=json.loads(receipt.read_text())
  if state['status'] in ('complete','available_zip','available_extracted_exo'):print('REUSE PUBLISHED RECEIPT',seq,flush=True);return
 if known and known['status'] in ('available_zip','available_extracted_exo'):print('REUSE AUDITED SOURCE',seq,flush=True);return
 if not known:dest.parent.mkdir(exist_ok=True)
 if not known and dest.exists() and zipfile.is_zipfile(dest):
  report(seq,status='available_zip',path=str(dest),bytes=dest.stat().st_size);print('AVAILABLE ZIP',seq,flush=True);return
 images=None if known else complete_images(row)
 if images:
  report(seq,status='available_extracted_exo',path=images);print('AVAILABLE IMAGES',seq,flush=True);return
 if args.scratch_dir:
  durable=part;part=args.scratch_dir/(seq+'.zip.part');part.parent.mkdir(parents=True,exist_ok=True)
  if not known and durable.exists() and (not part.exists() or part.stat().st_size<durable.stat().st_size):shutil.copyfile(durable,part)
 if part.exists() and zipfile.is_zipfile(part):
  with zipfile.ZipFile(part) as z:bad=z.testzip()
  if bad is None:
   publish(part,dest);report(seq,status='complete',path=str(dest),bytes=dest.stat().st_size,validation='Resumed completed archive; all entry CRCs verified');return
  part.rename(part.with_suffix('.corrupt-'+str(int(time.time()))))
 session=requests.Session();total=None;failures=0;started=time.monotonic();last_save=0;last_log=0;last_space_check=0
 while not known and shutil.disk_usage(DEST).free < args.reserve_gib*1024**3:
  print('WAITING FOR NAS RESERVE',seq,flush=True);time.sleep(30)
 while failures<12:
  # Do not probe NAS between HTTP ranges: metadata stalls can halt all workers.
  offset=part.stat().st_size if part.exists() else 0
  try:
   end=offset+256*1024**2-1
   with session.post(BASE+seq+'.zip',data=AUTH,headers={'Range':f'bytes={offset}-{end}'},stream=True,timeout=(20,90)) as response:
    response.raise_for_status();match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
    if response.status_code!=206 or not match or int(match[1])!=offset:raise RuntimeError('Server did not honor resumable byte range')
    total=int(match[3]);position=offset;
    if args.scratch_dir and shutil.disk_usage(args.scratch_dir).free<total-offset+args.scratch_reserve_gib*1024**3:raise RuntimeError('Insufficient scratch space; will retry without deleting other data')
    report(seq,status='downloading',path=str(part),bytes=position,total_bytes=total)
    with part.open('ab') as f:
     for chunk in response.iter_content(1024*1024):
      if not chunk:continue
      now=time.monotonic()
      if now-last_space_check>10:
       if args.scratch_dir and shutil.disk_usage(args.scratch_dir).free < args.scratch_reserve_gib*1024**3:
        raise RuntimeError('Scratch reserve reached; stopping this attempt without deleting data')
       last_space_check=now
      f.write(chunk);position+=len(chunk)
      if now-last_save>10:
       f.flush();report(seq,status='downloading',path=str(part),bytes=position,total_bytes=total);last_save=now
      if position-last_log>=256*1024*1024:
       print('PROGRESS',seq,round(position/1e9,2),'/',round(total/1e9,2),'GB',flush=True);last_log=position
   if part.stat().st_size!=int(match[2])+1:raise RuntimeError('Incomplete byte-range response; will resume')
   if part.stat().st_size<total:continue
   if part.stat().st_size!=total:raise RuntimeError('Unexpected archive size')
   report(seq,status='verifying_crc',path=str(part),bytes=total,total_bytes=total)
   with zipfile.ZipFile(part) as z:
    bad=z.testzip()
    if bad:raise RuntimeError('ZIP CRC failure: '+bad)
   publish(part,dest);report(seq,status='complete',path=str(dest),bytes=total,total_bytes=total,validation='ZIP central directory and all entry CRCs',elapsed_seconds=round(time.monotonic()-started));print('COMPLETE',seq,round(total/1e9,2),'GB',flush=True);return
  except Exception as e:
   failures+=1;report(seq,status='retrying',path=str(part),bytes=part.stat().st_size if part.exists() else 0,total_bytes=total,attempt=failures,error=type(e).__name__+': '+str(e));print('RETRY',seq,failures,type(e).__name__,flush=True);time.sleep(min(60,5*failures))
 report(seq,status='failed',path=str(part),bytes=part.stat().st_size if part.exists() else 0,total_bytes=total);raise RuntimeError('Download retry limit: '+seq)
(LOCAL_STATUS/'manifest.json').write_text(json.dumps({'sequences':[r['sequence'] for r in ROWS],'workers':args.workers,'destination':str(DEST),'skip_policy':'Reuse existing valid ZIPs or complete extracted exocentric images; no re-download of those sequences.'},indent=2))
with ThreadPoolExecutor(max_workers=args.workers) as pool:
 futures=[pool.submit(download,row) for row in ROWS]
 for future in as_completed(futures):
  try:future.result()
  except Exception as e:print('FAILED',str(e),flush=True)
print('DOWNLOAD QUEUE FINISHED',flush=True)
