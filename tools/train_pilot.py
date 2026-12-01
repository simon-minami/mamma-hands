"""Frozen versus fully fine-tuned ViTPose pilot, with local curves and held-out metrics."""
import argparse,json,math,sys,time,io,os,shutil
from dataclasses import asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from datetime import timedelta
from torch.utils.data import DataLoader,RandomSampler,Subset
from mamma_hands import MammaHandsConfig,MammaHandsNet,MammaHandsLoss
from mamma_hands.dataset import PilotDataset
from mamma_hands.augmentation import augment_batch,PILOT_AUGMENTATION
from mamma_hands.overfit import file_hash
from mamma_hands.output_sync import BackgroundSync,copy_verified

def save_json(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)
def save_checkpoint(path,value):
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:torch.save(value,f);f.flush();os.fsync(f.fileno())
 tmp.replace(path)
def move(batch):return {k:v.cuda(non_blocking=True) for k,v in batch.items() if k!='index'}
def distributed_batch_loss(model,criterion,b,rank,world):
 # Keep the existing global sample order and augmentation RNG exactly. Only
 # model compute is partitioned; preprocessing is duplicated for this pilot.
 size=len(b['image']); chunks=torch.tensor_split(torch.arange(size,device=b['image'].device),world)
 ids=chunks[rank]
 if not len(ids):raise ValueError('Global batch must contain at least world_size samples')
 local={k:v[ids] for k,v in b.items()}
 pred,loss=losses(model,criterion,local)
 # DDP averages gradients. Weight local means by valid target counts, including
 # unequal final batches, so the result equals a single global masked mean.
 for name,mask in [('coordinate_nll','coordinate_valid'),('visibility_bce','visibility_valid')]:
  loss[name]=loss[name]*(world*local[mask].sum()/b[mask].sum().clamp_min(1))
 loss['loss']=criterion.coordinate_weight*loss['coordinate_nll']+criterion.visibility_weight*loss['visibility_bce']
 return pred,loss

def losses(model,criterion,b):
 with torch.autocast('cuda',dtype=torch.bfloat16):
  pred=model(b['image']);loss=criterion(pred,b['coordinates'],b['visibility'],coordinate_valid=b['coordinate_valid'],visibility_valid=b['visibility_valid'])
 return pred,loss

@torch.no_grad()
def evaluate(model,criterion,loader,dataset):
 model.eval();outputs=[];targets=[];visible=[];valid=[];logsigmas=[];logits=[];indices=[]
 for batch in loader:
  b=move(batch);pred,_=losses(model,criterion,b)
  outputs.append(pred['coordinates'].float().cpu());logsigmas.append(pred['log_sigma'].float().cpu()[...,0]);logits.append(pred['visibility_logits'].float().cpu()[...,0]);targets.append(batch['coordinates']);visible.append(batch['visibility'][...,0].bool());valid.append(batch['coordinate_valid']);indices.extend(batch['index'].tolist())
 xy=torch.cat(outputs);target=torch.cat(targets);vis=torch.cat(visible);mask=torch.cat(valid);logs=torch.cat(logsigmas).clamp_min(math.log(1e-6));lg=torch.cat(logits);error=(xy-target).norm(dim=-1)*128;nll,residual=criterion.coordinate_terms(xy,target,logs);bce=torch.nn.functional.binary_cross_entropy_with_logits(lg,vis.float(),reduction='none');pv=lg>=0
 assert all(torch.isfinite(x).all() for x in [xy,logs,lg,nll,bce])
 objects=np.array([dataset.records[i]['object'] for i in indices]);groups={'all':np.ones(len(indices),bool),'seen_objects':objects!='mixer','unseen_mixer':objects=='mixer',**{str(o):objects==o for o in sorted(set(objects))}};metrics={}
 for name,select in groups.items():
  m=mask&torch.from_numpy(select)[:,None]
  if not m.any():continue
  tp=int((pv&vis&m).sum());tn=int((~pv&~vis&m).sum());fp=int((pv&~vis&m).sum());fn=int((~pv&vis&m).sum())
  metrics[name]=dict(crops=int(select.sum()),landmarks=int(m.sum()),mean_error_px=float(error[m].mean()),visible_error_px=float(error[m&vis].mean()) if (m&vis).any() else None,occluded_error_px=float(error[m&~vis].mean()) if (m&~vis).any() else None,pck_5px=float((error[m]<=5).float().mean()),coordinate_nll=float(nll[m].mean()),visibility_bce=float(bce[m].mean()),loss=float((criterion.coordinate_weight*nll[m]+criterion.visibility_weight*bce[m]).mean()),weighted_coordinate_loss=float(criterion.coordinate_weight*nll[m].mean()),weighted_visibility_loss=float(criterion.visibility_weight*bce[m].mean()),residual_capped_fraction=float((residual[m]>criterion.residual_cap).float().mean()) if criterion.residual_cap is not None else 0.,mean_sigma_px=float(logs[m].exp().mean()*128),visibility_accuracy=(tp+tn)/(tp+tn+fp+fn),visibility_balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)) if tp+fn and tn+fp else None,tp=tp,tn=tn,fp=fp,fn=fn)
 return metrics,dict(xy=xy.numpy()*128+128,visible=pv.numpy(),indices=indices)

def gallery(path,dataset,pred):
 from PIL import Image,ImageDraw
 selected=[]
 for obj in sorted({r['object'] for r in dataset.records}):
  ids=[i for i,r in enumerate(dataset.records) if r['object']==obj];selected.extend([ids[len(ids)//3],ids[2*len(ids)//3]])
 im=Image.new('RGB',(4*256,math.ceil(len(selected)/4)*282),'#101820');draw=ImageDraw.Draw(im)
 for k,i in enumerate(selected):
  r=dataset.records[i];rgb=Image.open(io.BytesIO(dataset.encoded[i]) if dataset.encoded is not None else dataset.manifest_path.parent/r['image']).convert('RGB');gt=dataset.xy[i].copy()
  if r['side']=='left':rgb=rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT);gt[:,0]=255-gt[:,0]
  d=ImageDraw.Draw(rgb)
  for j,(x,y) in enumerate(pred['xy'][i]):
   gx,gy=gt[j];d.ellipse((gx-2,gy-2,gx+2,gy+2),outline='#00ff88' if dataset.visibility[i,j] else '#ff4655');color='#00ff88' if pred['visible'][i,j] else '#ff4655'
   if abs(x)<10000 and abs(y)<10000:d.line((float(x)-3,float(y),float(x)+3,float(y)),fill=color);d.line((float(x),float(y)-3,float(x),float(y)+3),fill=color)
  x=(k%4)*256;y=(k//4)*282;im.paste(rgb,(x,y));draw.text((x+3,y+257),f"{r['object']} f{r['source_frame']} c{r['camera']} {r['side']}",fill='white')
 im.save(path,quality=92)

def curves(path,history):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(1,3,figsize=(13,3.7));epochs=[r['epoch'] for r in history]
 for j,key in enumerate(['coordinate_nll','visibility_bce']):
  ax[j].plot(epochs,[r['train'][key] for r in history],label='train');ax[j].plot(epochs,[r['validation']['all'][key] for r in history],label='s05 validation');ax[j].plot(epochs,[r.get('train_evaluation',{}).get('all',r['train'])[key] for r in history],label='fixed train subset (eval)');ax[j].set_title(key);ax[j].legend()
 for group in ['seen_objects','unseen_mixer']:ax[2].plot(epochs,[r['validation'][group]['mean_error_px'] for r in history],label=group)
 if all('train_evaluation' in r for r in history):ax[2].plot(epochs,[r['train_evaluation']['all']['mean_error_px'] for r in history],label='fixed train subset')
 ax[2].set_title('2D error (crop pixels)');ax[2].legend()
 for a in ax:a.set_xlabel('Epoch');a.grid(alpha=.2)
 fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--unfreeze',action='store_true');p.add_argument('--epochs',type=int,default=30);p.add_argument('--stop-after-epochs',type=int,help='Checkpoint for convergence review at this epoch, preserving the full LR schedule for resume');p.add_argument('--hours',type=float,default=23);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--workers',type=int,default=4);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--encoder-lr',type=float,default=1e-5);p.add_argument('--weight-decay',type=float,default=1e-4);p.add_argument('--coordinate-weight',type=float,default=100.);p.add_argument('--visibility-weight',type=float,default=1.);p.add_argument('--residual-cap',type=float,default=25.);p.add_argument('--warmup-steps',type=int,default=500);p.add_argument('--grad-clip',type=float,default=1.);p.add_argument('--seed',type=int,default=0);p.add_argument('--augmentation',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--resume',action='store_true');p.add_argument('--local-output',type=Path,help='Write all outputs to this fast local directory; sync to --output in a separate process');p.add_argument('--resume-lr-scale',type=float,help='Explicit multiplier on the original cosine LR schedule when resuming; optimizer moments are preserved');a=p.parse_args()
 if a.resume_lr_scale is not None and (not a.resume or not 0<a.resume_lr_scale<=1):p.error('--resume-lr-scale requires --resume and a value in (0, 1]')
 world=int(os.environ.get('WORLD_SIZE',1));rank=int(os.environ.get('RANK',0));local_rank=int(os.environ.get('LOCAL_RANK',0))
 if world>1:
  torch.cuda.set_device(local_rank);dist.init_process_group('nccl',timeout=timedelta(minutes=60))
 def sync_stop(value):
  if world==1:return value
  t=torch.tensor(int(value),device='cuda');dist.broadcast(t,src=0);return bool(t.item())
 torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16-capable GPU required')
 validation=json.loads((a.dataset/'validation_report.json').read_text());assert validation['status']=='passed','Validate rebuilt dataset before training'
 out=a.local_output or a.output
 publisher=None
 if rank==0:
  if a.local_output:
   out.mkdir(parents=True,exist_ok=True)
   if str(out.resolve()).startswith('/mnt/nas/'):raise ValueError('--local-output must be on fast local storage')
   if out.resolve()==a.output.resolve():raise ValueError('Local and NAS output must differ')
   if shutil.disk_usage(out).free<8*1024**3:raise RuntimeError('Need at least 8 GiB free for bounded local checkpoint staging')
   if a.resume and not (out/'last.pt').exists():
    for name in ['last.pt','best.pt','history.json','metrics.jsonl','initial_validation.json']:
     if (a.output/name).exists():copy_verified(a.output/name,out/name)
  if out.exists() and any(out.iterdir()) and not a.resume:raise ValueError('Output exists: use --resume or a new output')
  out.mkdir(parents=True,exist_ok=True)
  # Remove a previous completed-run status before publishing resumed checkpoints.
  if a.resume:(out/'status.json').unlink(missing_ok=True)
  publisher=BackgroundSync(out,a.output) if a.local_output else None
 if world>1:dist.barrier(device_ids=[local_rank])
 train=PilotDataset(a.dataset/'train_manifest.json',cache_images=True);valid=PilotDataset(a.dataset/'validation_manifest.json',cache_images=True)
 sample_rng=torch.Generator().manual_seed(a.seed)
 train_loader=DataLoader(train,batch_size=a.batch_size,sampler=RandomSampler(train,generator=sample_rng),num_workers=a.workers,pin_memory=True,persistent_workers=a.workers>0);val_loader=DataLoader(valid,batch_size=a.batch_size,num_workers=a.workers,pin_memory=True,persistent_workers=a.workers>0)
 probe_groups={}
 for i,r in enumerate(train.records):probe_groups.setdefault((r['sequence'].split('/')[0],r['object']),[]).append(i)
 probe_indices=[ids[j] for ids in probe_groups.values() for j in np.linspace(0,len(ids)-1,min(64,len(ids))).round().astype(int)]
 probe_loader=DataLoader(Subset(train,probe_indices),batch_size=a.batch_size,num_workers=a.workers,pin_memory=True,persistent_workers=a.workers>0)
 checkpoint=Path(__import__('os').environ.get('VITPOSE_CHECKPOINT', '/home/clay4d/models/vitpose/vitpose-b-multi-coco.pth'));model=MammaHandsNet(MammaHandsConfig(freeze_encoder=not a.unfreeze),vitpose_checkpoint=checkpoint).cuda();criterion=MammaHandsLoss(a.coordinate_weight,a.visibility_weight,a.residual_cap);groups=[dict(params=model.decoder.parameters(),lr=a.lr,initial_lr=a.lr)]
 if a.unfreeze:groups.append(dict(params=model.backbone.parameters(),lr=a.encoder_lr,initial_lr=a.encoder_lr))
 lr_scale=1.
 opt=torch.optim.AdamW(groups,weight_decay=a.weight_decay);step=0;start_epoch=0;best=math.inf;history=[];prior_seconds=0
 metadata=dict(distributed=dict(world_size=world,global_batch_size=a.batch_size,preprocessing='global batch replicated, model inputs partitioned; no duplicated training observations'),arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},model_config=asdict(model.config),encoder_sha256=file_hash(checkpoint),train_fingerprint=train.fingerprint,validation_fingerprint=valid.fingerprint,loss=dict(coordinate_weight=a.coordinate_weight,visibility_weight=a.visibility_weight,residual_cap=a.residual_cap,cap_scope='uncertainty-normalized squared error only'),amp='bf16',augmentation=PILOT_AUGMENTATION if a.augmentation else 'none',feature_cache=False,gpu=torch.cuda.get_device_name(),checkpoint_selection='lowest s05 seen-object mean 2D error; mixer reported separately',validation_report=validation)
 if a.resume:
  saved=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
  for k in ['train_fingerprint','validation_fingerprint','encoder_sha256','model_config']:assert metadata[k]==saved['metadata'][k],k
  for k in ['epochs','batch_size','lr','encoder_lr','weight_decay','seed','coordinate_weight','visibility_weight','residual_cap','warmup_steps','grad_clip','augmentation']:assert metadata['arguments'][k]==saved['metadata']['arguments'][k],k
  model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);step=saved['step'];start_epoch=saved['epoch'];history=saved['history'];best=saved['best'];prior_seconds=saved['elapsed_seconds'];torch.set_rng_state(saved['rng']);torch.cuda.set_rng_state(saved['cuda_rng']);sample_rng.set_state(saved['sample_rng'])
  if len(saved.get('rank_rng',[]))==world:
   torch.set_rng_state(saved['rank_rng'][rank]['cpu']);torch.cuda.set_rng_state(saved['rank_rng'][rank]['cuda'])
  elif rank:torch.cuda.manual_seed(a.seed+rank+step)
  lr_scale=a.resume_lr_scale if a.resume_lr_scale is not None else saved['metadata'].get('lr_schedule_scale',1.)
  del saved
 metadata['lr_schedule_scale']=lr_scale
 training_model=DistributedDataParallel(model,device_ids=[local_rank],broadcast_buffers=False) if world>1 else model
 if rank==0:
  save_json(out/'run.json',metadata)
  save_json(out/'status.json',dict(status='training',resumed_from_epoch=start_epoch,stop_after_epochs=a.stop_after_epochs,world_size=world,global_batch_size=a.batch_size))
 started=time.monotonic();total_steps=a.epochs*len(train_loader);warmup=a.warmup_steps
 print(json.dumps(dict(train=len(train),validation=len(valid),epochs=a.epochs,mode='unfrozen' if a.unfreeze else 'frozen',batch_size=a.batch_size)),flush=True)
 if not a.resume and rank==0:
  initial,_=evaluate(model,criterion,val_loader,valid);save_json(out/'initial_validation.json',initial)
 if world>1:dist.barrier(device_ids=[local_rank])
 for epoch in range(start_epoch,min(a.epochs,a.stop_after_epochs or a.epochs)):
  if sync_stop(prior_seconds+time.monotonic()-started>=a.hours*3600):break
  model.train();sums=dict(loss=0.,coordinate_nll=0.,visibility_bce=0.);count=0;clipped_steps=0;norm_sum=0.;epoch_steps=0;t0=time.monotonic()
  for batch in train_loader:
   step+=1;progress=max(0,(step-warmup)/max(1,total_steps-warmup));factor=.1+.9*step/max(1,warmup) if step<=warmup else .1+.9*.5*(1+math.cos(math.pi*progress))
   for g in opt.param_groups:g['lr']=g['initial_lr']*factor*lr_scale
   b=move(batch)
   if a.augmentation:b=augment_batch(b,a.seed+step*1000003)
   opt.zero_grad(set_to_none=True);_,loss=distributed_batch_loss(training_model,criterion,b,rank,world) if world>1 else losses(model,criterion,b)
   if not torch.isfinite(loss['loss']):raise FloatingPointError(f'Nonfinite loss at step {step}')
   loss['loss'].backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),a.grad_clip,error_if_nonfinite=True);clipped_steps+=int(norm>a.grad_clip);norm_sum+=float(norm);epoch_steps+=1;opt.step();n=len(batch['index']);count+=n
   reported=torch.stack([loss[k].detach() for k in sums])
   if world>1:dist.all_reduce(reported);reported/=world
   for k,v in zip(sums,reported):sums[k]+=float(v)*n
   if rank==0 and step%100==0:print(json.dumps(dict(epoch=epoch+1,step=step,loss=float(loss['loss'].detach()),lr=opt.param_groups[0]['lr'],grad_norm=float(norm))),flush=True)
  assert any(p.grad is not None for p in model.backbone.parameters())==a.unfreeze
  rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state());rank_rng=[None]*world
  if world>1:dist.all_gather_object(rank_rng,rng)
  else:rank_rng=[rng]
  stop=False
  if rank==0:
   train_metrics={k:v/count for k,v in sums.items()};train_metrics.update(gradient_clipped_fraction=clipped_steps/epoch_steps,mean_gradient_norm_before_clip=norm_sum/epoch_steps,weighted_coordinate_loss=a.coordinate_weight*sums['coordinate_nll']/count,weighted_visibility_loss=a.visibility_weight*sums['visibility_bce']/count);train_seconds=time.monotonic()-t0;eval_started=time.monotonic();probe_metrics,_=evaluate(model,criterion,probe_loader,train);metrics,pred=evaluate(model,criterion,val_loader,valid);evaluation_seconds=time.monotonic()-eval_started;elapsed=prior_seconds+time.monotonic()-started
   output_started=time.monotonic()
   record=dict(evaluation_seconds=evaluation_seconds,epoch=epoch+1,step=step,elapsed_seconds=elapsed,train_seconds=train_seconds,train_crops_per_second=count/train_seconds,train=train_metrics,train_evaluation=probe_metrics,validation=metrics);history.append(record);save_json(out/'history.json',history);save_json(out/'latest_metrics.json',record)
   with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
   improved=metrics['seen_objects']['mean_error_px']<best
   if improved:best=metrics['seen_objects']['mean_error_px']
   rank_rng[0]=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
   state=dict(metadata=metadata,model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),step=step,epoch=epoch+1,best=best,history=history,elapsed_seconds=elapsed,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),sample_rng=sample_rng.get_state(),rank_rng=rank_rng)
   save_checkpoint(out/'last.pt',state)
   if improved:save_checkpoint(out/'best.pt',{k:v for k,v in state.items() if k not in ['optimizer','rng','cuda_rng','history']})
   curves(out/'curves.png',history);gallery(out/'validation_predictions.jpg',valid,pred)
   if publisher:publisher.enqueue(epoch+1)
   print('OUTPUT',json.dumps(dict(epoch=epoch+1,seconds=time.monotonic()-output_started,path=str(out),nas_sync='background' if publisher else 'synchronous')),flush=True)
   print('EPOCH',json.dumps(record),flush=True)
   # Leave room for a complete next epoch, its evaluation and checkpoint write.
   projected=time.monotonic()-t0
   stop=prior_seconds+time.monotonic()-started+projected>a.hours*3600
  if sync_stop(stop):break
 if rank==0:
  save_json(out/'status.json',dict(status='awaiting_convergence_review' if a.stop_after_epochs and len(history)<a.epochs and len(history)>=a.stop_after_epochs else 'finished',epochs_completed=len(history),epochs_requested=a.epochs,elapsed_seconds=prior_seconds+time.monotonic()-started,best_seen_object_error_px=best))
  if publisher:
   generation=publisher.enqueue(len(history),final=True)
   print('TRAINING STOPPED; background NAS sync continues',json.dumps(dict(local_output=str(out),remote_output=str(a.output),generation=generation,worker_pid=publisher.process.pid)),flush=True)
 if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
