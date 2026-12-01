"""Training utilities for a fixed-subset memorization experiment."""
import html
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from .model import MammaHandsConfig, MammaHandsNet
from .transforms import normalized_to_pixels


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def state_hash(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        array=value.detach().cpu().contiguous()
        h.update(key.encode());h.update(str(array.dtype).encode());h.update(str(tuple(array.shape)).encode())
        h.update(array.numpy().tobytes())
    return h.hexdigest()


def restore_model(saved, checkpoint):
    if file_hash(checkpoint) != saved['encoder']['sha256']:
        raise ValueError('Pretrained encoder hash differs from the saved experiment')
    config=MammaHandsConfig(**saved['model_config'])
    if not config.freeze_encoder:
        raise ValueError('This overfit runner expects a frozen encoder')
    model=MammaHandsNet(config,vitpose_checkpoint=checkpoint,source_grid=tuple(saved['encoder'].get('source_grid',(16,12))))
    missing,unexpected=model.load_state_dict(saved['model'],strict=False)
    expected={k for k in model.state_dict() if k.startswith('backbone.')}
    if set(missing)!=expected or unexpected:
        raise ValueError(f'Incomplete decoder checkpoint: missing={missing}, unexpected={unexpected}')
    return model


def move_batch(batch, device):
    return {k: v.to(device) for k,v in batch.items() if k != 'index'}


@torch.no_grad()
def cache_encoder_features(model, dataset, device, batch_size):
    if not model.freeze_encoder:
        raise ValueError('Feature caching requires a frozen encoder and fixed input crops')
    model.backbone.eval()
    chunks=[]
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        chunks.append(model.backbone(batch['image'].to(device)).cpu())
    return torch.cat(chunks)


def predict(model, batch, features, indices, device):
    if features is None:
        return model(batch['image'])
    return model.decode_features(features[indices].to(device))


@torch.no_grad()
def evaluate(model, dataset, device, batch_size, features=None):
    model.eval()
    predictions={k:[] for k in ('coordinates','log_sigma','visibility_logits')}
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        out=predict(model,move_batch(batch,device),features,batch['index'],device)
        for key in predictions:
            predictions[key].append(out[key].float().cpu())
    predictions={k:torch.cat(v) for k,v in predictions.items()}
    if not all(torch.isfinite(v).all() for v in predictions.values()):
        raise FloatingPointError('Non-finite evaluation predictions')
    target=torch.stack([r['coordinates'] for r in dataset.records])
    visible=torch.stack([r['visibility'][:,0] for r in dataset.records]).bool()
    cv=torch.stack([r['coordinate_valid'] for r in dataset.records])
    vv=torch.stack([r['visibility_valid'] for r in dataset.records])
    error=(predictions['coordinates']-target).norm(dim=-1)*128
    def mean(mask):
        return error[mask].mean().item() if mask.any() else None
    pred_vis=predictions['visibility_logits'][...,0]>=0
    tp=int((pred_vis & visible & vv).sum());tn=int((~pred_vis & ~visible & vv).sum())
    fp=int((pred_vis & ~visible & vv).sum());fn=int((~pred_vis & visible & vv).sum())
    def ratio(a,b): return a/b if b else None
    tpr,tnr=ratio(tp,tp+fn),ratio(tn,tn+fp)
    metrics=dict(mean_error_px=mean(cv),visible_error_px=mean(cv & visible),
                 occluded_error_px=mean(cv & ~visible),
                 median_error_px=error[cv].median().item() if cv.any() else None,
                 pck_5px=ratio(int(((error<=5)&cv).sum()),int(cv.sum())),
                 visibility_accuracy=ratio(tp+tn,tp+tn+fp+fn),
                 visibility_balanced_accuracy=(tpr+tnr)/2 if tpr is not None and tnr is not None else None,
                 visibility_precision=ratio(tp,tp+fp),visibility_recall=tpr,
                 visible_fraction=ratio(int((visible&vv).sum()),int(vv.sum())),
                 coordinate_count=int(cv.sum()),visibility_count=int(vv.sum()),
                 tp=tp,tn=tn,fp=fp,fn=fn)
    logs=predictions['log_sigma'][...,0].clamp_min(float(np.log(1e-6)))
    sigma=logs.exp()*128
    nll=.5*(error/128).square()*(-2*logs).exp()+2*logs
    metrics.update(mean_sigma_px=sigma[cv].mean().item() if cv.any() else None,
                   coordinate_nll=nll[cv].mean().item() if cv.any() else None,
                   coverage_95pct=ratio(int(((error<=np.sqrt(5.991464547)*sigma)&cv).sum()),int(cv.sum())))
    return metrics,predictions


def export_predictions(output, dataset, predictions, step, metrics):
    """Save every prediction plus a deterministic, representative overlay gallery."""
    output=Path(output);gallery=output/'overlays';gallery.mkdir(parents=True,exist_ok=True)
    xy=normalized_to_pixels(predictions['coordinates']).numpy()
    prob=predictions['visibility_logits'].sigmoid().numpy()
    np.savez_compressed(output/'predictions.npz', coordinates=predictions['coordinates'].numpy(),
                        crop_xy=xy, log_sigma=predictions['log_sigma'].numpy(),visibility_probability=prob,
                        source_frame=np.array([r['source_frame'] for r in dataset.records]),
                        camera=np.array([r['camera'] for r in dataset.records]),
                        side=np.array([r['side'] for r in dataset.records]),
                        landmark_vertex_ids=np.array(dataset.vertex_ids))
    # Two source instants x all cameras x both hands for a full-size run.
    chosen_frames={dataset.source_frames[0],dataset.source_frames[len(dataset.source_frames)//2]}
    cards=[]
    for i,row in enumerate(dataset.records):
        if row['source_frame'] not in chosen_frames: continue
        im=Image.fromarray(row['rgb'].permute(1,2,0).numpy()).resize((512,512))
        draw=ImageDraw.Draw(im);gt=normalized_to_pixels(row['coordinates']).numpy()*2
        for j,(x,y) in enumerate(xy[i]*2):
            if not row['coordinate_valid'][j]: continue
            gx,gy=gt[j]
            if abs(float(x))<10000 and abs(float(y))<10000:
                draw.line((gx,gy,float(x),float(y)),fill='#abb4c5',width=1)
                color='#52ef9b' if prob[i,j,0]>=.5 else '#ff6380'
                draw.line((x-3,y,x+3,y),fill=color,width=2);draw.line((x,y-3,x,y+3),fill=color,width=2)
            gt_color='#52ef9b' if row['visibility'][j,0] else '#ff6380'
            draw.ellipse((gx-3,gy-3,gx+3,gy+3),outline=gt_color,width=1)
        name=f"{row['source_frame']:05d}_cam{row['camera']}_{row['side']}.jpg"
        im.save(gallery/name,quality=90)
        label=f"Source {row['source_frame']} · camera {row['camera']} · {row['side']}"
        cards.append(f'<figure><img src="overlays/{name}"><figcaption>{html.escape(label)}</figcaption></figure>')
    report=f'''<!doctype html><meta charset="utf-8"><title>MAMMA-Hands overfit</title>
<style>body{{background:#121922;color:#e1e7ef;font:15px system-ui;margin:24px}}main{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}figure{{margin:0}}img{{width:100%}}pre{{white-space:pre-wrap}}</style>
<h1>Training-subset predictions · step {step}</h1>
<p>Circles = GT; crosses = predictions; lines = position error. Green = visible; red = occluded.
Left crops are mirrored to the right-hand convention. These are training-set metrics, not validation results.</p>
<pre>{html.escape(json.dumps(metrics,indent=2))}</pre><main>{''.join(cards)}</main>'''
    (output/'overlays.html').write_text(report)
