"""Fetch the pinned ViTPose-B checkpoint used by the overfit experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import ssl
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'checkpoints/vitpose-b-multi-coco.pth')
    args=p.parse_args();spec=json.loads((ROOT/'configs/vitpose_b.json').read_text())
    if args.output.exists():
        if digest(args.output)!=spec['sha256']:raise ValueError('Existing checkpoint hash differs; choose another output path')
        print('Verified existing checkpoint:',args.output);return
    args.output.parent.mkdir(parents=True,exist_ok=True);temp=args.output.with_suffix('.part')
    with urlopen(spec['url'],context=ssl.create_default_context(),timeout=60) as response,temp.open('wb') as f:
        for chunk in iter(lambda:response.read(8*1024*1024),b''):f.write(chunk)
    if digest(temp)!=spec['sha256']:raise ValueError('Downloaded checkpoint hash does not match pinned file')
    temp.replace(args.output);print('Downloaded and verified:',args.output)


if __name__=='__main__':main()
