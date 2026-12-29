"""Prepare an immutable, offline WildReceipt experiment. Never write feedback or training labels."""
import csv
import io
import json
import random
import re
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from common import (ROOT, ORIGIN, BASE, SEED, RESERVE, CONFIG, read, sha, digest, picture,
                    pixel, require, store, save)

COLD = "d08fe69214d6a359c121c54d366954022f9343d58f28b71f00b54a2acdd28358"
ARCHIVE = "f47646e16033d95c85a0b3a180a39d90cc354a729e51a280211b2fe7cae532bd"
LEGACY_BANK = "507af3625e5690f782a0482036cd0f6e747d63424f345fda5edd7c5fd2aa674d"
PREV = ORIGIN / "new_feedback" / "storage"
PUBLIC = ROOT / "三轮数据"
PLAN = ROOT / "configs" / "rounds.json"
BASE_SEED = 20261229
N, K, BACKUP = 30, 15, 3
# Source rows, screened on the receipt before drawing any groups or running the model.
QUALITY_EXCLUSIONS = {
    354:"另有舍入后实付行",422:"另有舍入后实付行",1205:"另有舍入后实付行",
    132:"另有舍入后实付行",1180:"另有舍入后实付行",614:"公开框在小计行",
    992:"缺少明确实付行",106:"与 579 疑似同笔交易的另一张照片",99:"票面倒置，参考框不符",
    1054:"抵扣后的应付金额有歧义",973:"含贷记与抵扣，实付定义有歧义",
}


def classify(it):
    fields=it["annotations"]
    totals=[a for a in fields if a["label"]==23]
    names=[a for a in fields if a["label"]==24 and 'total' in a['text'].lower()
           and 'sub' not in a['text'].lower()]
    if len(totals)!=1 or len(names)!=1 or any(a["label"] in (21,22) for a in fields):
        return
    t=totals[0]
    if not re.fullmatch(r"[0-9]{1,6}\.[0-9]{2}",t["text"]) or float(t["text"])<=0:
        return
    def bbox(a):
        x,y=a["box"][::2],a["box"][1::2]
        return list(map(round,(min(x),min(y),max(x),max(y))))
    x,y,r,b=bbox(t)
    l,u,a,d=bbox(names[0])
    if (r-x<27 or b-y<13 or x<a-4 or abs(y+b-u-d)>1.4*max(b-y,d-u) or
        (r-x)/(b-y)<1.05 or (r-x)/(b-y)>7.5):
        return
    return dict(box=[x,y,r,b],amount=t["text"])


def fingerprint(im):
    gray=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2GRAY)
    small=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA)
    block=cv2.dct(small.astype(np.float32))[:8,:8].flatten()[1:]
    return int(''.join('1' if b else '0' for b in block>np.median(block)),2)


def select_source():
    rawfile=PREV/"source/wildreceipt.tar"
    require(sha(rawfile)==ARCHIVE and sha(SEED/"manifest.json")==COLD and
            sha(PREV/"reserve/manifest.json")==LEGACY_BANK,"初始清单或来源有变动")
    prev=read(PREV/"reserve/manifest.json")+read(BASE/"fixtures/manifest.json")
    blocked=read(SEED/"blocked.json")
    for a in prev:
        blocked[a["pixel"]]=a["sha256"]
    removed={a["source_row"] for a in prev}
    hashes=set(blocked.values())
    seen=set(blocked)
    history=[]
    for a in prev:
        kind="reserve" if a["id"].startswith("W") else "fixtures"
        f=PREV/kind/"images"/(a["id"]+".jpg")
        require(sha(f)==a["sha256"],"旧版排除图有变化")
        history.append((fingerprint(picture(f.read_bytes())),a["source_row"]))
    for a in read(SEED/"manifest.json"):
        f=SEED/"images"/a["split"]/a["file"]
        history.append((fingerprint(picture(f.read_bytes())),-1))
    pool=[]
    stats=Counter()
    texts=[]
    with tarfile.open(rawfile,'r:') as stream:
        entries=[json.loads(line) for line in stream.extractfile('wildreceipt/train.txt')]
        require(len(entries)==1267,"WildReceipt 训练分区条数不符")
        def signature(t):
            return {word for a in t["annotations"] if (word:=re.sub('[^a-z0-9]','',a['text'].lower())) and len(word)>2}
        for i in sorted(removed):
            texts.append((signature(entries[i]),i))
        order=sorted(range(len(entries)),key=lambda i:digest(f"pool15/{BASE_SEED}/{entries[i]['file_name']}".encode()))
        for i in order:
            it=entries[i]
            if i in removed or i in QUALITY_EXCLUSIONS:
                continue
            ref=classify(it)
            if not ref:
                continue
            entry=stream.getmember("wildreceipt/"+it["file_name"])
            if not entry.isfile() or entry.size>12*1024*1024:
                continue
            raw=stream.extractfile(entry).read()
            im=picture(raw)
            w,h=im.size
            x,y,r,b=ref["box"]
            if (min(w,h)<290 or w>=h*1.4 or min(x,y)<=1 or r>w-1 or b>h-1 or
                (w,h)!=(it['width'],it['height']) or (b-y)/h<0.009):
                continue
            pid=pixel(im)
            filehash=digest(raw)
            if pid in seen or filehash in hashes:
                stats["duplicate"]+=1
                continue
            ph=fingerprint(im)
            words=signature(it)
            near=min((ph^value).bit_count() for value,_ in history)
            common=max((len(words&other)/len(words|other) for other,_ in texts if len(words&other)>=6),default=0)
            if near<=6 or common>=.72:
                stats["near_duplicate"]+=1
                continue
            seen.add(pid)
            hashes.add(filehash)
            history.append((ph,i))
            texts.append((words,i))
            pool.append((dict(source='wildreceipt',source_row=i,source_file=it["file_name"],width=w,
                           height=h,sha256=filehash,pixel=pid,phash63=f"{ph:016x}",**ref),raw))
    print('eligible',len(pool),'duplicate checks',dict(stats))
    return pool


def table(path,columns,rows):
    buf=io.StringIO(newline='')
    csv.writer(buf).writerows([columns,*rows])
    store(path,buf.getvalue().encode('utf-8-sig'))


def make():
    pool=select_source()
    require(len(pool)>=3*(N+BACKUP),"合格票据数量不足")
    cfg=dict(schema=2,initial_train=24,validation=6,budget=K,rounds=3,window_size=N,
        selection_seed=BASE_SEED,priority=['wrong_box','miss','wrong_text','correct'],
        strategy='largest_remainder_by_report',target_errors=11,source_order=['wildreceipt'],
        reserve_count=3*(N+BACKUP),confidence=.25,previous='same-arm',mode='trial_only',
        feedback_source='feedback',public_source='wildreceipt/train.txt',spare_per_round=BACKUP)
    save(CONFIG,cfg)
    records=[]
    protocol=[]
    all_rows=[]
    rand_rows=[]
    base=[[0,r['file'],'冷启动训练','storage/seed/images/train/'+r['file'],r['sha256']]
          for r in read(SEED/'manifest.json') if r['split']=='train']
    require(len(base)==24,'冷启动训练数量不符')
    header=['轮次','票号','候选顺序','图片文件','来源训练分区行号（从0开始）','宽','高','文件SHA256','像素SHA256']
    for n in range(1,4):
        candidates=[]
        spares=[]
        dest=PUBLIC/f'N{n}'
        rows=[]
        for pos in range(1,N+BACKUP+1):
            index=(n-1)*N+pos-1 if pos<=N else 3*N+(n-1)*BACKUP+pos-N-1
            src,raw=pool[index]
            code=f"N{n}-{pos:02d}" if pos<=N else f"N{n}-B{pos-N:02d}"
            record=dict(src,id=code,round=n,position=pos,spare=pos>N)
            records.append(record)
            store(RESERVE/"images"/(code+".jpg"),raw)
            if pos>N:
                spares.append(code)
                continue
            candidates.append(code)
            store(dest/"候选集"/(code+".jpg"),raw)
            row=[f'N{n}',code,pos,code+'.jpg',src['source_row'],src['width'],src['height'],src['sha256'],src['pixel']]
            rows.append(row)
            all_rows.append(row)
        # Fixed ticket positions, no access to predictions, annotations or user feedback.
        seed=BASE_SEED+n
        selected=sorted(random.Random(seed).sample(range(1,N+1),K))
        control=[rows[j-1] for j in selected]
        for row in control:
            store(dest/"随机组"/row[3],(dest/"候选集"/row[3]).read_bytes())
            base.append([n,row[1],'当轮随机新增',f'三轮数据/N{n}/随机组/'+row[3],row[-2]])
        table(dest/"候选清单.csv",header,rows)
        table(dest/"随机组清单.csv",header,control)
        table(dest/"随机组累计清单.csv",['加入轮次','票号或文件名','来源','路径（相对round15）','文件SHA256'],base)
        protocol.append(dict(round=n,seed=seed,candidates=candidates,random_slots=selected,
                             random_ids=[r[1] for r in control],backup=spares,train_size=len(base)))
        rand_rows.extend(control)
        print('round',n,'random',selected,'cumulative',len(base))
    table(PUBLIC/"三轮候选清单.csv",header,all_rows)
    table(PUBLIC/"随机组总清单.csv",header,rand_rows)
    save(RESERVE/"manifest.json",records)
    save(PLAN,dict(schema=1,archive_sha256=ARCHIVE,split="wildreceipt/train.txt",
         pool_order="SHA256(pool15/20261229/{file_name})",random_method="sorted(random.Random(seed).sample(range(1,31),15))",
         manifest=sha(RESERVE/"manifest.json"),config=sha(CONFIG),rounds=protocol))
    save(PUBLIC/"抽样方案.json",read(PLAN))
    save(RESERVE/"source.json",dict(source="WildReceipt/train.txt",archive=ARCHIVE,rows=1267,
        pool_size=90,spares=9,blocked_previous=sha(SEED/'blocked.json'),excluded_preexisting_bank=LEGACY_BANK,
        excluded_fixtures=sha(BASE/'fixtures/manifest.json'),reference_only=True,quality_exclusions=QUALITY_EXCLUSIONS,
        official_url="https://download.openmmlab.com/mmocr/data/wildreceipt.tar",seed=BASE_SEED))
    print("manifest",sha(RESERVE/'manifest.json'),"config",sha(CONFIG),"plan",sha(PLAN))


if __name__=="__main__":
    make()
