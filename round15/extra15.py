"""独立的固定 15 张验证。只读已完成的模型，指标不进入选模、准入或回流。"""
import argparse
from collections import Counter
import csv
import io
import math
import os
import subprocess
import time
import sys

from common import (ROOT, BASE, WORK, SEED, RESERVE, RUN, MODELS, SETS, DET, OCR, ARMS, SANDBOX,
                    require, read, save, store, sha, picture, pixel, exclusive, name_for, sealed,
                    digest, encode, stamp)
from protocol import seed_rows, yolo
from validate import overlap

OUT=ROOT/'扩展验证15'
RESULT=OUT/'results'
BUFFER=WORK/'extra15'
LOCK='e621658b55445b1ab5c54580eb7e00699b8aab03350b1cc4da27609b301ed337'
N=15
POLICY=dict(imgsz=1280,confidence=.25,max_det=1,match_iou=.5,ap_confidence=.001,ap_iou=.7,
            ap_max_det=300,ap_batch=4,warmups=1,repeats=3,metric="amount_string_and_iou")
TITLES={'feedback':'反馈组','random':'随机组'}
KIND={'joint':'框和金额正确','miss':'漏检','location':'定位不符','read':'读数错误'}


def title(tag):
    if tag=='v0':
        return "V0 冷启动"
    n,arm=tag.split('-')
    return n.upper()+" "+TITLES[arm]


def tickets(*,deep=True):
    require(not SANDBOX,"演练环境不能写入正式扩展验证。")
    require(sha(OUT/'selection.json')==LOCK,"扩展验证清单已变动。")
    source=read(OUT/'selection.json')
    for key,f in [('manifest','manifest.json'),('yaml','receipt.yaml'),('csv','样本清单.csv')]:
        require(sha(OUT/f)==source[key],"扩展验证 "+f+" 已变动")
    rows=read(OUT/'manifest.json')
    require(len(rows)==len({r['sha256'] for r in rows})==len({r['pixel'] for r in rows})==N
            and [r['id'] for r in rows]==source['codes'] and [r['code'] for r in rows]==[f'E{i:02d}' for i in range(1,N+1)],
            "扩展验证票数、顺序或指纹不符")
    require(sha(RESERVE/'manifest.json')==source['held_out_from'] and sha(SEED/'blocked.json')==source['blocked'],
            "原始排除清单已变动。")
    if not deep:
        return rows
    cfg=read(SEED/'blocked.json')
    for r in read(RESERVE/'manifest.json')+read(BASE/'fixtures/manifest.json'):
        cfg[r["pixel"]]=r["sha256"]
    require(not set(cfg)&{r['pixel'] for r in rows} and not set(cfg.values())&{r['sha256'] for r in rows},
            "扩展验证票与实验数据重合。")
    require(not {r['sha256'] for r in seed_rows()}&{r['sha256'] for r in rows},"扩展验证与冷启动重合。")
    for part,suffix in [('images','.jpg'),('labels','.txt')]:
        require({f.name for f in (OUT/part/'val').iterdir()}=={r['code']+suffix for r in rows},
                "评估目录出现缺失或额外文件。")
    for r in rows:
        f=OUT/'images/val'/r['file']
        raw=f.read_bytes()
        im=picture(raw)
        require(digest(raw)==r['sha256'] and pixel(im)==r['pixel'] and im.size==(r['width'],r['height']) and
                (OUT/'labels/val'/(r['code']+'.txt')).read_bytes()==yolo(r['box'],*im.size),"参考图或框变化 "+r['code'])
    return rows


def models(rows):
    targets=['v0']
    excluded={r['pixel'] for r in rows}
    raw={r['sha256'] for r in rows}
    for n in range(1,4):
        job=RUN/f'n{n}'
        if not (job/'result.json').exists():
            break
        result=read(job/'result.json')
        require(not result['sandbox'] and result['round']==n and sha(job/'plan.json')==result['plan'] and
                sha(job/'evaluation.json')==result['evaluation'],"已完成模型的记录无效。")
        schedule=read(job/'plan.json')['schedule']
        for arm in ARMS:
            tag=name_for(n,arm)
            spec=schedule[tag]
            ds=SETS/spec['dataset']
            require(sha(RUN/tag/'sealed.json')==result['models'][tag]['seal'] and
                    result['models'][tag]['dataset']==spec['dataset'] and sha(ds/'manifest.json')==spec['manifest']
                    and sha(ds/'provenance.json')==spec['provenance'],"模型与训练记录不匹配。")
            prov=read(ds/'provenance.json')['sources']
            require(not excluded & {v.get('pixel') for v in prov.values()}
                    and not raw & {v['sha256'] for v in read(ds/'manifest.json')}, "训练与扩展验证重复。")
            targets.append(tag)
    return targets


def identity(tag):
    return dict(tag=tag,seal=sha(RUN/tag/'sealed.json'),selection=LOCK,policy=POLICY,
                evaluator=sha(ROOT/'extra15.py'),runtime=sha(ROOT/'model_runtime.py'),ocr=sha(ROOT/'static_ocr.py'))


def score(box,amount,truth):
    iou=overlap(box,truth['box']) if box else 0
    exact=amount==truth['amount']
    kind='miss' if not box else 'location' if iou<POLICY['match_iou'] else 'read' if not exact else 'joint'
    return dict(iou=iou,exact=exact,outcome=kind)


def summarize(samples):
    categories=Counter(s["outcome"] for s in samples)
    require(len(samples)==N and set(categories)<=set(KIND),"评估输出不完整。")
    return dict(n=N,exact=sum(s['exact'] for s in samples),
                crop_exact=sum(s['crop']==s['expected'] for s in samples),
                **{k:categories[k] for k in KIND})


def calculate_ap(tags):
    from ultralytics import YOLO
    for tag in tags:
        model=sealed(tag)
        p=POLICY
        measure=YOLO(str(MODELS/tag/'best.pt')).val(
            data=str(OUT/'receipt.yaml'),split='val',batch=p['ap_batch'],imgsz=p['imgsz'],conf=p['ap_confidence'],
            iou=p['ap_iou'],max_det=p['ap_max_det'],device=0,workers=0,plots=False,save_json=False,
            project=(BUFFER/'detector').as_posix(),name=tag,exist_ok=True,verbose=False)
        ap=float(measure.box.map50)
        require(math.isfinite(ap) and 0<=ap<=1,"检测指标异常")
        save(BUFFER/'ap'/(tag+'.json'),dict(key=identity(tag),id=model['entry']['id'],map50=ap))
        print('AP',tag,ap,flush=True)


def infer(tags,rows):
    import paddle
    from model_runtime import runtime
    paddle.set_device("gpu:0")
    try:
        for tag in tags:
            model=sealed(tag)
            entry=model['entry']
            ap=read(BUFFER/'ap'/(tag+'.json'))
            require(ap['key']==identity(tag) and ap['id']==entry['id'],"检测与识别使用的模型不一致。")
            samples=[]
            for r in rows:
                raw=(OUT/'images/val'/r['file']).read_bytes()
                require(digest(raw)==r['sha256'],"扩展验证票发生变化。")
                im=picture(raw)
                pred=runtime.run(entry,im,raw)
                require(pred['version']==tag+'@'+entry['id'],"推理模型不匹配")
                crop=im.crop(r['box'])
                runtime.reader(crop)
                timings=[]
                for _ in range(POLICY['repeats']):
                    start=time.perf_counter_ns()
                    replay=runtime.run(entry,picture(raw),raw)
                    timings.append((time.perf_counter_ns()-start)/1e6)
                    require(replay==pred,"重复推理输出不一致")
                    transcript=runtime.reader(crop)
                line=pred['lines'][0] if pred['lines'] else {}
                box=line.get('box')
                samples.append(dict(code=r['code'],source_id=r['id'],box=r['box'],expected=r['amount'],
                    actual=pred['amount'],predicted_box=box,confidence=line.get('score'),crop=transcript,raw_times=timings,
                    **score(box,pred['amount'],r)))
            out=dict(key=identity(tag),id=entry['id'],tag=tag,train=model['train'],parent=model['parent'],
                     map50=ap['map50'],predictions=samples,device=paddle.device.cuda.get_device_name(0),
                     completed=stamp(),**summarize(samples))
            save(RESULT/(tag+'.json'),out)
            print(tag,out['joint'],out['exact'],out['map50'],flush=True)
    finally:
        runtime.stop()


def verified(tag,rows):
    m=read(RESULT/(tag+'.json'))
    require(m['tag']==tag and m['key']==identity(tag) and m['id']==sealed(tag)['entry']['id'],
            "扩展验证版本或权重已发生变化。")
    preds=m['predictions']
    for r,p in zip(rows,preds,strict=True):
        require((p['code'],p['source_id'],p['box'],p['expected'])==(r['code'],r['id'],r['box'],r['amount']) and
                all(p[k]==v for k,v in score(p['predicted_box'],p['actual'],r).items()), "逐票结果不一致。")
    require(all(m[k]==v for k,v in summarize(preds).items()) and 0<=m['map50']<=1,"汇总记录异常。")
    return m


def child(env,method,targets):
    cmd=[env,'-B','-u',ROOT/'extra15.py',method,*targets]
    res=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,PYTHONUTF8="1",PYTHONIOENCODING="utf-8"),
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    require(res.returncode==0,'扩展验证子进程未完成 '+method)


def export(rows,results):
    buf=io.StringIO(newline='')
    sheet=csv.writer(buf)
    sheet.writerow(['模型','训练张数','固定扩展验证张数','mAP@0.5','金额正确','金额准确率','框和金额均正确','联合准确率',
                    '漏检','定位不符','读数错误','真值裁剪识别正确','比父模型新增联合正确','比父模型丢失联合正确','权重版本','样本清单哈希'])
    detail=io.StringIO(newline='')
    items=csv.writer(detail)
    items.writerow(['模型','票号','源编号','参考金额','预测金额','正确金额框','预测金额框','检测分数','IoU','金额是否正确','联合判定','真值框读数'])
    for name,m in results.items():
        parent=results.get(m['parent'])
        p=m['predictions']
        if parent:
            pairs=[(b['outcome']=='joint',a['outcome']=='joint') for b,a in zip(parent['predictions'],p,strict=True)]
            gained=pairs.count((False,True))
            lost=pairs.count((True,False))
        else:
            gained=lost=''
        sheet.writerow([title(name),m['train'],N,round(m['map50'],6),m['exact'],f"{m['exact']/N:.2%}",m['joint'],
            f"{m['joint']/N:.2%}",m['miss'],m['location'],m['read'],m['crop_exact'],gained,lost,m['id'],LOCK])
        for v in p:
            items.writerow([title(name),v['code'],v['source_id'],v['expected'],v['actual'],v['box'],v['predicted_box'] or '',
                        v['confidence'],round(v['iou'],5),'是' if v['exact'] else '否',KIND[v['outcome']],v['crop']])
    for name,content in [('扩展验证汇总.csv',buf),('逐票结果.csv',detail)]:
        store(OUT/name,content.getvalue().encode('utf-8-sig'),replace=True)
    save(OUT/'evaluation.json',dict(selection=LOCK,n=N,models=results,development_set=6,locked_test_used=False,
         fingerprints={k:sha(RESULT/(k+'.json')) for k in results}),replace=True)


def run():
    with exclusive('extra15'):
        rows=tickets()
        tags=models(rows)
        missing=[t for t in tags if not (RESULT/(t+'.json')).exists()]
        for t in tags:
            if t not in missing:
                verified(t,rows)
        if missing:
            with exclusive('gpu'):
                todo=[t for t in missing if not (BUFFER/'ap'/(t+'.json')).exists()]
                if todo:
                    child(DET,'ap',todo)
                child(OCR,'infer',missing)
        records={t:verified(t,rows) for t in tags}
        export(rows,records)
        for k,m in records.items():
            print(title(k),'mAP',round(m['map50'],4),'金额',m['exact'],'联合',m['joint'],'漏检/定位/读错',m['miss'],m['location'],m['read'])
        return records


if __name__=='__main__':
    if len(sys.argv)==1:
        run()
    else:
        stage,*targets=sys.argv[1:]
        rows=tickets()
        require(stage in ('ap','infer') and targets and set(targets)<=set(models(rows)), "待测版本无效")
        if stage=='ap':
            calculate_ap(targets)
        else:
            infer(targets,rows)
