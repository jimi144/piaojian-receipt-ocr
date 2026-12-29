"""独立的本地训练任务。只读项目权重，按任务保存数据、参数、曲线和结果。"""
from pathlib import Path
import csv
import json
import os
import secrets
import subprocess
import sys
import time
import traceback
import zipfile

from common import (ROOT, DET, OCR, digest, encode, exclusive, picture, pixel, png,
                    read, require, save, sha, stamp, store)
import local_models as lm
from local_config import normalize
from local_data import JOBS, dataset, protection, getdir
from protocol import yolo, FILES as BASE_FILES
from validate import overlap

PROCESS=None
CURRENT=None

# 把每个试训版本用到的代码、默认参数和环境锁文件一起保存，便于按清单复核。
SOURCE_FILES=(*BASE_FILES, "local_train.py","local_config.py","local_data.py","local_models.py",
              "local_runtime.py","local_routes.py","user_trials.py","user_review.py",
              "user_dataset.py","user_routes.py","online_models.py","online_bench.py")


def code_digest():
    return digest(encode({name:sha(ROOT/name) for name in SOURCE_FILES}))


def plan_for(did,chosen,settings):
    cfg,notes=normalize(settings)
    src,doc=dataset(did)
    parent=cfg["parent"]
    if doc.get('return_from'):
        require(parent==doc['return_from']['tag'],'回流训练集须从识别时的模型继续微调。')
    mode=cfg['mode'] if cfg['mode']!='auto' else doc['mode']
    require(mode==doc['mode'] or doc['mode']=='both','所选数据缺少此训练方式要求的标注。')
    train=[r['file'] for r in doc['samples'] if r['split']=='train']
    if chosen is None: chosen=train
    require(isinstance(chosen,list) and chosen and all(isinstance(k,str) for k in chosen) and
            len(set(chosen))==len(chosen) and set(chosen)<=set(train),'请选择至少一张训练票，不能混入验证集。')
    cfg['mode']=mode
    version=lm.resolve(parent)
    selected=set(chosen)
    # 已导入的旧数据也按当前隔离清单重新核验，不允许通过换一版模型交换训练和验证分区。
    blocked,fixed=protection()
    earlier_train,earlier_val=lm.partitions(parent)
    origin=doc.get('return_from') or {}
    # 线上半精度包只承担推理。继续微调时校验反馈来自该原模型导出的版本。
    if origin:
        import online_models
        source_tag=origin.get('origin_tag',parent)
        source=online_models.resolve(source_tag)
        require(online_models.base(source_tag)==parent and source.key==origin['version']
                and source.seal==origin['seal'],'回流来源与原识别版本不一致。')
    added=0
    for r in doc['samples']:
        if r['split']=='train' and r['file'] not in selected:continue
        ids={r['pixel'],r['source_sha256'],r['sha256']}
        require(ids.isdisjoint(blocked),'样本属于隔离测试集或扩展验证集，请重新选择。')
        if r['split']=='train':
            require(ids.isdisjoint(fixed) and ids.isdisjoint(earlier_val),'训练区包含起始模型或其父版本的验证票。')
            if origin and r['pixel'] in origin['keys'] and r.get('review',{}).get('version')==origin['version']:added+=1
        else:
            require(ids.isdisjoint(earlier_train),'验证区包含起始模型已训练的票，请重划分区。')
    if doc.get('return_from'):
        require(origin.get('train_version',origin['version'])==version.key and added>0,'请至少勾选一张本轮已复核的回流票。')
    return dict(dataset=did,name=doc['name'],config=cfg,parent_id=version.id,selected=sorted(chosen),
                train=len(chosen),val=doc['val'],parent_seal=version.seal,returned=added,
                source_manifest=sha(src/'data.json'),code_id=code_digest(),notes=notes)


def progress(job,state,phase,**kwargs):
    save(job/'progress.json',dict(status=state,phase=phase,updated=stamp(),**kwargs),replace=True)


def active():
    return PROCESS is not None and PROCESS.poll() is None


def job_state(job):
    state=read(job/'progress.json')
    if state['status']=='running' and not (active() and CURRENT==job.name):
        try:
            with exclusive('local-train'):
                if time.time()-(job/'progress.json').stat().st_mtime>12:
                    state.update(status='interrupted',phase='上次任务中断，请重新启动')
        except RuntimeError:
            pass
    spec=read(job/'job.json')
    return dict(state,id=job.name,created=spec['created'],name=spec['name'],train=spec['train'],
                val=spec['val'],config=spec['config'],dataset=spec['dataset'],returned=spec.get('returned',0))


def history():
    files=sorted(JOBS.glob('*/job.json'),key=lambda p:p.stat().st_mtime,reverse=True)
    return [job_state(p.parent) for p in files[:40] if (p.parent/'progress.json').is_file()]


def start(plan):
    global PROCESS,CURRENT
    import dashboard
    require(not active() and not dashboard.in_use(),"显卡正在使用，等当前训练或识别结束后再启动。")
    from model_runtime import runtime
    runtime.stop()
    runtime.reader=runtime.loaded=None
    from local_runtime import release
    release()
    code=secrets.token_hex(12)
    job=JOBS/code
    job.mkdir(exist_ok=False,parents=True)
    files={name:store(job/'source'/name,(ROOT/name).read_bytes()) for name in SOURCE_FILES}
    require(digest(encode(files))==plan['code_id'],'代码有变化，请重新核对训练计划。')
    save(job/'source.json',files)
    save(job/'job.json',dict(plan,id=code,created=stamp()))
    save(job/'config.json',plan['config'])
    progress(job,'running','准备训练数据')
    try:
        with (job/'train.log').open('ab') as out:
            PROCESS=subprocess.Popen([DET,'-B','-u',ROOT/'local_train.py','run',code],
                     cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                     env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8',YOLO_OFFLINE='true'),
                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        CURRENT=code
    except OSError:
        progress(job,'failed','训练进程未启动')
        raise
    return job_state(job)


def check_stop(job):
    if (job/'cancel').exists():
        raise InterruptedError("已取消")


def materialize(job,plan):
    src,doc=dataset(plan['dataset'])
    require(sha(src/'data.json')==plan['source_manifest'],'导入数据已经变化。')
    selected=set(plan['selected'])
    cfg=plan['config']
    dest=job/'dataset'
    rows=[]
    for orig in doc['samples']:
        check_stop(job)
        s=orig['split']
        if s=='train' and orig['file'] not in selected: continue
        raw=(src/'originals'/orig['file']).read_bytes()
        require(digest(raw)==orig['sha256'],'源图指纹发生变化，请重新导入。')
        im=picture(raw)
        require(pixel(im)==orig['pixel'],'源图像素发生变化。')
        row=dict(orig,file=f'{len(rows)+1:06d}.png')
        name=row['file']
        if cfg['mode']!='ocr':
            store(dest/'images'/s/name,raw)
            store(dest/'labels'/s/(Path(name).stem+'.txt'),yolo(row['box'],im.width,im.height))
        if cfg['mode']!='detector':
            crop=im.crop(row['box']) if row['box'] else im
            store(dest/'ocr'/s/name,png(crop))
        rows.append(row)
    require(sum(r['split']=='train' for r in rows)==plan['train'] and len(rows)==plan['train']+plan['val'],'样本数量不符。')
    if cfg['mode']!='ocr':
        store(dest/'receipt.yaml',('path: '+json.dumps(dest.as_posix(),ensure_ascii=False)+
             '\ntrain: images/train\nval: images/val\nnames: [paid_amount]\n').encode())
    if cfg['mode']!='detector':
        for part in ('train','val'):
            content=''.join('ocr/'+part+'/'+r['file']+'\t'+r['amount']+'\n' for r in rows if r['split']==part)
            store(dest/(part+'.txt'),content.encode())
    save(dest/'manifest.json',rows)
    return rows


def detector(job,plan):
    import torch
    from ultralytics import YOLO
    settings=plan['config']
    cfg=settings['detector'].copy()
    require(torch.cuda.is_available(),"没有可用的 CUDA 设备。")
    model=YOLO(str(parent_model(plan).detector))
    phase='YOLO 金额检测'
    progress(job,'running',phase,epoch=0,epochs=cfg['epochs'])
    def before(t):
        require(len(t.train_loader.dataset)==plan['train'] and len(t.test_loader.dataset)==plan['val'],'YOLO 实际读取的样本数与预览不一致。')
    def tick(t):
        check_stop(job)
        progress(job,'running',phase,epoch=int(t.epoch)+1,epochs=cfg['epochs'])
    model.add_callback('on_train_start',before)
    model.add_callback('on_fit_epoch_end',tick)
    model.add_callback('on_train_batch_end',lambda trainer:check_stop(job))
    model.train(data=str(job/'dataset/receipt.yaml'),project=job.as_posix(),name='yolo',exist_ok=True,
                verbose=False,**cfg)
    check_stop(job)
    best=job/'yolo/weights/best.pt'
    require(best.is_file(),"未找到 YOLO 最佳权重。")
    store(job/'weights/best.pt',best.read_bytes())
    progress(job,'running','验证 YOLO 检测框')
    net=YOLO(str(best))
    vals=net.val(data=str(job/'dataset/receipt.yaml'),split='val',batch=cfg['batch'],imgsz=cfg['imgsz'],
                device=0,workers=0,plots=False,save_json=False,project=job.as_posix(),name='verify',verbose=False)
    scores={}
    for r in read(job/'dataset/manifest.json'):
        if r['split']!='val':continue
        check_stop(job)
        path=job/'dataset/images/val'/r['file']
        y=net.predict(str(path),conf=.25,imgsz=cfg['imgsz'],max_det=1,device=0,verbose=False)[0].boxes.cpu()
        box=y.xyxy[0].round().int().tolist() if len(y) else None
        scores[r['file']]={'box':box,'iou':overlap(box,r['box']) if box else 0}
    save(job/'detection.json',dict(map50=float(vals.box.map50),localized=sum(v['iou']>=.5 for v in scores.values()),
        missed=sum(v['box'] is None for v in scores.values()),predictions=scores,weight_sha=sha(best)))


def ocr(job,plan):
    import numpy as np
    import paddle
    from PIL import Image
    import amount_ocr as engine
    cfg=plan['config']['ocr']
    rate=cfg['learning_rate']
    batch=cfg['batch']
    progress(job,'running','载入 OCR 编码器')
    engine.prepare()
    paddle.set_device('gpu:0')
    paddle.seed(cfg['seed'])
    rng=np.random.default_rng(cfg['seed'])
    encoder,head,chars=engine.load_layers(cfg['alphabet'])
    parent=plan['config']['parent']
    initial=parent_model(plan).head
    head.set_state_dict(paddle.load(str(initial)))
    data=job/'dataset'
    train=[r for r in read(data/'manifest.json') if r['split']=='train']
    val=[r for r in read(data/'manifest.json') if r['split']=='val']
    def features(rows):
        chunks=[]
        for pos in range(0,len(rows),batch):
            check_stop(job)
            batch_imgs=[]
            for r in rows[pos:pos+batch]:
                with Image.open(data/'ocr'/r['split']/r['file']) as im:
                    batch_imgs.append(im.convert('RGB'))
            chunks.append(engine.extract(encoder,batch_imgs))
        return paddle.concat(chunks)
    x=features(train)
    truth=[r['amount'] for r in train]
    targets=[r['amount'] for r in val]
    vx=features(val)
    optimizer=paddle.optimizer.Adam(learning_rate=rate,parameters=head.parameters())
    target=job/'weights/ocr'
    target.mkdir(exist_ok=True,parents=True)
    with (job/'ocr.csv').open('w',encoding='utf8',newline='') as f:
        sheet=csv.writer(f)
        sheet.writerow(['epoch','loss','train_exact','val_exact'])
        for i in range(cfg['epochs']):
            check_stop(job)
            head.train()
            idx=rng.permutation(len(train))
            for pos in range(0,len(train),batch):
                check_stop(job)
                indices=idx[pos:pos+batch]
                loss=engine.step_loss(head(paddle.index_select(x,paddle.to_tensor(indices),axis=0)),
                                      [truth[k] for k in indices],chars)
                require(np.isfinite(float(loss)),'OCR 损失异常，请检查学习率。')
                loss.backward()
                optimizer.step()
                optimizer.clear_grad()
            head.eval()
            with paddle.no_grad():
                loss=float(engine.step_loss(head(x),truth,chars))
                output=engine.read(head,x,chars)
                predicted=engine.read(head,vx,chars)
            right=sum(a==b for a,b in zip(predicted,targets))
            sheet.writerow([i+1,loss,sum(a==b for a,b in zip(output,truth)),right])
            f.flush()
            progress(job,'running','OCR 金额识别',epoch=i+1,epochs=cfg['epochs'],loss=round(loss,6))
    with paddle.no_grad():
        report=dict(crop_exact=right,predictions={r['file']:p for r,p in zip(val,predicted)})
        if plan['config']['mode']=='both':
            pairs=read(job/'detection.json')['predictions']
            for r in val:
                check_stop(job)
                pred=pairs[r['file']]
                pred['amount']=''
                if pred['box']:
                    with Image.open(data/'images/val'/r['file']) as im:
                        crop=im.convert('RGB').crop(pred['box'])
                    pred['amount']=engine.read(head,engine.extract(encoder,[crop]),chars)[0]
                pred['correct']=pred['amount']==r['amount'] and pred['iou']>=.5
            report['joint']=sum(p['correct'] for p in pairs.values())
            report['combined']=pairs
    save(job/'recognition.json',report)
    params=target/'head.pdparams'
    paddle.save(head.state_dict(),str(params))
    save(target/'metadata.json',dict(head_sha256=sha(params),parent=parent,config=cfg))
    progress(job,'running','导出 OCR 推理模型')
    # 在独立子进程内把现有导出器的输出根目录指到本次任务，不改实验模型。
    import recognizer
    recognizer.STATIC=job/'weights'
    recognizer.export(target,'ocr-static')


def finish(job,plan):
    stats={}
    for file in ('detection.json','recognition.json'):
        if (job/file).exists():
            stats.update({k:v for k,v in read(job/file).items() if k in ('map50','localized','missed','crop_exact','joint')})
    weights={p.relative_to(job).as_posix():sha(p) for p in (job/'weights').rglob('*') if p.is_file()}
    require(weights and stats,"未生成可用的模型或指标。")
    save(job/'result.json',dict(metrics=stats,weights=weights,dataset=plan['dataset'],config=sha(job/'config.json'),
                            job_sha=sha(job/'job.json'),manifest_sha=sha(job/'dataset/manifest.json'),
                            returned=plan.get('returned',0),code_id=plan['code_id'],
                            parent_id=plan['parent_id'],train=plan['train'],val=plan['val'],finished=stamp()))
    with zipfile.ZipFile(job/'model.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        # 模型包包含版本与代码，原票留在本机对应的数据快照中。
        for name in [*weights,'source.json',*('source/'+f for f in SOURCE_FILES),
                     'job.json','config.json','result.json','dataset/manifest.json','yolo/results.csv','ocr.csv',
                     'detection.json','recognition.json']:
            if (job/name).is_file():z.write(job/name,name)
    progress(job,'done','训练已完成',metrics=stats)


def parent_model(plan):
    version=lm.resolve(plan['config']['parent'])
    require(version.seal==plan['parent_seal'] and version.id==plan['parent_id'],'起始模型校验失败。')
    return version


def run(job,plan):
    try:
        with exclusive('local-train'),exclusive('gpu'):
            check_stop(job)
            require(plan['config']==normalize(read(job/'config.json'))[0],'训练配置已变化。')
            require(plan['code_id']==code_digest()==sha(job/'source.json'),'训练代码与启动时不一致。')
            parent_model(plan)
            materialize(job,plan)
            for stage,env in [('detector',DET),('ocr',OCR)]:
                if plan['config']['mode'] not in ('both',stage):continue
                check_stop(job)
                progress(job,'running','载入 YOLO 检测模型' if stage=='detector' else '载入 OCR 识别模型')
                with (job/'train.log').open('ab') as out:
                    print(stamp(),stage,flush=True)
                    result=subprocess.run([env,'-B','-u',ROOT/'local_train.py',stage,job.name],cwd=ROOT,
                                          stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                check_stop(job)
                if result.returncode:
                    message=read(job/'error.json')['error'] if (job/'error.json').exists() else '训练器异常退出。'
                    raise ValueError(message)
            check_stop(job)
            finish(job,plan)
    except InterruptedError:
        progress(job,'cancelled','本次训练已停止')
    except Exception as err:
        traceback.print_exc()
        progress(job,'failed','训练失败',error=str(err)[:320])
        raise


if __name__=='__main__':
    stage,uid=sys.argv[1:]
    job=getdir(JOBS,uid)
    plan=read(job/'job.json')
    require(plan['id']==uid,'训练编号不符。')
    try:
        {'detector':detector,'ocr':ocr,'run':run}[stage](job,plan)
    except Exception as exc:
        if stage!='run':
            hint=str(exc).strip()[:320]
            if 'out of memory' in hint.lower():hint='显存不足，请减小批量或图像尺寸。'
            save(job/'error.json',dict(error=hint or type(exc).__name__))
        raise
