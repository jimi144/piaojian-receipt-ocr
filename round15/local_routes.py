"""本机自选训练。浏览器提交文件内容或已列出的快照编号，不接受服务器文件路径。"""
import json
import tempfile
from urllib.parse import unquote

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from common import ROOT, SANDBOX, digest, encode, exclusive, read, require, sha, store
import dashboard
import local_config as lc
import local_data as ld
import local_train as lt
import local_models as lm

router=APIRouter()


@router.get('/local')
def page():
    return FileResponse(ROOT/'local.html')


@router.get('/local.js')
def script():
    return FileResponse(ROOT/'local.js',media_type='text/javascript')


@router.get('/local.css')
def css():
    return FileResponse(ROOT/'local.css',media_type='text/css')


async def body(request,limit=lc.MAX_CONFIG):
    buf=bytearray()
    async for chunk in request.stream():
        require(len(buf)+len(chunk)<=limit,"请求过大。")
        buf.extend(chunk)
    try:value=json.loads(buf)
    except (ValueError,RecursionError):
        raise ValueError("请求格式无效。") from None
    require(isinstance(value,dict),"请求格式无效。")
    return value


@router.get('/api/local/state')
def state():
    snapshots=[]
    for name,(label,path) in ld.sources().items():
        if (path/'manifest.json').is_file():
            rows=read(path/'manifest.json')
            snapshots.append(dict(id=name,title=label,train=sum(r['split']=='train' for r in rows),
                                  val=sum(r['split']=='val' for r in rows)))
    imports=[]
    for p in sorted(ld.DATA.glob('*/data.json'),key=lambda f:f.stat().st_mtime,reverse=True)[:30]:
        try:
            _,info=ld.dataset(p.parent.name)
            imports.append(dict(id=p.parent.name,name=info['name'],train=info['train'],val=info['val'],mode=info['mode']))
        except (ValueError,OSError,KeyError):
            continue
    return dict(sandbox=bool(SANDBOX),snapshots=snapshots,parents=lm.choices(),imports=imports,config=lc.defaults(),busy=dashboard.in_use() or lt.active(),
                jobs=lt.history())


@router.get('/api/local/template')
def template():
    return Response(encode(lc.defaults()),media_type='application/json',headers={
        'Content-Disposition':'attachment; filename="receipt-training.json"'})


@router.post('/api/local/config')
async def settings(request:Request):
    payload=await body(request,2*lc.MAX_CONFIG)
    text=payload.get('text')
    require(isinstance(text,str),"请选择 JSON 或 YAML 文件。")
    cfg,notes=lc.normalize(lc.document(text.encode('utf-8')),payload.get('base'))
    require(any(m['id']==cfg['parent'] for m in lm.choices()),'导入配置的起始模型尚未完成，请修改 parent。')
    return dict(config=cfg,warnings=notes)


@router.post('/api/local/import/{style}')
async def upload(style:str,request:Request):
    require(style in ('folder','zip'),'数据格式无效。')
    title=unquote(request.headers.get('x-dataset-name','')).strip()
    require(title and len(title)<=180 and not any(ord(c)<32 for c in title),'请检查文件夹名称。')
    limit=ld.MAX_TOTAL+6*1024*1024
    ld.INCOMING.mkdir(parents=True,exist_ok=True)
    with exclusive('local-import'),tempfile.TemporaryFile(dir=ld.INCOMING) as tmp:
        size=0
        async for chunk in request.stream():
            size+=len(chunk)
            require(size<=limit,"导入包超过 2 GB。")
            await run_in_threadpool(tmp.write,chunk)
        tmp.seek(0)
        return await run_in_threadpool(ld.import_folder if style=='folder' else ld.import_zip,tmp,title)


@router.post('/api/local/snapshot/{key}')
def snapshot(key:str):
    items=ld.sources()
    require(key in items,"快照不存在或尚未封存。")
    title,folder=items[key]
    with exclusive('local-import'):
        return ld.build(ld.disk_files(folder),title)


@router.get('/api/local/data/{key}')
def record(key:str):
    _,obj=ld.dataset(key)
    return ld.public(obj,key)


@router.get('/api/local/data/{key}/image/{index}')
def image(key:str,index:int):
    folder,obj=ld.dataset(key)
    require(0<=index<len(obj['samples']),'找不到样本。')
    sample=obj['samples'][index]
    target=folder/'originals'/sample['file']
    require(ld.rooted(target) and sha(target)==sample['sha256'],'数据内容已变化。')
    return FileResponse(target,media_type='image/png')


def choice(payload):
    return lt.plan_for(payload.get('dataset'),payload.get('selected'),payload.get('config'))


@router.post('/api/local/preview')
async def preview(request:Request):
    plan=await run_in_threadpool(choice,await body(request,2*1024*1024))
    return dict(name=plan['name'],train=plan['train'],val=plan['val'],mode=ld.MODES[plan['config']['mode']],
                parent=plan['config']['parent'],returned=plan['returned'],code_id=plan['code_id'],
                token=digest(encode(plan)),config=plan['config'])


def launch(payload):
    with exclusive('control'):
        plan=choice(payload)
        require(digest(encode(plan))==payload.get('token'),'数据或参数有变化，请再次核对。')
        return lt.start(plan)


@router.post('/api/local/start')
async def start(request:Request):
    return await run_in_threadpool(launch,await body(request,2*1024*1024))


@router.get('/api/local/jobs')
def jobs():
    return dict(busy=dashboard.in_use() or lt.active(),jobs=lt.history(),parents=lm.choices())


@router.post('/api/local/jobs/{job}/cancel')
def cancel(job:str):
    folder=ld.getdir(ld.JOBS,job)
    require(lt.job_state(folder)['status']=='running','任务已经结束。')
    store(folder/'cancel',b'stop')
    return {'ok':True}


@router.get('/api/local/jobs/{job}/file/{part}')
def download(job:str,part:str):
    folder=ld.getdir(ld.JOBS,job)
    files={'model':'model.zip','config':'config.json','report':'result.json','log':'train.log',
           'detector':'yolo/results.csv','ocr':'ocr.csv','manifest':'dataset/manifest.json'}
    require(part in files,'未知的下载类型。')
    dest=folder/files[part]
    require(ld.rooted(dest) and dest.is_file(),'该文件尚未生成。')
    if part=='model':
        require(lt.job_state(folder)['status']=='done','模型尚未封存。')
    return FileResponse(dest,filename=f"local-{job[:8]}-{part}{dest.suffix}",media_type="application/octet-stream")
