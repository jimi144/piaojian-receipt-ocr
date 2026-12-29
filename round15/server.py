"""仅监听本机的独立工作台。训练、标注及预测均与旧版的业务记录隔离。"""
import argparse
import asyncio
from contextlib import asynccontextmanager
import csv
import io
import json
import os
import socket
from threading import Lock
import traceback
import webbrowser

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from common import (ROOT, HOST, PORT, URL, RUN, WORK, SANDBOX, MAX_BYTES, require, read, sha,
                    name_for, sealed, exclusive)
from intake import (KINDS, current, scan, report, scan_record, check_origin, source_path, pick_reserve,
                    identities, infer, lock_selection, folder, preview)
from model_runtime import runtime
import dashboard
import quality
import labels
import local_routes
import local_runtime
import user_routes
import online_routes
from train import advance

mutation=Lock()
OPEN=False
OPEN_PAGE="/"


@asynccontextmanager
async def lifespan(app):
    identities()
    sealed("v0")
    # 接续已保存的核验。工作台重启不会改变选票、任务或人工结果。
    n=current()
    if not (folder(n)/"selection.json").exists():
        with exclusive("control"):
            quality.capture(n)
    if OPEN:
        asyncio.get_running_loop().call_later(.6,webbrowser.open,URL+OPEN_PAGE)
    try:
        yield
    finally:
        runtime.stop()
        local_runtime.release()


app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
app.include_router(local_routes.router)
app.include_router(user_routes.router)
app.include_router(online_routes.router)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=[HOST])


@app.middleware("http")
async def local(request:Request,call_next):
    if request.headers.get("origin",URL)!=URL or request.headers.get("sec-fetch-site")=="cross-site":
        return JSONResponse({"detail":"请从本机工作台访问。"},403)
    if request.method!="GET" and (request.headers.get("origin")!=URL or
                                  request.headers.get("x-receipt-copy")!="1"):
        return JSONResponse({"detail":"请从本机工作台操作。"},403)
    response=await call_next(request)
    response.headers.update({"Cache-Control":"no-store","X-Frame-Options":"DENY","Referrer-Policy":"no-referrer",
        "X-Content-Type-Options":"nosniff",
        "Content-Security-Policy":"default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
                                  "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"})
    return response


@app.exception_handler(ValueError)
async def invalid(request,error):
    return JSONResponse({"detail":str(error)[:180]},409)


@app.exception_handler(RuntimeError)
async def busy(request,error):
    return JSONResponse({"detail":str(error)[:180]},503)


@app.exception_handler(OSError)
async def files(request,error):
    return JSONResponse({"detail":"文件不可用，请核对新副本及环境配置。"},503)


def serialize(fn,*args):
    if not mutation.acquire(blocking=False):
        raise HTTPException(409,"上一项操作还在进行。")
    try:
        with exclusive("control"):
            return fn(*args)
    finally:
        mutation.release()


class Action(BaseModel):
    model_config=ConfigDict(extra="forbid")
    number:int=Field(ge=1,le=999,strict=True)


class Feedback(Action):
    key:str=Field(pattern="^[a-f0-9]{64}$")
    kind:str=Field(max_length=16)
    amount:str=Field(default="",max_length=24)


class Freeze(Action):
    token:str=Field(pattern="^[a-f0-9]{64}$")


@app.get("/")
def home():
    return FileResponse(ROOT/"index.html")


@app.get("/style.css")
def style():
    return FileResponse(ROOT/"style.css",media_type="text/css")


@app.get("/app.js")
def app_script():
    return FileResponse(ROOT/"app.js",media_type="text/javascript")


@app.get("/monitor.js")
def monitor_script():
    return FileResponse(ROOT/"monitor.js",media_type="text/javascript")


@app.get("/monitor.css")
def monitor_style():
    return FileResponse(ROOT/"monitor.css",media_type="text/css")


@app.get("/flow")
def show_handoff():
    # 直接从历史快照生成只读视图，不调用识别、标注同步、训练或部署接口。
    from handoff import page
    return Response(content=page(), media_type="text/html")


@app.get("/handoff.js")
def handoff_script():
    return FileResponse(ROOT/"handoff.js",media_type="text/javascript")


@app.get("/handoff.css")
def handoff_style():
    return FileResponse(ROOT/"handoff.css",media_type="text/css")


@app.get("/favicon.ico")
def icon():
    return Response(status_code=204)


@app.get("/api/state")
def state(n:int|None=None):
    return dashboard.snapshot(n)


@app.get("/api/training/{n}")
def training_status(n:int):
    # 训练时只刷新进度，避免每次都读取全部票面、人工标注和历史清单。
    active=current()
    require(1<=n<=active,"找不到该轮。")
    return dict(round=n,current=active,training=dashboard.progress(n))


@app.get("/api/health")
def health():
    return {"service":"receipt-round15","sandbox":bool(SANDBOX),"version":1,"quality":True,"monitor":True,"extra15":True,"local_train":True,"user_test":True,"online":True}


@app.get("/api/extra15/{kind}")
def extra_report(kind:str):
    files={"summary":"扩展验证汇总.csv","detail":"逐票结果.csv","list":"样本清单.csv"}
    require(kind in files and dashboard.supplemental(),"扩展验证结果尚未就绪。")
    return FileResponse(ROOT/"扩展验证15"/files[kind],media_type="text/csv",filename=f"extra15-{kind}.csv")


@app.get("/api/studio")
def status():
    try:
        with socket.create_connection(("127.0.0.1",8092 if SANDBOX else 8091),timeout=.25):
            return {"up":True}
    except OSError:
        return {"up":False}


@app.get("/api/photo/{n}/{key}")
def image(n:int,key:str):
    item=scan_record(n,key)
    path=source_path(item)
    require(sha(path)==item["saved"],"源文件校验失败。")
    return FileResponse(path,media_type="image/jpeg" if item["source"]=="wildreceipt" else "image/png")


async def body_image(request):
    if request.headers.get("content-type") not in ("image/jpeg","image/png"):
        raise HTTPException(415,"请上传 JPG 或 PNG。")
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>MAX_BYTES:
            raise HTTPException(413,"文件超过 12 MB。")
        data+=chunk
    return bytes(data)


app.state.read_image=body_image


def recognize(n,raw,code=None,tag=None):
    require(n==current(),"轮次已变化，请刷新页面。")
    require(not dashboard.active_process(),"两组正在训练，请等本轮结束再试。")
    if code is not None:
        raw=pick_reserve(n,code)
    with exclusive("gpu"):
        import paddle
        paddle.set_device("gpu:0")
        if tag is not None:
            require(tag in dashboard.trial_tags(),"该模型版本未完成验证。")
            # 只读试用仍拦截正式测试票；已在副本中用过的新票允许继续比较，不写反馈。
            im,_,_=check_origin(1,raw)
            return {"prediction":infer(runtime,sealed(tag)["entry"],im,raw),"width":im.width,"height":im.height}
        row,duplicate=scan(n,raw,runtime)
        return {"key":row["pixel"],"duplicate":duplicate}


@app.post("/api/upload/{n}")
async def upload(n:int,request:Request):
    return await run_in_threadpool(serialize,recognize,n,await body_image(request))


@app.post("/api/trial/{tag}")
async def trial(tag:str,request:Request):
    return await run_in_threadpool(serialize,recognize,current(),await body_image(request),None,tag)


@app.post("/api/reserve/{n}/{code}")
def reserve(n:int,code:str):
    return serialize(recognize,n,None,code)


def try_queue(n,keys):
    if not keys:
        return ""
    try:
        labels.add_tasks(n,keys)
        return ""
    except (RuntimeError,ValueError,KeyError,OSError) as e:
        print("标注队列待重试",n,type(e).__name__,flush=True)
        return "反馈已保存在新副本。"+(str(e) if type(e)==RuntimeError else "标注任务尚未同步，请检查后重试。")


def save_report(body):
    n=body.number
    rec,dup=report(n,body.key,body.kind,body.amount)
    stats=quality.capture(n)
    return dict(duplicate=dup,warning="",key=body.key,stats=stats)


@app.post("/api/feedback")
def feedback(body:Feedback):
    return serialize(save_report,body)


def freeze(body):
    choice=lock_selection(body.number,body.token)
    return dict(warning=try_queue(body.number,choice["members"]))


@app.post("/api/freeze")
def choose(body:Freeze):
    return serialize(freeze,body)


def pull(n):
    require(n==current() and not dashboard.in_use(),"轮次已变化或正在训练。")
    ready=labels.sync(n)
    return dict(submitted=sum(1 for v in ready.values() if v["state"]=="ready"),count=len(ready))


@app.post("/api/sync")
def update(body:Action):
    return serialize(pull,body.number)


@app.post("/api/train")
def start(body:Action):
    def launch():
        require(not local_routes.lt.active(),"请等本地训练结束后再启动本轮实验。")
        return dashboard.start(body.number)
    return {"process":serialize(launch)}


@app.post("/api/advance")
def next_round(body:Action):
    serialize(advance,body.number)
    return {"round":current()}


def recheck(n,key):
    from common import ARMS
    from intake import image_for, scan_path
    from validate import overlap
    require(1<=n<=current() and not dashboard.active_process(),"请在本轮训练结束后再回看。")
    files=RUN/f"n{n}"
    require((files/"result.json").is_file(),"该轮训练尚未结束。")
    result=read(files/"result.json")
    require(result["plan"]==sha(files/"plan.json"),"训练计划发生变化。")
    approved,choice=dashboard.review_set(n,read(files/"plan.json"))
    require(key in approved,"只能回看该轮已复核的入选票。")
    row=scan_record(n,key)
    label=approved[key]
    require(label["scan"]==sha(scan_path(n,key)) and label["pixel"]==key,"原始预测与复核记录不符。")
    im=image_for(row)
    raw=source_path(row).read_bytes()

    def score(pred):
        box=pred["lines"][0]["box"] if pred["lines"] else None
        iou=overlap(box,label["box"]) if box else 0
        outcome=("miss" if not box else "wrong_box" if iou<.5 else
                 "correct" if pred["amount"]==label["amount"] else "wrong_text")
        return dict(version=pred["version"],amount=pred["amount"],box=box,kind=outcome,iou=iou)

    pairs={}
    with exclusive("gpu"):
        import paddle
        paddle.set_device("gpu:0")
        for arm in ARMS:
            tag=name_for(n,arm)
            require(sha(RUN/tag/"sealed.json")==result["models"][tag]["seal"],"版本与训练记录不符。")
            # 训练前直接读取提交时的预测，训练后再用封存权重推理，不再写入队列。
            after=infer(runtime,sealed(tag)["entry"],im,raw)
            pairs[arm]=dict(included=key in choice["arms"][arm],before=score(row[arm]),after=score(after))
    return dict(code=row["code"],truth=label["amount"],box=label["box"],pairs=pairs)


@app.post("/api/recheck/{n}/{key}")
def compare(n:int,key:str):
    return serialize(recheck,n,key)


@app.get("/api/quality/{n}/{stage}")
def download_quality(n:int,stage:str):
    require(1<=n<=current() and stage in quality.CSV_NAMES,"找不到记录。")
    path=quality.root(n)/stage
    require(path.with_suffix(".json").is_file(),"该阶段尚未生成统计。")
    raw=path.with_suffix(".csv").read_bytes()
    from common import digest
    require(digest(raw)==read(path.with_suffix(".json"))["csv"],"统计记录有更新，请刷新。")
    return Response(content=raw,media_type="text/csv",headers={
        "Content-Disposition":f'attachment; filename="N{n}-{stage}.csv"'})


@app.get("/api/ledger/{n}")
def ledger(n:int):
    require(1<=n<=current(),"找不到这轮。")
    dest=RUN/f"n{n}"
    require((dest/"result.json").exists() and sha(dest/"ledger.csv")==read(dest/"result.json")["ledger"],
            "本轮还没有可以导出的结果。")
    return FileResponse(dest/"ledger.csv",filename=f"N{n}-validation.csv",media_type="text/csv")


@app.get("/api/receipts/{n}")
def receipts(n:int):
    view=dashboard.snapshot(n)
    buf=io.StringIO(newline="")
    sheet=csv.writer(buf)
    sheet.writerow(["轮次","票号","来源","主模型","读数","上报","更正金额","标注任务","复核金额","反馈组入选","随机组入选","图像指纹"])
    for item in view["rows"]:
        p=item["feedback"]
        sheet.writerow([n,item["code"],item["source"],p["version"],p["amount"],KINDS.get(item["kind"],"未核验"),
                        item["corrected"],item["task"],(item["approved"] or {}).get("amount",""),
                        int("feedback" in item["arms"]),int("random" in item["arms"]),item["key"]])
    return Response(content=buf.getvalue().encode("utf-8-sig"),media_type="text/csv",headers={
        "Content-Disposition":f'attachment; filename="N{n}-intake.csv"'})


if __name__=="__main__":
    import uvicorn
    parser=argparse.ArgumentParser()
    parser.add_argument("--open",action="store_true")
    OPEN=parser.parse_args().open
    uvicorn.run(app,host=HOST,port=PORT,access_log=False)

