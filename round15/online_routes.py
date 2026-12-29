"""在线识别与发布管理 API。仅通过同源本机工作台操作。"""
import os
import subprocess

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from common import ROOT, OCR, SANDBOX, exclusive, require
from local_routes import body
import dashboard
import labels
import local_runtime
import local_train
from model_runtime import runtime
import online_models as models
import online_deploy as deploy
import online_service as service

router = APIRouter()


@router.get("/online")
def page():
    return FileResponse(ROOT/"online.html")


@router.get("/online.css")
def style():
    return FileResponse(ROOT/"online.css",media_type="text/css")


@router.get("/online.js")
def script():
    return FileResponse(ROOT/"online.js",media_type="text/javascript")


@router.get("/api/online/state")
def state():
    return dict(deploy.catalog(),pending=service.queue_stats(),studio=labels.HOST,sandbox=bool(SANDBOX))


@router.get("/api/online/pending")
def pending():
    return service.queue_stats()


@router.get("/api/online/comparison.csv")
def summary():
    from online_summary import summary as make_csv
    return Response(make_csv(), media_type="text/csv", headers={
        "Content-Disposition": 'attachment; filename="receipt-versions.csv"'})


@router.get("/api/online/benchmark/{tag}/{kind}")
def benchmark(tag:str,kind:str):
    files = {"csv":"comparison.csv","json":"report.json"}
    require(kind in files, "未知的实测文件格式。")
    models.proof(tag)
    return FileResponse(models.package(tag)/files[kind], filename=f"benchmark-{tag}.{kind}",
                        media_type="text/csv" if kind=="csv" else "application/json")


@router.post("/api/online/recognize")
async def recognize(request:Request):
    raw = await request.app.state.read_image(request)
    return await run_in_threadpool(service.recognize,raw,request.headers.get("X-Ticket-Name","")[:1000])


@router.post("/api/online/demo/{code}")
def example(code:str):
    return service.recognize(None,"",code)


@router.post("/api/online/feedback")
async def feedback(request:Request):
    return await run_in_threadpool(service.feedback,await body(request))


@router.post("/api/online/sync")
async def sync(request:Request):
    return await run_in_threadpool(service.sync,await body(request))


def publish(payload, rollback):
    with exclusive("control"):
        event=deploy.change(payload.get("expected"),payload.get("tag"),payload.get("share",100),rollback)
        return deploy.public(event,models.titles())


@router.post("/api/online/deploy")
async def release(request:Request):
    return await run_in_threadpool(publish,await body(request),False)


@router.post("/api/online/rollback")
async def rollback(request:Request):
    return await run_in_threadpool(publish,await body(request),True)


def certify(tag):
    # 自选训练结果不能拿任意分区上的准确率上线。独立进程只读固定开发验证图，兼容两套 GPU 环境。
    name = models.base(tag)
    require(name in models.titles(), "没有找到对应的训练记录。")
    if not models.package(name).exists():
        with exclusive("control"):
            require(not dashboard.in_use() and not local_train.active(),"显卡正在使用，请稍后再验收。")
            runtime.stop()
            runtime.reader=runtime.loaded=None
            local_runtime.release()
            models.PACKAGES.mkdir(parents=True,exist_ok=True)
            try:
                with (models.ONLINE/"check.log").open("ab") as log:
                    proc=subprocess.run([OCR,"-B","-u",ROOT/"online_bench.py",name], cwd=ROOT,
                            env=dict(os.environ,PYTHONUTF8="1",PYTHONIOENCODING="utf-8"),
                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=600,
                            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            except subprocess.TimeoutExpired:
                raise RuntimeError("验收超时，未改变当前部署。") from None
            require(proc.returncode==0, "验收失败，未改变线上版本。请查看本机 online/check.log。")
    return models.compare(name)


@router.post("/api/online/validate/{tag}")
def qualify(tag:str):
    return certify(tag)

