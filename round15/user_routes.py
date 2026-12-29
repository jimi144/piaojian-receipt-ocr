"""用户测试 API。复用工作台的同源校验和上传限制，共享显卡，不改动原实验。"""
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from common import ROOT, SANDBOX, exclusive, require
import labels
import online_models as om
from local_routes import body
import local_train as lt
import user_trials as ut
import user_review as review
import user_dataset as dataset

router = APIRouter()


@router.get("/user-test")
def page():
    return FileResponse(ROOT/"user_test.html")


@router.get("/user-test.js")
def script():
    return FileResponse(ROOT/"user_test.js", media_type="text/javascript")


@router.get("/user-test.css")
def style():
    return FileResponse(ROOT/"user_test.css", media_type="text/css")


@router.get("/user-prelabel.js")
def prelabel_script():
    return FileResponse(ROOT/"user_prelabel.js", media_type="text/javascript")


@router.get("/user-prelabel.css")
def prelabel_style():
    return FileResponse(ROOT/"user_prelabel.css", media_type="text/css")


@router.get("/api/user-test")
def models():
    return dict(choices=om.choices(), studio=labels.HOST, sandbox=bool(SANDBOX))


@router.get("/api/user-test/{tag}")
def results(tag: str):
    info = ut.listing(tag)
    children = [j for j in lt.history() if j["config"]["parent"] == om.base(tag)]
    for output in info["outputs"]:
        runs = [j for j in children if j["dataset"] == output["id"]]
        output["jobs"] = [dict(id=j["id"], status=j["status"], returned=j["returned"], train=j["train"])
                          for j in runs]
    return info


@router.get("/api/user-test/{tag}/photo/{key}")
def photo(tag: str, key: str):
    return FileResponse(ut.photo(ut.ticket(ut.area(tag), key)), media_type="image/png")


@router.get("/api/user-test/{tag}/records.csv")
def records(tag: str):
    csv = ut.export_csv(tag)
    return Response(csv, media_type="text/csv", headers={
        "Content-Disposition":f'attachment; filename="user-test-{tag}.csv"'})


def recognize(tag, raw, name):
    # 与原有训练、检测共用控制锁，确保训练启动和释放显存时没有读写冲突。
    with exclusive("control"), exclusive("user-test"):
        return ut.recognize(tag, raw, name)


@router.post("/api/user-test/{tag}/scan")
async def scan(tag: str, request: Request):
    raw = await request.app.state.read_image(request)
    return await run_in_threadpool(recognize, tag, raw, request.headers.get("X-Ticket-Name", "")[:1000])


def operation(tag, action, payload):
    if action == "prelabel":
        with exclusive("control"), exclusive("user-test"):
            return ut.prelabel(tag, payload.get("key"), payload.get("model"))
    with exclusive("user-test"):
        if action == "choose-prelabel":
            return ut.choose_prelabel(tag, payload.get("model"), payload.get("items"))
        if action == "feedback":
            kind = payload.get("kind")
            require(isinstance(kind, str), "请选择核验结果。")
            return ut.report(tag, payload.get("key"), kind, payload.get("correction", ""),
                             payload.get("revision"))
        if action == "report-error":
            from online_service import one_click
            require(payload.get("kind") in ("miss","wrong_box","wrong_text"), "请先选择错误类型。")
            return one_click(tag,payload)
        if action == "send":
            return review.send(tag, payload.get("items"))
        if action == "sync":
            return review.sync(tag, payload.get("keys"))
        if action == "dataset":
            with exclusive("local-import"):
                return dataset.build(tag, payload.get("items"), payload.get("include_train"))
        raise ValueError("未识别的试用操作。")


@router.post("/api/user-test/{tag}/{action}")
async def update(tag: str, action: str, request: Request):
    payload = await body(request, 256*1024)
    return await run_in_threadpool(operation, tag, action, payload)

