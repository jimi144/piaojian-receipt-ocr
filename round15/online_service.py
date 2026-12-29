"""在线识别、快照与单张送标。上报绑定当时的部署，切换版本后仍能回到原任务。"""
import re
import secrets

from common import (RESERVE, WORK, digest, encode, exclusive, picture, pixel, read,
                    require, save, sha, stamp)
import intake
import labels
import online_deploy as deploy
import online_models as om
import user_review as review
import user_trials as trial

REQUESTS = om.ONLINE/"requests"


def queue_stats():
    # 不向标注服务轮询整库。每次新任务、重试、同步后，直接从本地确认结果重新统计。
    counts = dict(pending=0, waiting=0, retry=0, invalid=0, ready=0)
    groups = {}
    for scan in trial.HOME.glob("*/receipts/*/scan.json"):
        root = scan.parent
        tag = root.parent.parent.name
        if not om.TAG.fullmatch(tag):
            continue
        if (root/"review.json").exists():
            state = read(root/"review.json")["state"]
            key = state if state in ("ready", "invalid") else "waiting"
        elif (root/"task.json").exists():
            key = "waiting"
        elif (root/"requested.json").exists() or (root/"submission.json").exists():
            key = "retry"
        else:
            continue
        counts[key] += 1
        if key != "ready":
            counts["pending"] += 1
            groups[tag] = groups.get(tag, 0)+1
    return dict(counts, by_model=groups)


def demo_raw(code):
    # 只用没有参加 N1–N3 的备用公开票。仍须经过新票排重和开发、测试分区过滤。
    require(isinstance(code,str) and re.fullmatch(r"N[123]-B0[123]",code), "演示小票不存在。")
    row = next((r for r in intake.identities()[1].values()
                if r["id"] == code and r["position"] > 30), None)
    require(row, "没有对应的公开备用票。")
    raw = (RESERVE/"images"/(code+".jpg")).read_bytes()
    require(digest(raw)==row["sha256"] and pixel(picture(raw))==row["pixel"],"演示票内容已变化。")
    return raw


def recognize(raw, filename, demo=None):
    with exclusive("control"), exclusive("user-test"):
        if demo is not None:
            raw = demo_raw(demo)
            filename = "公开演示 "+demo+".jpg"
        im = picture(raw)
        key = pixel(im)
        event = deploy.records()[-1]
        slot = deploy.route(event,key)
        branch = "primary" if slot == event["primary"] else "fallback"
        tag = slot["tag"]
        data = trial.recognize(tag,raw,filename,deployment=event["id"],image=im,sample_key=key)
        row = data["row"]
        path = trial.ticket(trial.area(tag), key)
        require(row["prediction"]["version"] == slot["version"], "识别结果与部署版本不符。")
        # 一个模型对一张票的原始预测只存一份，每次线上访问另留不可变的部署引用。
        request_id = secrets.token_hex(16)
        request = dict(id=request_id, at=stamp(), tag=tag, key=key, version=slot["version"],
                       deployment=event["id"], share=event["share"], branch=branch,
                       event=digest(encode(event)), scan=sha(path/"scan.json"),
                       source="wildreceipt_demo" if demo else "upload", demo=demo, duplicate=data["duplicate"])
        save(REQUESTS/(request_id+".json"), request)
        return dict(request=request, row=row, title=om.title(tag), pending=queue_stats(),
                    project=read(path/"task.json")["project"] if row["task"] else None)


def lookup(request_id):
    require(isinstance(request_id,str) and re.fullmatch("[0-9a-f]{32}",request_id), "缺少原识别编号。")
    file = REQUESTS/(request_id+".json")
    require(file.resolve().is_relative_to(WORK.resolve()) and file.is_file(), "找不到原识别记录。")
    request = read(file)
    path = trial.ticket(trial.area(request["tag"]),request["key"])
    events = deploy.records()
    require(request["id"] == request_id and request["scan"] == sha(path/"scan.json")
            and 0 <= request["deployment"] < len(events), "原预测与部署引用不一致。")
    event = events[request["deployment"]]
    require(digest(encode(event)) == request["event"] and
            event[request["branch"]]["version"] == request["version"] ==
            trial.scan_record(path)["prediction"]["version"], "识别记录的版本已变化。")
    return request


def one_click(tag, payload, *, origin=None):
    """调用方持有 user-test 锁。先写本地送标意图，再访问外部 API，失败可从原图重试。"""
    kind = payload.get("kind")
    require(isinstance(kind,str), "请选择核验结果。")
    key = payload.get("key")
    # origin 只来自服务端落盘的请求。导出的核验表和训练清单可直接定位当时的部署。
    route = {k:origin.get(k) for k in ("id","deployment","event","branch","source","demo","version")} if origin else None
    row = trial.report(tag,key,kind,payload.get("correction",""),payload.get("revision"),online=route)
    path = trial.ticket(trial.area(tag),key)
    warning = ""
    if kind != "correct" and not row["task"]:
        intent = path/"requested.json"
        if not intent.is_file():
            save(intent, dict(at=stamp(), request=origin["id"] if origin else None, feedback=sha(path/"feedback.json"),
                              scan=sha(path/"scan.json"), kind=kind))
        require(read(intent)["feedback"] == sha(path/"feedback.json"), "送标请求与原反馈不一致。")
        try:
            review.send(tag, [dict(key=key,revision=row["revision"])])
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            reason = str(exc) if isinstance(exc,(RuntimeError,ValueError)) else "未收到标注平台的有效确认。"
            warning = "反馈已保存，尚未确认生成标注任务。"+reason[:150]
    fresh = trial.view(path)
    project = read(path/"task.json")["project"] if fresh["task"] else None
    return dict(row=fresh,project=project,warning=warning,pending=queue_stats())


def feedback(payload):
    with exclusive("user-test"):
        origin = lookup(payload.get("request"))
        # 只信任识别服务生成的票号和模型标识，不接受请求改绑到别的部署。
        return one_click(origin["tag"], dict(payload,key=origin["key"]), origin=origin)


def sync(payload):
    with exclusive("user-test"):
        origin = lookup(payload.get("request"))
        tag, key = origin["tag"], origin["key"]
        review.sync(tag,[key])
        path = trial.ticket(trial.area(tag),key)
        return dict(row=trial.view(path),project=read(path/"task.json")["project"],pending=queue_stats())

