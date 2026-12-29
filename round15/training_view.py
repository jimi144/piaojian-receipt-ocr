"""只读训练面板。进度来自训练器写出的文件，不根据耗时猜测百分比。"""
import csv
from datetime import datetime
import io
import math
import re
import time

from common import ARMS, MODELS, ROOT, RUN, name_for, read


def optional(path):
    try:
        return read(path)
    except (OSError, ValueError):
        return {}


def revision(path):
    """进程启动前的文件标记，用于排除重试时残留的旧进度。"""
    try:
        s = path.stat()
        return s.st_mtime_ns, s.st_ino
    except OSError:
        return None


def modified(path):
    rev = revision(path)
    return rev[0]/1e9 if rev else 0


def started(directory, fallback):
    try:
        info = (directory/"job.log").stat()
        return getattr(info, "st_birthtime", info.st_ctime)
    except OSError:
        return fallback


def parse_time(value):
    try:
        return datetime.fromisoformat(value.replace("Z","+00:00")).timestamp()
    except (ValueError, TypeError, AttributeError):
        return 0


def curve(path, epochs, ocr=False):
    """只展示完整的 epoch。写到一半的最后一行留给下次刷新。"""
    try:
        raw = path.read_bytes()
        raw = raw[:raw.rfind(b"\n")+1].decode("utf-8-sig")
    except (OSError, UnicodeError):
        return []
    points = {}
    try:
        for r in csv.DictReader(io.StringIO(raw)):
            try:
                e = int(r["epoch"])
                loss = float(r["train_loss" if ocr else "train/box_loss"])
                ap = None if ocr else float(r["metrics/mAP50(B)"])
                if not (int(not ocr) <= e <= epochs and math.isfinite(loss)):
                    continue
                if ap is not None and not 0 <= ap <= 1:
                    continue
                points[e] = dict(epoch=e,loss=loss,ap=ap)
            except (KeyError,ValueError,TypeError,OverflowError):
                continue
    except csv.Error:
        pass
    return [points[e] for e in sorted(points)]


def read_log(path):
    # YOLO 用回车刷新批次。只解读固定格式的数字和显卡名，不把任意日志发往前端。
    try:
        with path.open("rb") as f:
            f.seek(max(0,f.seek(0,2)-196608))
            return f.read().decode("utf8",errors="replace")
    except OSError:
        return ""


def batch_info(log, model, updated, epochs):
    matches = list(re.finditer(r"(?m)^(\d{4}-\d\d-\d\dT\S+Z) detector\.py "+re.escape(model)+r"\s*$",log))
    if not matches or parse_time(matches[-1][1]) < updated-1:
        return None
    tail=log[matches[-1].end():]
    # 同一文件含两组输出，切换任务后不能把下一个任务的批次算进来。
    tail=re.split(r"(?m)^\d{4}-\d\d-\d\dT\S+Z \w+\.py ",tail,maxsplit=1)[0]
    lines = re.finditer(r"(\d+)/(\d+)\s+[\d.]+G\s+[^\r\n]*?:\s*\d+%[^\r\n]*?(\d+)/(\d+)(?=\s|$)",tail)
    last=None
    for m in lines:
        e,limit,b,total = map(int,m.groups())
        if limit==epochs and 1<=e<=limit and 0<=b<=total and total>0:
            last=dict(epoch=e,batch=b,total=total)
    return last


def resolve(n, *, launch, alive, occupied):
    """Windows 的虚拟环境启动器和实际执行 train.py 的 Python 是两个 PID。

    只在当前启动尚未写出新的 progress.json 时显示准备状态。训练在网页重启后
    可能仍持有 GPU 锁，因此原进程句柄不是继续显示进度的必要条件。
    """
    base=RUN/f"n{n}"
    path=base/"progress.json"
    record=optional(path)
    if (base/"result.json").is_file():
        return dict(status="done",label="两组训练和验证已完成",step="done",
                    updated=record.get("updated") if record.get("step")=="done" else None)
    if launch and launch["n"]==n and (not record or revision(path)==launch["previous"]):
        if alive:
            return dict(status="running",step="prepare",label="启动训练进程")
        if not occupied():
            return dict(status="failed",step="prepare",label="训练启动中断",
                        message="训练启动后没有写入新进度，请检查本轮 job.log 后重试。")
    if not record:
        return {}
    if record.get("round")!=n or record.get("status") not in ("running","failed","done"):
        return dict(status="failed",step="prepare",message="训练轮次与当前进度不匹配。")
    if record.get("status")=="done":
        return dict(status="failed",step="finish",message="未找到本轮结果文件，请检查本轮记录。")
    if record.get("status")=="running" and not alive and not occupied():
        record.update(status="failed",message="上次训练中断，可以从已封存步骤重试。")
    return record


def status(n, *, launch=None, alive=False, occupied=lambda:False, now=None):
    state=resolve(n,launch=launch,alive=alive,occupied=occupied)
    if not state:
        return {}
    now=time.time() if now is None else now
    base=RUN/f"n{n}"
    plan=optional(base/"plan.json")
    det_total=(plan.get("detector") or read(ROOT/"configs/det-tune.json"))["epochs"]
    ocr_total=(plan.get("ocr") or read(ROOT/"configs/ocr-tune.json"))["epochs"]
    active=state.get("model")
    step=state.get("step")
    running=state["status"]=="running"
    changed=parse_time(state.get("updated"))
    stop=modified(base/"result.json") or changed or modified(base/"progress.json")
    current_launch=launch if launch and launch["n"]==n else {}
    start=started(base,current_launch.get("at",stop or now))
    log=read_log(base/"training.log")
    devices=re.findall(r"(?m)^Starting n\d+-(?:feedback|random) from \S+ ([^\r\n]{1,110})",log)
    gpu=devices[-1] if devices else ""
    arms={}
    recent=[changed,modified(base/"training.log"),modified(base/"result.json")]
    for arm in ARMS:
        tag=name_for(n,arm)
        target=MODELS/tag
        meta=optional(target/"metadata.json")
        if meta:
            gpu=meta.get("hardware") or gpu
        finished=(RUN/tag/"sealed.json").is_file()
        focus=tag==active and step in ("detector","recognizer")
        detector_csv=target/"results.csv"
        if not meta and focus and step=="detector":
            # 中断重跑可能创建 detector2。新一次尚未落笔时不要显示上次曲线。
            files=[p for p in (RUN/tag).glob("detector*/results.csv") if modified(p)>=changed]
            if files:
                detector_csv=max(files,key=modified)
        ocr_csv=target/"ocr/results.csv"
        det=curve(detector_csv,det_total)
        rec=curve(ocr_csv,ocr_total,True)
        recent.extend((modified(detector_csv),modified(ocr_csv)))
        batch=None
        if focus and step=="detector" and running and not meta:
            batch=batch_info(log,tag,changed,det_total)
        arms[arm]=dict(tag=tag,parent=name_for(n-1,arm),detector=det,recognizer=rec,
                       det_epoch=det_total if meta else (det[-1]["epoch"] if det else 0),
                       ocr_epoch=ocr_total if finished else (rec[-1]["epoch"] if rec else 0),
                       det_done=bool(meta),sealed=finished,batch=batch)
        if focus and step=="detector":
            state["epoch"]=arms[arm]["det_epoch"]
    # 验证父子版本，首轮的两个父模型同为 V0，后续各组有独立的父模型。
    tags={name_for(j,a) for j in (n-1,n) for a in ARMS}
    complete=(base/"evaluation.json").is_file()
    tested=set()
    if step=="infer" and not complete:
        tail=log.rsplit("validate.py infer "+str(n),1)
        if len(tail)>1:
            tested=set(re.findall(r"(?m)^val (\S+) mAP50 ",tail[-1])) & tags
    state["monitor"]=dict(
        arms=arms,device=gpu,det_total=det_total,ocr_total=ocr_total,
        started=int(start),elapsed=max(0,int((now if running else stop)-start)),
        last=int(max(recent) or start),ap_done=(base/"ap.json").is_file(),
        evaluated=len(tags) if complete else len(tested),eval_total=len(tags),eval_done=complete,
    )
    return state
