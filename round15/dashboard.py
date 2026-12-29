"""工作台的只读轮次视图和训练进度。前端始终读取落地记录，重启后不丢任务。"""
from collections import Counter
import training_view
import os
import subprocess
import time

from common import (ROOT, RUN, WORK, SEED, RESERVE, MODELS, DET, OCR, ARMS, SANDBOX, read, save, stamp,
                    sha, digest, encode, exclusive, require, name_for, sealed)
from intake import (KINDS, folder, current, preview, scan_record, candidates, policy, identities, scan_path)
import labels


process=None
launch=None


def read_if(path,default=None):
    return read(path) if path.is_file() else default


def active_process():
    return bool(process is not None and process.poll() is None)


def in_use():
    if active_process():
        return True
    try:
        with exclusive("gpu"):
            return False
    except RuntimeError:
        return True


def progress(n):
    s=training_view.status(n,launch=launch,alive=active_process(),occupied=in_use)
    if not SANDBOX and s.get("status")=="done" and active_process() and launch and launch["n"]==n:
        s.update(status="running",step="extra15",label="正在复评固定的 15 张扩展验证票")
    return s


def supplemental():
    if SANDBOX:
        return []
    try:
        from finish_extra15 import summary as extra_summary
        return extra_summary()
    except (OSError,ValueError,KeyError):
        return []


def review_set(n,plan):
    # 回看只读冻结的标注，拒绝以事后编辑的任务或其他轮次替代原始样本。
    base=folder(n)
    require(plan["labels"]==sha(base/"labels.json") and
            plan["selection"]==sha(base/"selection.json"),"复核清单或标注发生变化。")
    labels_at_training=read(base/"labels.json")
    selection=read(base/"selection.json")
    require(labels_at_training["selection"]==plan["selection"] and
            labels_at_training["round"]==selection["round"]==plan["round"]==n and
            set(labels_at_training["labels"])==set(selection["members"]),"样本与训练轮次不符。")
    return labels_at_training["labels"],selection


def summary(n):
    files=RUN/f"n{n}"
    if not (files/"result.json").is_file():
        return None
    result=read(files/"result.json")
    require(result["evaluation"]==sha(files/"evaluation.json") and
            result["plan"]==sha(files/"plan.json"),"历史记录校验未通过。")
    evaluation=read(files/"evaluation.json")
    plan=read(files/"plan.json")
    out={key:{k:v for k,v in row.items() if k!="predictions"}
         for key,row in evaluation["models"].items()}
    for key,r in result["models"].items():
        out[key].update(counts=r["counts"],dataset=r["dataset"])
    approved,choice=review_set(n,plan)
    review=[dict(key=r["pixel"],code=r["code"],kind=r["kind"],source=r["source"],
                 truth=approved[r["pixel"]]["amount"],
                 arms=[a for a in ARMS if r["pixel"] in choice["arms"][a]])
            for r in choice["window"] if r["pixel"] in approved]
    review.sort(key=lambda r:(r["kind"]=="correct",r["code"]))
    picked={a:dict(Counter(r["kind"] for r in review if a in r["arms"])) for a in ARMS}
    return dict(n=n,models=out,overlap=plan["overlap"],quota=plan["quota"],review=review,
                picked=picked,window=len(choice["window"]),errors=choice["errors"],
                sandbox=result["sandbox"],gpu=evaluation["device"],code=plan["git"])


def trial_tags():
    n=current()
    last=n if (RUN/f"n{n}/result.json").is_file() else n-1
    return ["v0"]+[name_for(i,a) for i in range(1,last+1) for a in ARMS]


def one(row, *, meta=None):
    n,key=row["round"],row["pixel"]
    base=folder(n)
    record=read_if(base/"feedback"/(key+".json"),{})
    task=read_if(base/"tasks"/(key+".json"))
    if meta is None:
        meta=read_if(base/"sync.json",{}).get("records",{})
    review=meta.get(key,{})
    detail=dict(key=key,round=n,source=row["source"],code=row["code"],at=row["at"],
        width=row["width"],height=row["height"],feedback=row["feedback"],random=row["random"],
        kind=record.get("kind",""),corrected=record.get("correction",""),reason=review.get("reason",""),
        status=review.get("state","pending" if task else "none"),approved=review.get("label"),
        task=task["id"] if task else None,prelabel=task.get("prelabel") if task else None,
        link=(f'{labels.HOST}/projects/{task["project"]}/data?task={task["id"]}' if task else None))
    # 公开金额只会在用户反馈以后显示，不能用它代替首轮反馈或人工标注。
    if task and record and row["source"]=="wildreceipt":
        detail["reference"]=identities()[1][key]["amount"]
    return detail


def snapshot(n=None):
    today=current()
    if n is None:
        n=today
    require(type(n)==int and 1<=n<=today,"找不到该轮。")
    base=folder(n)
    plan=preview(n)
    locked=(base/"selection.json").is_file()
    pending_meta=read_if(base/"sync.json",{})
    items=[one(read(f),meta=pending_meta.get("records",{})) for f in sorted((base/"scans").glob("*.json"))]
    for item in items:
        item["position"]=plan["slots"].index(item["code"])+1 if item["code"] in plan["slots"] else None
    items.sort(key=lambda r:r["position"] or 999)
    usage=Counter(r["source"] for r in plan["window"])
    for r in items:
        r["arms"]=[a for a in ARMS if r["key"] in plan["arms"][a]] if locked else []
    seen={s["key"] for s in items}
    bank=[r["id"] for r in candidates(n) if r["pixel"] not in seen]
    audit=None
    if locked and pending_meta.get("quality"):
        path=base/"quality/review.json"
        if path.is_file() and sha(path)==pending_meta["quality"]:
            report=read(path)
            audit=report["stats"]
            details={t["pixel"]:t for t in report["rows"] if "manual" in t}
            for r in items:
                if r["key"] in details:
                    detail=details[r["key"]]
                    r["review"]={k:detail[k] for k in ("model_review","suggestion_review","suggestion","agrees")}
    selected=[r for r in items if r["arms"]]
    tasks=selected if locked else []
    status=progress(n)
    meta=read_if(base/"project.json",{})
    history=[summary(i) for i in range(1,today+1) if (RUN/f"n{i}/result.json").is_file()]
    cfg=policy()
    choices=[next(t["code"] for t in items if t["key"]==pid) for pid in plan["members"]]
    return dict(round=n,current=today,locked=locked,readonly=n<today,training=status,rows=items,
        training_size=cfg["initial_train"]+cfg["budget"]*(n-1),val=cfg["validation"],
        detector=read(ROOT/"configs/det-tune.json")["epochs"],ocr=read(ROOT/"configs/ocr-tune.json")["epochs"],
        source=dict(usage),bank=bank,reserve_total=cfg["window_size"],budget=cfg["budget"],
        rounds=cfg["rounds"],target=cfg["target_errors"],counts=plan["counts"],allocation=plan["allocation"],
        replacements=plan["replacements"],spares=cfg["spare_per_round"]-len(plan["replacements"]),
        scans=len(items),count=len(plan["window"]),errors=plan["errors"],quota=plan["quota"],
        needed=len(tasks),complete=sum(r["status"]=="ready" for r in tasks),overlap=plan["overlap"],
        ready=plan["ready"],selection=choices,token=digest(encode(plan)),sync_at=pending_meta.get("at"),
        parents={a:name_for(n-1,a) for a in ARMS},history=history,tags=trial_tags(),sandbox=bool(SANDBOX),
        studio=labels.HOST,project=(f'{labels.HOST}/projects/{meta["id"]}/data' if meta else None),
        quality=audit,quality_saved=(base/"quality/feedback.json").exists(),
        before_saved=(base/"quality/before.json").exists(),
        extra15=supplemental(),sealed=(base/"labels.json").is_file())


def start(n):
    global process,launch
    view=snapshot(n)
    require(n==current() and view["locked"],"请先确认本轮名单。")
    require(not in_use() and not (RUN/f"n{n}/result.json").exists(),"本轮已启动或已完成。")
    require(view["complete"]==view["needed"]>0,"请先在标注平台提交选中的票，再同步全部有效标注。")
    dest=RUN/f"n{n}"
    dest.mkdir(exist_ok=True,parents=True)
    from model_runtime import runtime
    runtime.stop()
    runtime.reader=None
    runtime.loaded=None
    # 启动器会再生成一个 Python 子进程。用新进度文件识别本次尝试。
    attempt=dict(n=n,previous=training_view.revision(dest/"progress.json"),at=time.time())
    with (dest/"job.log").open("ab") as log:
        runner="train.py" if SANDBOX else "finish_extra15.py"
        process=subprocess.Popen([DET,"-B","-u",ROOT/runner,str(n)],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,PYTHONUTF8="1",PYTHONIOENCODING="utf-8"),
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    launch=attempt
    return process.pid

