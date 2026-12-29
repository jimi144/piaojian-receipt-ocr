"""记录送标前的人工判断和送标后的差异。选样时只使用前者。"""
from collections import Counter
import csv
import io

from common import ARMS, digest, encode, read, save, sha, store, require, validate_box, valid_amount
from intake import folder, preview, scan_record, scan_path

NAMES={"correct":"正确","miss":"漏检","wrong_box":"框错行","wrong_text":"数字读错"}
CSV_NAMES={"feedback":"核验记录","before":"送标前","review":"复核明细","sealed":"入训核对"}


def root(n):
    return folder(n)/"quality"


def counts(items):
    c=Counter(items)
    return {k:c[k] for k in NAMES}


def raw_prediction(pred):
    return dict(version=pred["version"],amount=pred["amount"],
                box=pred["lines"][0]["box"] if pred["lines"] else None,
                score=pred["lines"][0]["score"] if pred["lines"] else None)


def compare(pred,truth):
    """按模型实际返回的最高分框判定。轻微拖动也记录，但不一律算错行。"""
    from validate import overlap
    box=pred["box"]
    iou=overlap(box,truth["box"]) if box else 0
    exact=pred["amount"]==truth["amount"]
    kind="miss" if not box else "wrong_box" if iou<.5 else "correct" if exact else "wrong_text"
    return dict(kind=kind,correct=kind=="correct",iou=round(iou,6),
                box_changed=box!=truth["box"],amount_changed=not exact)


def csv_bytes(data):
    buf=io.StringIO(newline="")
    sheet=csv.writer(buf)
    sheet.writerow(["轮次","票号","原位置","原模型","模型金额","模型框 xyxy","检测分数","人工上报","上报更正金额",
                    "上报时间 UTC","反馈组入选","随机组入选","标注任务","预标注来源","预标金额","预标框 xyxy",
                    "标注状态","最终金额","最终框 xyxy","模型复核结论","模型框 IoU","上报与复核一致",
                    "预标注结论","预标框 IoU","改过框","改过金额","标注ID","像素指纹"])
    def yn(flag):
        return "" if flag is None else "是" if flag else "否"
    def coords(p):
        return " ".join(map(str,p.get("box") or []))
    for t in data["rows"]:
        p=t["model"]
        s=t.get("suggestion",{})
        final=t.get("manual",{})
        model=t.get("model_review",{})
        aid=t.get("suggestion_review",{})
        sheet.writerow([data["round"],t["code"],t["position"],p["version"],p["amount"],coords(p),
            p["score"],NAMES[t["reported"]],t["correction"],t["at"],
            *[yn(a in t["arms"] if t["arms"] is not None else None) for a in ARMS],
            t.get("task"),s.get("version"),s.get("amount"),coords(s),
            {"pending":"待提交","invalid":"需更正","ready":"已复核"}.get(t.get("state"),""),
            final.get("amount"),coords(final),NAMES.get(model.get("kind")),model.get("iou"),yn(t.get("agrees")),
            NAMES.get(aid.get("kind")),aid.get("iou"),yn(aid.get("box_changed")),
            yn(aid.get("amount_changed")),final.get("annotation"),t["pixel"]])
    return buf.getvalue().encode("utf-8-sig")


def write(n,stage,data):
    path=root(n)/stage
    mutable=stage in ("feedback","review")
    table=csv_bytes(data)
    store(path.with_suffix(".csv"),table,replace=mutable)
    return save(path.with_suffix(".json"),dict(data,csv=digest(table)),replace=mutable)


def capture(n,*,freeze=False):
    """送标前落盘。包含所有有效反馈，未核验与已替换的票不进准确率分母。"""
    plan=preview(n)
    base=folder(n)
    if freeze:
        require(plan["ready"] and (base/"selection.json").is_file(),"请先确认名单。")
    rows=[]
    for i,item in enumerate(plan["window"],1):
        key=item["pixel"]
        r=scan_record(n,key)
        f=read(base/"feedback"/(key+".json"))
        require(item["code"]==plan["slots"][i-1] if freeze else item["code"] in plan["slots"],
                "选样位置与票号不匹配。")
        rows.append(dict(code=item["code"],pixel=key,position=plan["slots"].index(item["code"])+1,
             scan=item["scan"],report=item["feedback"],at=f["at"],reported=f["kind"],correction=f["correction"],
             model=raw_prediction(r["feedback"]),control=raw_prediction(r["random"]),
             arms=[a for a in ARMS if key in plan["arms"][a]] if freeze else None))
    stats=dict(total=len(plan["slots"]),checked=len(rows),pending=len(plan["slots"])-len(rows),
               counts=counts(r["reported"] for r in rows),errors=plan["errors"])
    body=dict(schema=1,round=n,stats=stats,rows=rows,replacements=plan["replacements"])
    if freeze:
        body.update(selection=sha(base/"selection.json"),allocation=plan["allocation"],overlap=plan["overlap"])
    write(n,"before" if freeze else "feedback",body)
    return stats


def suggestion(n,row,prediction,origin,box,amount):
    """冻结实际发出的预标注。公开参考、人工更正和模型原始输出分开记。"""
    key=row["pixel"]
    data=dict(pixel=key,scan=sha(scan_path(n,key)),version=origin or "无预标注",
              box=box,amount=amount if valid_amount(amount) else "",
              result=(prediction or {}).get("result",[]))
    return save(root(n)/"sent"/(key+".json"),data)


def sent(n,key,link):
    path=root(n)/"sent"/(key+".json")
    require(sha(path)==link["suggestion_sha"],"预标注文件与任务记录不一致。")
    item=read(path)
    require(item["scan"]==link["scan"] and item["pixel"]==key,"预标注与票面不一致。")
    return item


def verify_remote(n,key,link,response):
    """只通过公开 API 核实平台保存的预测，不用人工修改后的内容倒推原建议。"""
    item=sent(n,key,link)
    preds=response.get("predictions") or []
    if item["result"]:
        require(any(p.get("model_version")==item["version"] and p.get("result")==item["result"]
                    for p in preds),"平台预标注与送标快照不一致。请检查任务。")
    else:
        require(not preds,"原任务无预标注，平台出现了其他预测。")


def build_review(n,records):
    base=folder(n)
    path=root(n)/"before.json"
    before=read(path)
    require(before["selection"]==sha(base/"selection.json") and
            before["csv"]==sha(root(n)/"before.csv"),"送标统计与已确认名单不一致。")
    require(set(records)=={r["pixel"] for r in before["rows"] if r["arms"]},"复核范围与入选名单不符。")
    reviewed=[]
    for r in before["rows"]:
        if not r["arms"]:
            continue
        key=r["pixel"]
        link=read(base/"tasks"/(key+".json"))
        aid=sent(n,key,link)
        rec=records[key]
        r.update(state=rec["state"],task=link["id"],project=link["project"],
                 suggestion={k:aid[k] for k in ("version","amount","box")},suggestion_sha=link["suggestion_sha"])
        if rec["state"]!="ready":
            r["reason"]=rec.get("reason","")
            continue
        label=rec["label"]
        require(label["task"]==link["id"] and label["project"]==link["project"] and
                label["scan"]==r["scan"]==link["scan"] and label["pixel"]==key,"复核任务与票面不一致。")
        model=compare(r["model"],label)
        r.update(manual=label,model_review=model,control_review=compare(r["control"],label),
                 suggestion_review=compare(aid,label),agrees=r["reported"]==model["kind"])
        reviewed.append(r)
    stats=dict(before["stats"],selected=len(records),reviewed=len(reviewed),
               invalid=sum(v["state"]=="invalid" for v in records.values()),
               model=counts(r["model_review"]["kind"] for r in reviewed),
               suggestion=counts(r["suggestion_review"]["kind"] for r in reviewed),
               disagreements=sum(not r["agrees"] for r in reviewed),
               changed_boxes=sum(r["suggestion_review"]["box_changed"] for r in reviewed),
               changed_amounts=sum(r["suggestion_review"]["amount_changed"] for r in reviewed))
    return dict(schema=1,round=n,before=sha(path),stats=stats,rows=before["rows"])


def sync_review(n,records):
    data=build_review(n,records)
    version=write(n,"review",data)
    # 保留每个不同的同步版本。重复同步同样的结果只存一次。
    store(root(n)/"history"/(version+".json"),(root(n)/"review.json").read_bytes())
    return version


def seal(n,approved):
    require(set(approved)==set(preview(n)["members"]),"复核未完成，不能入训。")
    data=build_review(n,{key:dict(state="ready",label=v) for key,v in approved.items()})
    expected=dict(data,csv=digest(csv_bytes(data)))
    require(read(root(n)/"review.json")==expected and sha(root(n)/"review.csv")==expected["csv"],
            "复核统计与本轮最终标注不一致，请重新同步。")
    return write(n,"sealed",data)


def verified(n,record):
    path=root(n)/"sealed.json"
    require(record["quality"]==sha(path),"入训核对记录发生变化。")
    data=read(path)
    require(data["csv"]==sha(path.with_suffix(".csv")) and data["before"]==sha(root(n)/"before.json")
            and {r["pixel"]:r["manual"] for r in data["rows"] if r["arms"]}==record["labels"],
            "入训核对表与正式标注存在差异。")
    return data

