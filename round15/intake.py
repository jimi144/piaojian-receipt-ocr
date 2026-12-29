"""按轮次保存新票、当时的预测和反馈。用同来源的候选做两组等额选样。"""
from collections import Counter
from functools import lru_cache
import random
import re
import time

from PIL import Image

from common import (BASE, SEED, RESERVE, WORK, RUN, SANDBOX, ARMS, CONFIG, sha, pixel, png, picture,
                    digest, read, save, encode, require, store, valid_amount, name_for, sealed, stamp)

BLOCK = "d150696feef3713d9d0d1af815cf3e1772c730639ccfad507d65c4f5da6b256f"
RESERVE_ID = "582d49d2021f7a26a29d43bcd8829eb0f63b868dcf69d4cbc7b89a91cbeff050"
TEST_ID = "cc91ea7274272ed06df0abe1e5f288a4b4204b38dc53300c870a6680c5bb545f"
POLICY = "3115c12003307e7a2be705b77f4be5a4c2733a3627a36bc5828a6994c614c640"
PLAN = CONFIG.with_name("rounds.json")
PLAN_ID = "dd1752d4479401f2f1bf4da7c2c90a771c066495d352069618237f869b442641"
KINDS = {"miss":"未检出", "wrong_box":"框错行", "wrong_text":"数字读错", "correct":"确认正确",
         "skip":"已替换"}
HOME=WORK/"rounds"


def policy():
    require(sha(CONFIG)==POLICY, "选样配置已变化，不能继续原对照。")
    return read(CONFIG)


def drawing(n):
    cfg=policy()
    require(type(n)==int and 1<=n<=cfg["rounds"],"本次实验只含 N1、N2、N3。")
    require(sha(PLAN)==PLAN_ID,"原始抽签记录已变化。")
    plan=read(PLAN)
    require(plan["config"]==POLICY and plan["manifest"]==RESERVE_ID,"抽签与候选不匹配。")
    row=plan["rounds"][n-1]
    slots=sorted(random.Random(cfg["selection_seed"]+n).sample(range(1,cfg["window_size"]+1),cfg["budget"]))
    require(row["round"]==n and row["seed"]==cfg["selection_seed"]+n and
            row["random_slots"]==slots and row["random_ids"]==[row["candidates"][i-1] for i in slots],
            "随机组与原始抽签记录不一致。")
    return row


@lru_cache
def identities():
    blocked=SEED/"blocked.json"
    refs=RESERVE/"manifest.json"
    fixtures=BASE/"fixtures/manifest.json"
    require(sha(blocked)==BLOCK and sha(refs)==RESERVE_ID and sha(fixtures)==TEST_ID,
            "来源或排除清单变动，已暂停收集。")
    old=read(blocked)
    bank={r["pixel"]:r for r in read(refs)}
    for r in read(fixtures):
        old[r["pixel"]]=r["sha256"]
    cfg=policy()
    codes=[]
    for n in range(1,cfg["rounds"]+1):
        pool=drawing(n)
        sequence=pool["candidates"]+pool["backup"]
        actual=sorted((v for v in bank.values() if v["round"]==n),key=lambda r:r["position"])
        require(len(pool["candidates"])==cfg["window_size"] and len(pool["backup"])==cfg["spare_per_round"]
                and [r["id"] for r in actual]==sequence,"候选与预定次序不一致。")
        codes.extend(sequence)
    require(len(bank)==len(set(codes))==len(codes)==cfg["reserve_count"] and not old.keys() & bank.keys()
            and not set(old.values()) & {v["sha256"] for v in bank.values()},"候选与排除清单有交叉。")
    return old,bank


def folder(number):
    require(type(number)==int and 0<number<=3,"无效轮次")
    return HOME/f"n{number}"


def current():
    n=1
    while (folder(n)/"advance.json").is_file():
        end=read(folder(n)/"advance.json")
        require(end["result"]==sha(RUN/f"n{n}/result.json"),"上一轮的完成记录不匹配")
        n+=1
    return n


def writable(n):
    require(n==current(),"此页轮次已变化，请刷新。")
    require(not (folder(n)/"selection.json").exists(), "已确认本轮名单，不能再添加票。")


def scan_path(n,pid):
    require(isinstance(pid,str) and bool(re.fullmatch("[0-9a-f]{64}",pid)),"票号无效")
    return folder(n)/"scans"/(pid+".json")


def scan_record(n,pid):
    path=scan_path(n,pid)
    require(path.is_file(), "找不到这张小票。")
    row=read(path)
    require(row["pixel"]==pid and row["round"]==n, "识别记录错位")
    return row


def source_path(row):
    pid=row["pixel"]
    scan_path(row["round"], pid)
    if row["source"]=="wildreceipt":
        item=identities()[1][pid]
        return RESERVE/"images"/(item["id"]+".jpg")
    return WORK/"images"/(pid+".png")


def image_for(row):
    path=source_path(row)
    require(sha(path)==row["saved"],"票面与识别时不一致")
    with Image.open(path) as im:
        from PIL import ImageOps
        normalized=ImageOps.exif_transpose(im).convert("RGB")
    require(pixel(normalized)==row["pixel"],"票面像素与识别时不一致")
    return normalized


def old_ids(n):
    # 各轮候选和替补在第一次推理前已经分开。
    return {r["pixel"] for i in range(1,n) for r in read(folder(i)/"selection.json")["window"]}


def assignments(n):
    draw=drawing(n)
    slots=draw["candidates"].copy()
    bank=identities()[1]
    changes=[]
    reports=[read(p) for p in (folder(n)/"feedback").glob("*.json")]
    for rec in sorted((v for v in reports if v["kind"]=="skip"),key=lambda v:v["event"]):
        code=bank[rec["pixel"]]["id"]
        require(code in slots and len(changes)<len(draw["backup"]),"替补记录与候选清单不一致。")
        pos=slots.index(code)
        new=draw["backup"][len(changes)]
        changes.append(dict(position=pos+1,previous=code,replacement=new))
        slots[pos]=new
    return slots,changes


def candidates(n):
    by_code={r["id"]:r for r in identities()[1].values()}
    return [by_code[code] for code in assignments(n)[0]]


def pick_reserve(n,code):
    writable(n)
    source=next((t for t in candidates(n) if t["id"]==code),None)
    require(source is not None,"这张备用票不可用。")
    path=RESERVE/"images"/(source["id"]+".jpg")
    require(sha(path)==source["sha256"],"备用票指纹有变化")
    return path.read_bytes()


def check_origin(n,raw):
    im=picture(raw)
    pid=pixel(im)
    old,bank=identities()
    require(pid not in old and digest(raw) not in old.values(),
            "这张票属于旧项目、评估集或演示样例，不能算作新反馈。")
    require(pid not in old_ids(n), "这张票已参加之前的选样，不能跨轮重复。")
    return im,pid,bank.get(pid)


def infer(engine,entry,im,raw):
    start=time.perf_counter()
    result=engine.run(entry,im,raw)
    require(result["version"]==entry["tag"]+"@"+entry["id"],"预测版本不一致。")
    result["latency_ms"]=round((time.perf_counter()-start)*1000,1)
    return result


def scan(n,raw,engine):
    writable(n)
    im,pid,bank=check_origin(n,raw)
    require(bank and bank["id"] in assignments(n)[0] and digest(raw)==bank["sha256"],
            "只允许使用本轮预定的候选原图。")
    path=scan_path(n,pid)
    if path.exists():
        return scan_record(n,pid),True
    primary=name_for(n-1,"feedback")
    other=name_for(n-1,"random")
    pred=infer(engine,sealed(primary)["entry"],im,raw)
    # 同一张票，两组都预测。人先评价反馈组的输出，随机组不参与排序。
    control=pred if primary==other else infer(engine,sealed(other)["entry"],im,raw)
    row=dict(schema=1,pixel=pid,round=n,at=stamp(),input_sha256=digest(raw),
             source="wildreceipt" if bank else "upload",code=bank["id"] if bank else "U"+pid[:8].upper(),
             width=im.width,height=im.height,feedback=pred,random=control)
    if bank:
        require(sha(source_path(row))==bank["sha256"],"备用图有变化。")
        row.update(saved=bank["sha256"],source_row=bank["source_row"])
    else:
        row["saved"]=store(source_path(row),png(im))
    save(path,row)
    return row,False


def report(n,pid,kind,amount):
    writable(n)
    item=scan_record(n,pid)
    require(kind in KINDS,"请选择反馈类型。")
    pred=item["feedback"]
    amount=amount.strip()
    require(not amount or valid_amount(amount),"核对金额需为两位小数，例如 3.90。")
    if kind!="skip":
        require((kind=="miss")==(not pred["lines"]), "没有框时请选未检出，有框时请核对金额行和读数。")
    if kind=="correct":
        require(valid_amount(pred["amount"]) and (not amount or amount==pred["amount"]),
                "请核对读数，金额不符请反馈错误。")
        amount=pred["amount"]
    if kind=="wrong_text" and amount:
        require(amount!=pred["amount"],"数字相同但所在行不同，请选框错行。")
    if kind=="skip":
        amount=""
    dest=folder(n)/"feedback"/(pid+".json")
    info=dict(pixel=pid,round=n,kind=kind,correction=amount,scan=sha(scan_path(n,pid)))
    if dest.exists() and all(read(dest).get(k)==v for k,v in info.items()):
        return read(dest),True
    slots,changes=assignments(n)
    require(item["code"] in slots,"该票已被替换。")
    require(kind!="skip" or len(changes)<policy()["spare_per_round"],"本轮替补已用完，请先保留这张票。")
    info.update(at=stamp(),event=time.time_ns())
    save(folder(n)/"events"/(str(info["event"])+"-"+pid[:12]+".json"),info)
    save(dest,info,replace=True)
    return info,False


def window(n):
    rows=[]
    previous=old_ids(n)
    blocked,bank=identities()
    for p in sorted((folder(n)/"feedback").glob("*.json")):
        v=read(p)
        pid=p.stem
        x=scan_record(n,pid)
        require(v["pixel"]==pid and v["round"]==n and v["scan"]==sha(scan_path(n,pid)),
                "反馈与识别快照不一致。")
        require(pid not in blocked and pid not in previous,"检测到跨集合或跨轮重复票。")
        require(pid in bank and bank[pid]["round"]==n and x["code"]==bank[pid]["id"] and
                x["source"]=="wildreceipt" and x["saved"]==x["input_sha256"]==bank[pid]["sha256"],"票面来源不符。")
        if v["kind"]!="skip":
            lines=x["feedback"]["lines"]
            rows.append(dict(pixel=pid,code=x["code"],source=x["source"],kind=v["kind"],
                       model=x["feedback"]["version"],other_model=x["random"]["version"],
                       score=lines[0]["score"] if lines else 0,scan=v["scan"],feedback=sha(p)))
    return rows


def select(n,rows):
    """随机位置已封存。反馈按错误频数用最大余数法分配，正确与错误可相互补足。"""
    cfg=policy()
    draw=drawing(n)
    slots,changes=assignments(n)
    rank={code:i for i,code in enumerate(slots)}
    catalog=identities()[1]
    require(len(rows)==len({r["pixel"] for r in rows})==len({r["code"] for r in rows}),
            "同一张票只计一次。")
    require(all(r["source"] in cfg["source_order"] and r["kind"] in cfg["priority"] and
                r["code"] in rank and catalog.get(r["pixel"],{}).get("id")==r["code"] for r in rows),
            "无效的来源、轮次或反馈。")
    require(len({(r["model"],r["other_model"]) for r in rows})<=1,"同一轮不得混合不同模型版本。")
    ordered=sorted(rows,key=lambda r:rank[r["code"]])
    counts=Counter(r["kind"] for r in rows)
    errors=len(rows)-counts["correct"]
    k=cfg["budget"]
    ready=len(ordered)==cfg["window_size"]
    selected={s:[] for s in ARMS}
    priority=cfg["priority"][:-1]
    allocation={kind:0 for kind in cfg["priority"]}
    if ready:
        selected["random"]=[ordered[i-1]["pixel"] for i in draw["random_slots"]]
        target=min(errors,max(cfg["target_errors"],k-counts["correct"]))
        if errors:
            for kind in priority:
                allocation[kind]=target*counts[kind]//errors
            rest=target-sum(allocation.values())
            order=sorted(priority,key=lambda t:-(target*counts[t]%errors))
            for kind in order[:rest]:
                allocation[kind]+=1
        allocation["correct"]=k-target
        for kind,limit in allocation.items():
            group=sorted((r for r in ordered if r["kind"]==kind),key=lambda r:(r["score"],r["pixel"]))
            selected["feedback"].extend(r["pixel"] for r in group[:limit])
        require(all(len(set(selected[a]))==k for a in ARMS),"两组入选数量必须各为 15。")
    common=len(set(selected["feedback"]) & set(selected["random"]))
    selected_ids=set(selected["feedback"]) | set(selected["random"])
    return dict(round=n,policy=POLICY,draw=PLAN_ID,seed=draw["seed"],window=ordered,arms=selected,
                quota={"upload":0,"wildreceipt":k if ready else 0},overlap=common,budget=k,
                members=[r["pixel"] for r in ordered if r["pixel"] in selected_ids],
                errors=errors,counts=dict(counts),allocation=allocation,ready=ready,
                slots=slots,replacements=changes)


def preview(n):
    choice=select(n,window(n))
    path=folder(n)/"selection.json"
    if path.exists():
        require(choice==read(path),"已冻结选样与当前记录不符。")
    return choice


def lock_selection(n,expected):
    writable(n)
    result=preview(n)
    require(result["ready"],"请先核验本轮全部 30 张候选票。")
    require(digest(encode(result))==expected,"候选有更新，请看过两组名单后再确认。")
    for r in result["window"]:
        row=scan_record(n,r["pixel"])
        image_for(row)
        for arm in ARMS:
            tag=name_for(n-1,arm)
            expected_id=tag+"@"+sealed(tag)["entry"]["id"]
            require(row[arm]["version"]==expected_id,"识别结果不属于本轮的父模型。")
    save(folder(n)/"selection.json",result)
    return result

