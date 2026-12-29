"""将本轮人工复核的票加入两组独立的累计数据集，冻结训练前的全部输入。"""
from collections import Counter
import json
import re
from pathlib import Path

from PIL import Image

from common import (ROOT, WORK, RUN, SETS, MODELS, SEED, SANDBOX, ARMS, name_for, read, save, sha,
                    encode, store, pixel, png, round_of, sealed, plan_path, digest, require,
                    validate_box, valid_amount)
from intake import folder, preview, current, scan_record, image_for, identities, policy, scan_path
from bootstrap import COLD
import labels
import quality

# 已实测的原始 24+6 版。训练源、配置及加载的父模型共用一个不可变的版本契约。
BASE_SEAL="6ce0d26b0fd0fa14ee90adc2e16305b896e913aaabf75e7a0700c02cfb60a4d6"
FILES=("common.py","protocol.py","intake.py","labels.py","quality.py","bootstrap.py","detector.py",
       "recognizer.py","model_runtime.py","amount_ocr.py","static_ocr.py","validate.py","train.py",
       "configs/det-tune.json","configs/ocr-tune.json","configs/new.json","configs/rounds.json","configs/admission.json",
       "requirements-yolo.lock","requirements-ocr.lock")


def train_samples(path,rows):
    images,words=[],[]
    for r in rows:
        if r["split"]=="train":
            with Image.open(path/"ocr/train"/r["file"]) as im:
                images.append(im.convert("RGB"))
            words.append(r["amount"])
    return images,words


def inputs(n):
    base=folder(n)
    require((base/"selection.json").exists(),"请先确认本轮选样。")
    choice=preview(n)
    require(choice["ready"] and choice["budget"]==policy()["budget"],"选样数量不足。")
    label_file=base/"labels.json"
    if not label_file.exists():
        records=labels.sync(n)
        pending=[scan_record(n,key)["code"] for key in choice["members"]
                 if records.get(key,{}).get("state")!="ready"]
        require(not pending,"以下票仍缺有效标注，请先在 Label Studio 提交并同步："+"、".join(pending))
        approved={k:records[k]["label"] for k in choice["members"]}
        # 只有全部选中项通过才生成整轮不可变的标签，不让两组用到不同修订。
        for pid,review in approved.items():
            x=scan_record(n,pid)
            require(review["scan"]==sha(scan_path(n,pid)) and review["pixel"]==pid,
                    "标注与扫描记录不匹配。")
            image_for(x)
        audit_hash=quality.seal(n,approved)
        save(label_file,dict(round=n,selection=sha(base/"selection.json"),labels=approved,quality=audit_hash))
    record=read(label_file)
    require(record["selection"]==sha(base/"selection.json") and record["round"]==n and
            set(record["labels"])==set(choice["members"]),"本轮反馈和复核记录不一致。")
    quality.verified(n,record)
    return choice,record["labels"]


def seed_rows():
    require(sha(SEED/"manifest.json")==COLD and sha(RUN/"v0/sealed.json")==BASE_SEAL,
            "初始模型或 30 张基线数据发生变化。")
    seed=read(SEED/"manifest.json")
    require(Counter(r["split"] for r in seed)=={"train":24,"val":6},"冷启动拆分错误。")
    return seed


def join_rows(n,arm):
    """从冷启动开始逐轮重放同一分支，禁止交叉继承、复用旧候选、改动验证票。"""
    train=seed_rows()
    files={r["file"]:SEED/"images"/r["split"]/r["file"] for r in train}
    origin={r["file"]:dict(source="sroie-seed",round=0) for r in train}
    seen=set()
    old,_=identities()
    for i in range(1,n+1):
        choice,annotated=inputs(i)
        ids=choice["arms"][arm]
        require(len(set(ids))==choice["budget"] and not set(ids)&seen, "本轮存在重复训练票。")
        seen.update(ids)
        for pid in sorted(ids):
            rec=scan_record(i,pid)
            data=annotated[pid]
            require(pid not in old and data["scan"]==sha(scan_path(i,pid)) and
                    data["pixel"]==pid and type(data["task"])==int and type(data["annotation"])==int,
                    "训练样本的来源无法核实。")
            im=image_for(rec)
            validate_box(data["box"],*im.size)
            require(valid_amount(data["amount"]),"训练金额格式有误。")
            name=f"n{i:03d}_{pid}.png"
            # 图片只转为去元数据后的 PNG，无重复增广副本。
            path=WORK/"normalized"/(pid+".png")
            if not path.exists():
                store(path,png(im))
            with Image.open(path) as existing:
                require(pixel(existing.convert("RGB"))==pid,"原图像素发生变化。")
            files[name]=path
            train.append(dict(file=name,sha256=sha(path),split="train",box=data["box"],amount=data["amount"]))
            origin[name]=dict(source=rec["source"],source_row=rec.get("source_row"),code=rec["code"],
                 round=i,pixel=pid,feedback=read(folder(i)/"feedback"/(pid+".json"))["kind"],
                 primary_version=rec["feedback"]["version"],control_version=rec["random"]["version"],
                 project=data["project"],task=data["task"],annotation=data["annotation"],
                 scan=data["scan"],annotated_at=data["annotated_at"],prelabel=data["prelabel"])
    return train,files,origin


def yolo(box,w,h):
    x,y,r,b=validate_box(box,w,h)
    return ("0 "+" ".join(map(str,[(x+r)/(2*w),(y+b)/(2*h),(r-x)/w,(b-y)/h]))+"\n").encode()


def yaml_file(dest):
    return ("path: "+json.dumps(dest.as_posix(),ensure_ascii=False)+
            "\ntrain: images/train\nval: images/val\nnames: [paid_amount]\n").encode()


def make_dataset(n,arm):
    rows,files,source=join_rows(n,arm)
    tag=name_for(n,arm)
    prev=name_for(n-1,arm)
    parent=sealed(prev)
    expected=policy()["initial_train"]+n*policy()["budget"]
    require(len(rows)==expected+6 and len(files)==len(rows),"训练清单的样本数量错误")
    if n>1:
        last=SETS/parent["dataset"]/"manifest.json"
        require(sha(last)==parent["manifest"] and read(last)==rows[:-policy()["budget"]],
                "累计样本不再与本组上一轮一致。")
    version=tag+"-"+digest(encode(rows))[:16]
    dest=SETS/version
    for item in rows:
        name,part=item["file"],item["split"]
        raw=files[name].read_bytes()
        require(digest(raw)==item["sha256"] and part in ("train","val"),"图片来源或数据划分错误")
        store(dest/"images"/part/name,raw)
        with Image.open(files[name]) as im:
            box=item["box"]
            store(dest/"labels"/part/(Path(name).stem+".txt"),yolo(box,*im.size))
            store(dest/"ocr"/part/name,png(im.convert("RGB").crop(box)))
    for part in ("train","val"):
        store(dest/(part+".txt"),text_table(rows,part))
    store(dest/"receipt.yaml",yaml_file(dest))
    fingerprint=save(dest/"manifest.json",rows)
    provenance=save(dest/"provenance.json",dict(sources=source,previous=parent["manifest"],
                    counts=dict(Counter(source[r["file"]]["source"] for r in rows if r["split"]=="train")),
                    fixed_validation=6,locked_test_used=False,source_policy=policy()["source_order"]))
    return dict(tag=tag,dataset=version,manifest=fingerprint,provenance=provenance,train=expected,val=6,
                parent=prev,parent_seal=sha(RUN/prev/"sealed.json"),
                control=name_for(n,next(a for a in ARMS if a!=arm)))


def text_table(rows,part):
    return "".join(f'ocr/{part}/{r["file"]}\t{r["amount"]}\n' for r in rows if r["split"]==part).encode()


def check_dataset(spec):
    tag=spec["tag"]
    n=round_of(tag)
    arm=tag.split("-")[1]
    require(spec["parent"]==name_for(n-1,arm) and spec["dataset"]==tag+"-"+spec["manifest"][:16],
            "训练版本和父模型不匹配。")
    root=SETS/spec["dataset"]
    require(sha(root/"manifest.json")==spec["manifest"] and sha(root/"provenance.json")==spec["provenance"],
            "训练清单有变动。")
    rows=read(root/"manifest.json")
    expected,_,sources=join_rows(n,arm)
    require(rows==expected and read(root/"provenance.json")["sources"]==sources and
            (root/"receipt.yaml").read_bytes()==yaml_file(root),"标注或来源不一致。")
    require(Counter(r["split"] for r in rows)=={"train":spec["train"],"val":6} and spec["val"]==6,
            "训练/验证数不匹配。")
    for part in ("train","val"):
        subset=[r for r in rows if r["split"]==part]
        for d in ("images","labels","ocr"):
            names={Path(r["file"]).stem+".txt" if d=="labels" else r["file"] for r in subset}
            require({f.name for f in (root/d/part).iterdir()}==names,"目录中出现额外文件或漏图。")
        require((root/(part+".txt")).read_bytes()==text_table(rows,part),"OCR 金额清单被改变。")
        for item in subset:
            file=item["file"]
            path=root/"images"/part/file
            require(sha(path)==item["sha256"],"数据集图片校验未通过。")
            with Image.open(path) as im,Image.open(root/"ocr"/part/file) as crop:
                require((root/"labels"/part/(path.stem+".txt")).read_bytes()==yolo(item["box"],*im.size)
                        and pixel(im.convert("RGB").crop(item["box"]))==pixel(crop.convert("RGB")),
                        "检测框或金额裁剪与人工标注不一致。")
    return root


def prepare(n):
    require(n==current(),"轮次已经变化。")
    path=RUN/f"n{n}"/"plan.json"
    if path.exists():
        return read(path)
    choice,_=inputs(n)
    schedule={name_for(n,a):make_dataset(n,a) for a in ARMS}
    code={f:store(path.parent/"source"/f,(ROOT/f).read_bytes()) for f in FILES}
    config=dict(schema=1,round=n,selection=sha(folder(n)/"selection.json"),
                labels=sha(folder(n)/"labels.json"),quality=sha(quality.root(n)/"sealed.json"),
                initial=COLD,policy=policy(),
                scope="automation_sandbox" if SANDBOX else "round15_trial",
                detector=read(ROOT/"configs/det-tune.json"),ocr=read(ROOT/"configs/ocr-tune.json"),
                admission=read(ROOT/"configs/admission.json"),schedule=schedule,overlap=choice["overlap"],
                git="sha256:"+digest(encode(code)),code=code,quota=choice["quota"],
                previous="same arm; best detector and final OCR head; optimizer reset",
                locked_test_used=False)
    save(path,config)
    return config


def training_input(name):
    path=plan_path(name)
    plan=read(path)
    n=round_of(name)
    require(plan["round"]==n and plan["selection"]==sha(folder(n)/"selection.json") and
            plan["quality"]==sha(quality.root(n)/"sealed.json") and
            plan["labels"]==sha(folder(n)/"labels.json") and plan["policy"]==policy() and
            plan["detector"]==read(ROOT/"configs/det-tune.json") and
            plan["ocr"]==read(ROOT/"configs/ocr-tune.json"), "训练计划或标注发生了变化。")
    require(set(plan["code"])==set(FILES) and plan["git"]=="sha256:"+digest(encode(plan["code"]))
            and all(sha(ROOT/f)==sha(path.parent/"source"/f)==h for f,h in plan["code"].items()),
            "训练代码或配置已变化，需使用本轮封存副本重放。")
    spec=plan["schedule"][name]
    require(spec["tag"]==name and sha(RUN/spec["parent"]/"sealed.json")==spec["parent_seal"],
            "父模型封存记录有变化。")
    data=check_dataset(spec)
    return plan,spec,data,sealed(spec["parent"])

