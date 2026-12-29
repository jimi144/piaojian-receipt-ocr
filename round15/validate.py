"""评估固定的 6 张开发验证票。检测 mAP 和实际返回的最高分框分别统计。"""
from collections import Counter
import sys
import time
import math

import numpy as np
from PIL import Image

from common import (ARMS, RUN, ROOT, MODELS, SETS, SEED, name_for, sha, read, save, sealed,
                    picture, require, plan_path)
from protocol import seed_rows, training_input


def entries(n):
    tags=[name_for(n,a) for a in ARMS]
    plan=read(plan_path(tags[0]))
    parents=[plan["schedule"][t]["parent"] for t in tags]
    return list(dict.fromkeys(parents+tags))


def map_eval(n):
    from ultralytics import YOLO
    targets=entries(n)
    # 父子共用完全相同的验证票。校验目录后只传入 val，决不查询正式测试分区。
    plan,_,data,_=training_input(name_for(n,ARMS[0]))
    training_input(name_for(n,ARMS[1]))
    result={}
    base=RUN/f"n{n}"
    for t in targets:
        meta=sealed(t)
        metric=YOLO(str(MODELS/t/"best.pt")).val(data=str(data/"receipt.yaml"),split="val",batch=4,
            imgsz=1280,conf=0.001,iou=.7,max_det=300,device=0,workers=0,plots=False,save_json=False,
            project=base.as_posix(),name="val-"+t,verbose=False)
        score=float(metric.box.map50)
        require(math.isfinite(score) and 0<=score<=1,"检测指标异常。")
        result[t]=dict(map50=score,id=meta["entry"]["id"])
    save(base/"ap.json",result)


def overlap(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda q:(q[2]-q[0])*(q[3]-q[1])
    return x*y/max(1,area(a)+area(b)-x*y)


def gate(m,cfg):
    tests=[
        (m["map50"]>=cfg["min_map50"],"mAP@0.5 未达标"),
        (m["joint"]/m["n"]>=cfg["min_joint_accuracy"],"联合正确率未达标"),
        (m["location"]<=cfg["max_wrong_locations"],"仍有错行"),
        (m["crop_p95"]<=cfg["max_ocr_p95_ms"],"金额识别耗时超标"),
        (m["bytes"]<=cfg["max_model_bytes"],"模型体积超标")]
    return [message for ok,message in tests if not ok]


def inference(n):
    import paddle
    from model_runtime import runtime
    paddle.set_device("gpu:0")
    directory=RUN/f"n{n}"
    cfg=read(directory/"plan.json")
    scores=read(directory/"ap.json")
    tickets=[r for r in seed_rows() if r["split"]=="val"]
    require(len(tickets)==6,"开发验证票数量不正确")
    results={}
    for name in entries(n):
        model=sealed(name)
        entry=model["entry"]
        require(entry["id"]==scores[name]["id"],"评估的检测器与训练结果不一致。")
        samples=[]
        crop_ms=[]
        times=[]
        for row in tickets:
            path=SEED/"images/val"/row["file"]
            require(sha(path)==row["sha256"],"验证票发生变化。")
            raw=path.read_bytes()
            im=picture(raw)
            pred=runtime.run(entry,im,raw)
            crop=im.crop(row["box"])
            runtime.reader(crop)
            for _ in range(3):
                start=time.perf_counter_ns()
                replay=runtime.run(entry,picture(raw),raw)
                times.append((time.perf_counter_ns()-start)/1e6)
                require(pred==replay,"重复推理输出发生变化。")
                start=time.perf_counter_ns()
                transcript=runtime.reader(crop)
                crop_ms.append((time.perf_counter_ns()-start)/1e6)
            box=pred["lines"][0]["box"] if pred["lines"] else None
            iou=overlap(box,row["box"]) if box else 0
            exact=pred["amount"]==row["amount"]
            outcome="miss" if not box else "location" if iou<.5 else "read" if not exact else "joint"
            samples.append(dict(file=row["file"],expected=row["amount"],box=row["box"],actual=pred["amount"],
                         predicted_box=box,exact=exact,iou=iou,outcome=outcome,crop=transcript,
                         raw_times=times[-3:],crop_ms=crop_ms[-3:]))
        categories=Counter(s["outcome"] for s in samples)
        rec=dict(tag=name,parent=model["parent"],id=entry["id"],train=model["train"],n=len(samples),
                 bytes=model["bytes"],map50=scores[name]["map50"],crop_p95=float(np.percentile(crop_ms,95)),
                 exact=sum(s["exact"] for s in samples),joint=categories["joint"],miss=categories["miss"],
                 location=categories["location"],read=categories["read"],p50=float(np.median(times)),
                 p95=float(np.percentile(times,95)),crop_exact=sum(s["crop"]==s["expected"] for s in samples),
                 predictions=samples)
        rec["gate_failures"]=gate(rec,cfg["admission"])
        results[name]=rec
        print("val",name,"mAP50",round(rec["map50"],4),"amount",rec["exact"],"joint",rec["joint"],flush=True)
    runtime.stop()
    for a in ARMS:
        model=results[name_for(n,a)]
        parent=results[name_for(n-1,a)]
        model["delta"]={k:model[k]-parent[k] for k in ("map50","exact","joint","miss","location","read","p50","p95")}
        model["gained"]=sum(r["exact"] and not p["exact"] for r,p in zip(model["predictions"],parent["predictions"],strict=True))
        model["lost"]=sum(p["exact"] and not r["exact"] for r,p in zip(model["predictions"],parent["predictions"],strict=True))
    save(directory/"evaluation.json",dict(split="val",n=6,models=results,locked_test_used=False,
         plan=sha(directory/"plan.json"),ap=sha(directory/"ap.json"),device=paddle.device.cuda.get_device_name(0)))


if __name__=="__main__":
    method,arg=sys.argv[1:]
    {"ap":map_eval,"infer":inference}[method](int(arg))

