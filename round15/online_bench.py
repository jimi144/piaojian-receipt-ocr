"""为一个完成的模型导出独立 OCR FP16 图，并在相同开发票和硬件上交替实测。
从 round15 运行 ../.venv-ocr/Scripts/python.exe -B online_bench.py v0 n2-feedback
"""
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from common import (DET, ROOT, SEED, digest, encode, exclusive, picture, pixel,
                    read, require, save, sha, stamp, store)
import local_models as lm
import online_models as om
from validate import overlap

REPEATS = 12
SOURCES = ("online_bench.py", "online_models.py", "local_models.py", "local_runtime.py", "model_runtime.py",
           "amount_ocr.py", "static_ocr.py", "validate.py", "configs/admission.json",
           "requirements-ocr.lock", "requirements-yolo.lock")


def samples(tag):
    train, _ = lm.partitions(tag)
    data = []
    for row in om.dev_rows():
        raw = (SEED/"images/val"/row["file"]).read_bytes()
        im = picture(raw)
        require(row["sha256"] == digest(raw) and pixel(im) not in train and row["sha256"] not in train,
                "开发票与训练样本重合或内容发生变化。")
        data.append((row, raw, im.crop(row["box"])))
    return data


def validate_detector(tag):
    """自选模型另测同一固定开发集。Ultralytics 只在临时目录生成缓存。"""
    from ultralytics import YOLO
    from protocol import yolo
    version = lm.resolve(tag)
    with tempfile.TemporaryDirectory(dir=om.PACKAGES, prefix="check-") as tmp:
        root = Path(tmp)
        (root/"images/train").mkdir(parents=True)
        for row, raw, _ in samples(tag):
            img = picture(raw)
            store(root/"images/val"/row["file"], raw)
            store(root/"labels/val"/(Path(row["file"]).stem+".txt"), yolo(row["box"],img.width,img.height))
        yaml = root/"receipt.yaml"
        store(yaml, ("path: "+json.dumps(root.as_posix(),ensure_ascii=False)+
                     "\ntrain: images/train\nval: images/val\nnames: [paid_amount]\n").encode())
        model = YOLO(str(version.detector))
        result = model.val(data=str(yaml), split="val", batch=4, imgsz=version.imgsz,
                           conf=.001, iou=.7, max_det=300, device=0, workers=0,
                           plots=False, save_json=False, project=root.as_posix(),name="val",verbose=False)
        require(result.box.map50 is not None, "未得到检测 mAP。")
        # 父进程只读取约定的数值行，不把第三方训练日志当作协议。
        print("DEV_MAP50="+str(float(result.box.map50)),flush=True)


def detector_map(tag):
    if not lm.CUSTOM.fullmatch(tag):
        score, proof = om.history_proof(tag)
        return score["map50"], "原封存验证 "+proof
    result = subprocess.run([DET, "-B", "-u", ROOT/"online_bench.py", "--map", tag],
        cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1"), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    text = result.stdout.decode("utf-8",errors="replace")
    if result.returncode:
        print(text[-1700:],file=sys.stderr)
        raise ValueError("检测验证失败，请检查 GPU 和本地模型。")
    lines = [s for s in text.splitlines() if s.startswith("DEV_MAP50=")]
    require(len(lines)==1, "检测指标记录不完整。")
    value = float(lines[0].split("=")[1])
    require(np.isfinite(value) and 0 <= value <= 1,"检测 mAP 异常。")
    return value, "本地实测，固定六张开发验证票"


def export_half(core, out):
    import paddle
    import amount_ocr
    from static_ocr import inspect_model
    from paddle import nn

    class MixedReader(nn.Layer):
        def __init__(self, encoder, head):
            super().__init__()
            self.encoder = encoder
            self.head = head

        def forward(self, image):
            feature = self.encoder(paddle.cast(image, "float16"))
            logits = self.head(feature)
            return paddle.argmax(paddle.cast(logits, "float32"), axis=2)

    reference = inspect_model(core.static)
    require(sha(core.head)==reference["training_head"], "源 OCR 与训练头不对应。")
    amount_ocr.prepare()
    alphabet = read(ROOT/"configs/ocr-tune.json")["alphabet"]
    encoder, head, chars = amount_ocr.load_layers(alphabet)
    require(chars == read(core.static/"chars.json"), "原版与半精度字典不一致。")
    head.set_state_dict(paddle.load(str(core.head)))
    with paddle.no_grad():
        blocks = [layer for layer in encoder.sublayers() if hasattr(layer,"rep")]
        for layer in blocks:
            layer.rep()
    require(len(blocks) == reference["fused_blocks"], "折叠层数与原版不一致。")
    net = MixedReader(encoder,head)
    net.eval()
    # 沿用原模型的卷积折叠和解码，只改变计算精度。AMP 保留归一化等敏感操作所需的精度。
    net = paddle.amp.decorate(models=net,level="O2",dtype="float16")
    spec = paddle.static.InputSpec(shape=[1,3,48,320],dtype="float32",name="image")
    graph = paddle.jit.to_static(net,input_spec=[spec],full_graph=True)
    out.mkdir()
    paddle.jit.save(graph,str(out/"inference"))
    store(out/"chars.json",(core.static/"chars.json").read_bytes())
    files = {k:sha(out/k) for k in reference["files"]}
    total = sum((out/k).stat().st_size for k in files)
    require(total < reference["bytes"], "未生成体积更小的推理图。")
    save(out/"metadata.json", dict(reference, files=files, bytes=total, version=out.name,
                                   parent=core.key, precision="amp-o2-fp16"))
    inspect_model(out)


def summarize(ver, rows, ap):
    kinds = Counter(row["outcome"] for row in rows)
    times = [v for row in rows for v in row["ms"]]
    crops = [v for row in rows for v in row["crop_ms"]]
    p = lambda arr,k: round(float(np.percentile(arr,k)),5)
    require(len(times)==len(crops)==REPEATS*6 and min(times+crops)>0, "计时样本不完整。")
    size = om.model_bytes(ver)
    return dict(n=len(rows),map50=ap,exact=sum(r["amount"]==r["expected"] for r in rows),
                joint=kinds["joint"],miss=kinds["miss"],location=kinds["location"],read=kinds["read"],
                crop_exact=sum(r["crop"]==r["expected"] for r in rows),
                p50=p(times,50),p95=p(times,95),crop_p50=p(crops,50),crop_p95=p(crops,95),
                bytes=size,detector_bytes=ver.detector.stat().st_size,ocr_bytes=size-ver.detector.stat().st_size)


def measure(core, lite, data, ap):
    """轮流先跑原版和半精度。每张图每个模式先预热，再独立计时，避免漏检被计成 OCR 加速。"""
    from static_ocr import Reader
    import local_runtime as lr
    versions = {"full":core, "half":lite}
    readers = {k:Reader(ver.static) for k,ver in versions.items()}
    rows = {k:[] for k in versions}
    readings = {}
    for i,(sample, raw, crop) in enumerate(data):
        for cycle in range(-2, REPEATS):
            order = ("half","full") if (cycle+i)%2 else ("full","half")
            for name in order:
                start = time.perf_counter_ns()
                pred = lr.infer_with(versions[name],core,readers[name],picture(raw),raw)
                end = time.perf_counter_ns()
                text = readers[name](crop)
                stop = time.perf_counter_ns()
                if cycle < 0:
                    continue
                box = pred["lines"][0]["box"] if pred["lines"] else None
                if cycle == 0:
                    readings[name] = (box,pred["amount"],text)
                    iou = overlap(box,sample["box"]) if box else 0
                    kind = ("miss" if not box else "location" if iou < .5 else
                            "joint" if pred["amount"] == sample["amount"] else "read")
                    rows[name].append(dict(file=sample["file"],expected=sample["amount"],box=box,
                               amount=pred["amount"],iou=iou,outcome=kind,crop=text,ms=[],crop_ms=[]))
                require(readings[name] == (box,pred["amount"],text), "重复推理读数不一致。")
                rows[name][-1]["ms"].append((end-start)/1e6)
                rows[name][-1]["crop_ms"].append((stop-end)/1e6)
    same_boxes = all(a["box"]==b["box"] for a,b in zip(rows["full"],rows["half"],strict=True))
    require(same_boxes and sha(core.detector)==sha(lite.detector), "检测器或框发生变化，不能复用检测 mAP。")
    return dict(full=summarize(core,rows["full"],ap),half=summarize(lite,rows["half"],ap),
                rows=rows,same_boxes=same_boxes,
                same_amounts=sum(a["amount"]==b["amount"] for a,b in zip(rows["full"],rows["half"],strict=True)))

def csv_data(report):
    out=io.StringIO(newline="")
    sheet=csv.writer(out)
    sheet.writerow(["模型版本","验证张数","每张计时次数","检测 mAP@0.5","金额正确","联合正确","标注框 OCR 正确",
                    "整票 P50 ms","整票 P95 ms","OCR P50 ms","OCR P95 ms","YOLO 字节","OCR 字节","总字节","设备","测量时间 UTC"])
    for code,ver in (("full","source"),("half","lite")):
        m=report[code]
        sheet.writerow([report[ver],m["n"],report["repeats"],m["map50"],m["exact"],m["joint"],m["crop_exact"],
                        m["p50"],m["p95"],m["crop_p50"],m["crop_p95"],m["detector_bytes"],m["ocr_bytes"],m["bytes"],
                        report["device"],report["when"]])
    return out.getvalue().encode("utf-8-sig")


def build(tag):
    require(tag==om.base(tag),"请选择原精度版本。")
    out=om.package(tag)
    if out.exists():
        om.resolve(om.HALF+tag)
        return om.compare(tag)
    om.policy()
    core=lm.resolve(tag)
    data=samples(tag)
    om.PACKAGES.mkdir(parents=True,exist_ok=True)
    ap,method=detector_map(tag)
    import paddle
    import local_runtime as lr
    paddle.set_device("gpu:0")
    with tempfile.TemporaryDirectory(dir=om.PACKAGES,prefix="stage-") as tmp:
        folder=Path(tmp)/"package"
        folder.mkdir()
        export_half(core,folder/"ocr-fp16")
        lite=om.lightweight(core,folder)
        try:
            stats=measure(core,lite,data,ap)
        finally:
            lr.detector_for(core).stop()
        report=dict(tag=tag, source=core.key, source_seal=core.seal, lite=lite.key, lite_seal=lite.seal,
                    detector_sha=sha(core.detector), policy=om.POLICY_SHA, when=stamp(), split="val",
                    validation_manifest=sha(SEED/"manifest.json"),locked_test_used=False, map_source=method,
                    device=paddle.device.cuda.get_device_name(0),paddle=paddle.__version__,
                    code={file:store(folder/"source"/file,(ROOT/file).read_bytes()) for file in SOURCES},
                    repeats=REPEATS, warmup=2, rule="固定 6 张开发票，原版与 FP16 交替推理。整票含解码、管道、检测和按框读数，"
                    "不计首次加载、上传和写盘。OCR 单独使用人工框裁图，体积按检测权重、推理图、参数与字典合计。",
                    **stats)
        report["csv"]=store(folder/"comparison.csv",csv_data(report))
        proof=save(folder/"report.json",report)
        store(folder/"report.sha256",(proof+"\n").encode("ascii"))
        require(lm.resolve(tag)==core,"原版权重在实测期间发生变化。")
        folder.rename(out)
    om.resolve(om.HALF+tag)
    return om.compare(tag)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--map":
        validate_detector(sys.argv[2])
    else:
        require(len(sys.argv)>1,"请提供待评估的版本号。")
        with exclusive("online-bench"),exclusive("gpu"):
            for tag in sys.argv[1:]:
                result=build(tag)
                print(json.dumps({k:result[k] for k in ("tag","full","half","same_amounts")}),flush=True)

