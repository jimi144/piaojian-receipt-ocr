"""YOLO 仅在独立 PyTorch 子进程运行。父进程通过内存管道传图，使用 Paddle 静态图解码。"""
import atexit
from contextlib import redirect_stdout
import io
import json
import os
from queue import Queue,Empty
import re
import subprocess
import sys
import threading

from PIL import Image,ImageOps

from common import ROOT, MODELS, DET, digest, sealed, verify_entry

gpu=threading.RLock()

WORKER=ROOT/"model_runtime.py"


def worker():
    # 标准输出专用于协议，第三方库日志转到标准错误流，避免和结果混在一起。
    stdout=sys.stdout
    with redirect_stdout(sys.stderr):
        os.environ.update(YOLO_OFFLINE="true",YOLO_CONFIG_DIR=str(ROOT/".cache/yolo"))
        from ultralytics import YOLO
        model=None
        loaded=None
        for line in sys.stdin.buffer:
            req=json.loads(line)
            blob=sys.stdin.buffer.read(req["size"])
            try:
                entry=sealed(req["tag"])["entry"]
                if req["id"]!=entry["id"] or len(blob)!=req["size"]:
                    raise ValueError("模型或输入长度不匹配")
                if loaded!=entry["id"]:
                    path=MODELS/entry["tag"]/"best.pt"
                    if digest(path.read_bytes())!=entry["detector"]:
                        raise ValueError("模型校验失败")
                    model=YOLO(path)
                    loaded=entry["id"]
                with Image.open(io.BytesIO(blob)) as raw:
                    image=ImageOps.exif_transpose(raw).convert("RGB")
                boxes=model.predict(image,device=0,imgsz=1280,conf=.25,max_det=1,verbose=False)[0].boxes.cpu()
                box=boxes.xyxy[0].round().int().tolist() if len(boxes) else None
                result=dict(id=loaded,box=box,score=float(boxes.conf[0]) if box else None)
            except Exception as error:
                result=dict(error=type(error).__name__)
            print(json.dumps(result),file=stdout,flush=True)


class PairedRuntime:
    def __init__(self):
        self.proc=None
        self.reader=None
        self.loaded=None

    def stop(self):
        proc,self.proc=self.proc,None
        if proc is None:
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=5)
        except (BrokenPipeError,OSError,subprocess.TimeoutExpired):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        finally:
            proc.stdout.close()

    def worker_command(self):
        # 进程只读取本副本已封存的父模型，训练中间产物不能成为预测版本。
        return [DET,"-B","-u",WORKER,"--worker"]

    def predict_box(self,entry,blob):
        if self.proc is None or self.proc.poll() is not None:
            self.stop()
            self.proc=subprocess.Popen(self.worker_command(),
                cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                env=dict(os.environ,PYTHONUTF8="1"),creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        proc=self.proc
        req=dict(tag=entry["tag"],id=entry["id"],size=len(blob))
        data=Queue(maxsize=1)

        def exchange():
            try:
                proc.stdin.write((json.dumps(req)+"\n").encode())
                proc.stdin.write(blob)
                proc.stdin.flush()
                data.put(json.loads(proc.stdout.readline()))
            except (OSError,ValueError):
                data.put({})

        threading.Thread(target=exchange,daemon=True).start()
        try:
            response=data.get(timeout=75)
        except Empty:
            proc.kill()
            self.stop()
            raise RuntimeError("检测进程超时") from None
        if response.get("id")!=entry["id"]:
            self.stop()
            raise RuntimeError("检测进程未能返回当前版本的结果")
        return response

    def run(self,entry,im,blob):
        with gpu:
            from static_ocr import Reader
            if self.loaded!=entry["id"]:
                verify_entry(entry)
                reader=Reader(entry["tag"])
                if reader.meta["files"]!=entry["recognizer"]:
                    raise ValueError("识别参数与发布版不匹配")
                self.reader=reader
                self.loaded=entry["id"]
            detection=self.predict_box(entry,blob)
            box=detection["box"]
            lines=[]
            text=""
            if box:
                x,y,r,b=box
                if not 0<=x<r<=im.width or not 0<=y<b<=im.height:
                    raise ValueError("检测框越界")
                text=self.reader(im.crop(box))
                lines.append(dict(box=box,score=detection["score"],text=text))
            # 不猜测小数点位置，不把不符合金额格式的结果交给用户作为有效金额。
            amount=text if re.fullmatch(r"[0-9]{1,9}\.[0-9]{2}",text) else ""
            return dict(lines=lines,index=0 if lines else None,amount=amount,
                        version=entry["tag"]+"@"+entry["id"],score_kind="detector")


runtime=PairedRuntime()
if __name__=="__main__" and sys.argv[1:]==["--worker"]:
    worker()
else:
    atexit.register(runtime.stop)
