"""用户试用的推理入口。检测进程与 Paddle 分开运行，仅加载已核验的本机产物。"""
import atexit
from contextlib import redirect_stdout
import json
import sys
import time

from common import DET, ROOT, picture, require, valid_amount, validate_box
from local_models import CUSTOM, resolve
from model_runtime import PairedRuntime, gpu, runtime


def worker():
    # 与已有检测进程使用同样的管道帧。子进程自己查权重，禁止直接接收路径。
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        from ultralytics import YOLO
        loaded = None
        for line in sys.stdin.buffer:
            request = json.loads(line)
            blob = sys.stdin.buffer.read(request["size"])
            try:
                tag = request["tag"]
                require(CUSTOM.fullmatch(tag) and len(blob) == request["size"], "试用输入无效。")
                if loaded != (tag, request["id"]):
                    version = resolve(tag)
                    require(version.id == request["id"], "试用模型已变化。")
                    model = YOLO(str(version.detector))
                    loaded = tag, version.id
                boxes = model.predict(picture(blob), device=0, imgsz=version.imgsz,
                                      conf=.25, max_det=1, verbose=False)[0].boxes.cpu()
                box = boxes.xyxy[0].round().int().tolist() if len(boxes) else None
                response = dict(id=version.id, box=box, score=float(boxes.conf[0]) if box else None)
            except Exception as exc:
                response = dict(error=type(exc).__name__)
            print(json.dumps(response), file=output, flush=True)


class UserRuntime(PairedRuntime):
    def worker_command(self):
        return [DET, "-B", "-u", ROOT/"local_runtime.py", "--worker"]

custom = UserRuntime()


def release():
    with gpu:
        custom.stop()
        custom.reader = custom.loaded = None


def detector_for(core):
    return custom if CUSTOM.fullmatch(core.tag) else runtime


def infer_with(version, core, reader, image, raw):
    """原版、FP16、离线计时统一使用此链路，管道仅接收原 YOLO 版本。"""
    hit = detector_for(core).predict_box(dict(tag=core.tag, id=core.id), raw)
    lines = []
    text = ""
    if hit["box"]:
        box = validate_box(hit["box"], image.width, image.height)
        text = reader(image.crop(box))
        lines.append(dict(box=box, score=hit["score"], text=text))
    return dict(version=version.key, lines=lines, amount=text if valid_amount(text) else "")


def predict(version, image, raw):
    """调用方持有跨进程 GPU 锁。切换到另一类权重前释放空闲进程。"""
    import paddle
    from online_models import base
    from static_ocr import Reader
    with gpu:
        paddle.set_device("gpu:0")
        core = version if version.tag == base(version.tag) else resolve(base(version.tag))
        engine = detector_for(core)
        if engine is custom:
            runtime.stop()
            runtime.reader = runtime.loaded = None
        else:
            release()
        start = time.perf_counter()
        if engine.loaded != version.key:
            engine.reader = Reader(version.static)
            engine.loaded = version.key
        result = infer_with(version, core, engine.reader, image, raw)
        result["ms"] = round((time.perf_counter()-start)*1000)
        return result


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    worker()
else:
    atexit.register(release)

