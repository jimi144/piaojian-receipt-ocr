"""独立新票副本的路径与不可变文件。共享 Python 环境，不复用原项目的写入目录。"""
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
ORIGIN = ROOT.parent
BASE = ROOT/"storage"
# 测试只能写入本副本下的试验沙箱，不能把正式输入路径指定到旧目录。
SANDBOX = os.environ.get("ROUND15_SANDBOX", "")
if SANDBOX and not re.fullmatch(r"qa-[a-zA-Z0-9_-]{1,48}", SANDBOX):
    raise RuntimeError("沙箱名无效")
WORK = BASE/"sandbox"/SANDBOX if SANDBOX else BASE/"live"
MODELS, RUN, SETS = WORK/"models", WORK/"jobs", WORK/"sets"
STATIC = MODELS/"ocr-static"
SEED = BASE/"seed"
RESERVE = BASE/"reserve"
DET = ORIGIN/".venv/Scripts/python.exe"
OCR = ORIGIN/".venv-ocr/Scripts/python.exe"
ARMS = ("feedback","random")
MAX_BYTES = 12 * 1024 * 1024
HOST, PORT = "127.0.0.1", 8778
URL = f"http://{HOST}:{PORT}"
CONFIG = ROOT/"configs/new.json"
for part in [BASE, WORK, MODELS, RUN, SETS, RESERVE, SEED]:
    if not part.resolve().is_relative_to(ROOT):
        raise RuntimeError("副本路径指向项目之外")
os.environ.update(PYTHONUTF8="1", YOLO_OFFLINE="true", YOLO_CONFIG_DIR=str(ROOT/".cache/yolo"))
os.chdir(ROOT)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def store(path, data, *, replace=False):
    """先写临时文件。冻结后的清单、预测和模型只能按原字节重放。"""
    require(path.resolve().is_relative_to(ROOT), "写入路径超出新副本")
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists() or replace:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
            tmp.write(data)
        staging = Path(tmp.name)
        try:
            if replace:
                os.replace(staging, path)
            else:
                try:
                    os.link(staging,path)
                except FileExistsError:
                    pass
        finally:
            staging.unlink(missing_ok=True)
    if not replace:
        require(sha(path)==digest(data), "冻结文件内容变化 "+path.name)
    return digest(data)


def save(path, value, *, replace=False):
    return store(path,encode(value),replace=replace)


def picture(raw):
    require(0<len(raw)<=MAX_BYTES, "请选择 12 MB 以内的 JPG 或 PNG。")
    try:
        with Image.open(io.BytesIO(raw),formats=["JPEG","PNG"]) as src:
            require(min(src.size)>=20 and max(src.size)<=16384 and src.width*src.height<=40_000_000,
                    "图片尺寸超限，最多 4000 万像素。")
            require(getattr(src,"n_frames",1)==1, "仅支持单张图片。")
            return ImageOps.exif_transpose(src).convert("RGB")
    except (OSError,Image.DecompressionBombError, SyntaxError) as e:
        raise ValueError("请上传有效的 JPG 或 PNG。") from e


def pixel(im):
    return digest(str(im.size).encode()+im.tobytes())


def png(im):
    # 以人实际看到的朝向留存原始像素，去掉 GPS、EXIF 和其他文件元数据。
    buf=io.BytesIO()
    clean=Image.frombytes("RGB", im.size, im.tobytes())
    clean.save(buf,"PNG")
    return buf.getvalue()


def valid_amount(s):
    return isinstance(s,str) and bool(re.fullmatch(r"[0-9]{1,9}\.[0-9]{2}",s))


def validate_box(box,w,h):
    require(isinstance(box,list) and len(box)==4 and all(type(i)==int for i in box),
            "请框出金额数字。")
    x,y,r,b=box
    require(0<=x<r<=w and 0<=y<b<=h, "金额框超出票面或面积为零。")
    return box


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())


def name_for(number,arm):
    require(type(number)==int and 0<=number<=999 and arm in ARMS,"轮次错误")
    return f"n{number}-{arm}" if number else "v0"


def round_of(tag):
    require(isinstance(tag,str) and re.fullmatch(r"n[1-9][0-9]{0,2}-(feedback|random)",tag),
            "模型编号错误")
    return int(tag.split("-")[0][1:])


def plan_path(tag):
    return RUN/f"n{round_of(tag)}"/"plan.json"


def verify_entry(entry):
    tag=entry["tag"]
    if tag!="v0":
        round_of(tag)
    require(set(entry["recognizer"])=={"chars.json","inference.json","inference.pdiparams"},
            "识别模型清单不完整")
    require(sha(MODELS/tag/"best.pt")==entry["detector"] and
            all(sha(STATIC/tag/f)==h for f,h in entry["recognizer"].items()),"权重校验未通过")


def sealed(tag):
    if tag!="v0":
        round_of(tag)
    data=read(RUN/tag/"sealed.json")
    require(data["entry"]["tag"]==tag and data["head"]==sha(MODELS/tag/"ocr/head.pdparams"),
            "父模型无法核实")
    verify_entry(data["entry"])
    return data


@contextmanager
def exclusive(name):
    """进程异常退出时系统自动释放锁，避免中断后永久阻止重试。"""
    import msvcrt
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/(name+".lock")).open("a+b") as f:
        if not f.tell():
            f.write(b"1")
            f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as error:
            raise RuntimeError("有操作正在进行，请稍后再试。") from error
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

