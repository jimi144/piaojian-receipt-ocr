"""恢复票见公开发行版。只读已核验的发布包，不覆盖本地修改或标注记录。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlparse
from zipfile import ZipFile

import httpx
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
ROOT = BASE / "round15"
STORE = ROOT / "storage"
LIVE = STORE / "live"
RELEASE = "https://github.com/jimi144/piaojian-receipt-ocr/releases/download/v1.0.0/"
ASSETS = {
    "models": ("piaojian-models-v1.zip", "2c71842ae060ea5ed10394e3ff755b6309c94c4c59f52349f1431655b7dde25d"),
    "data": ("piaojian-data-v1.zip", "c130a668c45f1796046383e1087e4d63634b5bc3cd75d438aa019e8d03b8d67d"),
    "pretrained": ("piaojian-pretrained-v1.zip", "930b50e3dd6aceabef9f9512de160ade16a1e183b398a339755e85d65fd54846"),
}
WILD = ("https://download.openmmlab.com/mmocr/data/wildreceipt.tar",
        "f47646e16033d95c85a0b3a180a39d90cc354a729e51a280211b2fe7cae532bd")
S100 = ("https://huggingface.co/datasets/rth/sroie-2019-v2/resolve/"
        "ede4bd3cd7e687bd5580d0e3f52cda1b4e9bac1c/data/test-00000-of-00001.parquet",
        "695057e834bc72fdd84c2f09d0a7e93ecdd439cbda16318bc17eb1d0a5e9a893")
OCR_SOURCE = ("https://codeload.github.com/PaddlePaddle/PaddleOCR/zip/refs/tags/v3.3.2",
              "3f7ade0af1c7c7761496e7a8e2108689e1aa0344a10e70e2c6bca28e576c1659")
TAGS = ["v0"] + [f"n{n}-{arm}" for n in (1, 2, 3) for arm in ("feedback", "random")]


def check(valid, message):
    if not valid:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def matches(path, expected):
    check(path.resolve().is_relative_to(BASE), "目标不在当前项目内")
    if not path.exists():
        return False
    check(path.is_file() and sha(path) == expected, f"已有文件与发布版不同，已保留原文件：{path}")
    return True


def save(path, data, expected):
    check(digest(data) == expected, f"内容校验失败：{path.name}")
    if matches(path, expected):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "verified"
        temp.write_bytes(data)
        # 同目录创建临时文件，写入完成才可见。
        if not matches(path, expected):
            temp.rename(path)


def fetch(client, url, path, expected, offline):
    if matches(path, expected):
        return path
    check(not offline, f"离线缓存缺少 {path}")
    print("下载", path.name, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                temp = Path(tmp) / "download"
                with client.stream("GET", url) as r, temp.open("wb") as out:
                    r.raise_for_status()
                    for chunk in r.iter_bytes(512 * 1024):
                        out.write(chunk)
                check(sha(temp) == expected, f"校验失败：{path.name}")
                if not matches(path, expected):
                    temp.rename(path)
            return path
        except (httpx.HTTPError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def install(client, cache, group, offline):
    name, checksum = ASSETS[group]
    path = fetch(client, RELEASE + name, cache / name, checksum, offline)
    with ZipFile(path) as z:
        for item in z.infolist():
            if item.is_dir():
                continue
            target = BASE / item.filename
            check(target.resolve().is_relative_to(BASE), "发行包包含无效路径")
            raw = z.read(item)
            save(target, raw, digest(raw))
    print("已核对", name, flush=True)


def png(image):
    buf = BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def get_seeds(client, cache, offline):
    """从 SROIE 原数据的指定行取图，源站返回的商户文字和地址不写入文件。"""
    rows = read(STORE / "seed/manifest.json")
    check(len(rows) == 30 and sum(r["split"] == "train" for r in rows) == 24, "冷启动清单异常")

    def seed_file(row):
        return STORE / "seed/images" / row["split"] / row["file"]

    todo = {}
    for row in rows:
        if matches(seed_file(row), row["sha256"]):
            continue
        cached = cache / "sroie" / row["file"]
        if matches(cached, row["sha256"]):
            save(seed_file(row), cached.read_bytes(), row["sha256"])
        else:
            idx = int(re.search(r"sroie(\d+)", row["file"])[1])
            todo[idx] = row
    if not todo:
        return
    check(not offline, "缺少冷启动图片，请联网恢复或补齐 sroie/ 缓存。")
    # 一次取出所需行的地址，遇到链接过期再单独重试。
    params = dict(dataset="rajistics/sroie", config="default", split="train",
                  offset=0, length=max(todo) + 1)
    endpoint = "https://datasets-server.huggingface.co/rows"
    batch = {}
    try:
        response = client.get(endpoint, params=params)
        response.raise_for_status()
        batch = {r["row_idx"]: r for r in response.json()["rows"]}
    except (httpx.HTTPError, ValueError, KeyError):
        pass

    def download(idx):
        row = todo[idx]
        for attempt in range(4):
            try:
                if attempt == 0 and idx in batch:
                    record = batch[idx]
                else:
                    response = client.get(endpoint, params=dict(params, offset=idx, length=1))
                    response.raise_for_status()
                    record = response.json()["rows"][0]
                url = record["row"]["image"]["src"]
                parsed = urlparse(url)
                check(record["row_idx"] == idx and parsed.scheme == "https" and
                      (parsed.hostname == "huggingface.co" or (parsed.hostname or "").endswith(".huggingface.co")),
                      "SROIE 图像来源异常")
                result = client.get(url)
                result.raise_for_status()
                with Image.open(BytesIO(result.content)) as im:
                    data = png(im.convert("RGB"))
                save(cache / "sroie" / row["file"], data, row["sha256"])
                save(seed_file(row), data, row["sha256"])
                return
            except (httpx.HTTPError, OSError, ValueError, IndexError, KeyError):
                if attempt == 3:
                    raise ValueError(f"SROIE 第 {idx} 行未能核对，请稍后重新运行。") from None
                time.sleep(2 ** attempt)

    print("恢复 SROIE 冷启动图像", len(todo), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, sorted(todo)))


def get_wild(client, cache, offline, evaluation):
    """从已校验的上游 tar 仅读取清单指定的条目，不展开整个数据集。"""
    groups = [(STORE / "reserve/manifest.json", STORE / "reserve/images")]
    if evaluation:
        for path in (ROOT / "扩展验证15", ROOT / "独立测试/WildReceipt60"):
            groups.append((path / "manifest.json", path / "images/val"))
    needed = {}
    for manifest, directory in groups:
        for row in read(manifest):
            target = directory / (row["file"] if "file" in row else row["id"] + ".jpg")
            if not matches(target, row["sha256"]):
                needed.setdefault("wildreceipt/" + row["source_file"], []).append((target, row["sha256"]))
    if not needed:
        return
    source = fetch(client, WILD[0], cache / "wildreceipt.tar", WILD[1], offline)
    with tarfile.open(source, "r:") as tar:
        for member in tar:
            targets = needed.pop(member.name, None)
            if not targets:
                continue
            check(member.isfile() and 0 < member.size <= 12*1024**2, "WildReceipt 归档条目异常")
            raw = tar.extractfile(member).read()
            for target, expected in targets:
                save(target, raw, expected)
    check(not needed, "WildReceipt 归档缺少所选文件")


def get_s100(client, cache, offline):
    """测试图片只写入独立测试目录，不能被下一轮训练选中。"""
    folder = ROOT / "独立测试/SROIE100"
    missing = [r for r in read(folder / "manifest.json")
               if not matches(folder / "images/val" / r["file"], r["sha256"])]
    if not missing:
        return
    try:
        import polars as pl
    except ImportError:
        raise ValueError("恢复 SROIE100 需先运行 python -m pip install polars") from None
    source = fetch(client, S100[0], cache / "test-00000-of-00001.parquet", S100[1], offline)
    table = pl.read_parquet(source, columns=["image"])
    for row in missing:
        im = table.row(row["source_row"], named=True)["image"]
        check(im["path"] == row["source_file"], "SROIE 测试文件不匹配")
        save(folder / "images/val" / row["file"], im["bytes"], row["sha256"])


def restore_preview(image, pixel, number):
    preview = LIVE / "rounds" / f"n{number}" / "previews" / pixel
    proof = read(preview.with_suffix(".json"))
    if matches(preview.with_suffix(".jpg"), proof["sha256"]):
        return
    # 与 round15/labels.py 的实际送标代码采用同样的预览编码。
    im = image.copy()
    im.thumbnail((1900, 1900), Image.Resampling.LANCZOS)
    buf = BytesIO()
    clean = Image.frombytes("RGB", im.size, im.tobytes())
    clean.save(buf, "JPEG", quality=95, subsampling=0, optimize=True)
    save(preview.with_suffix(".jpg"), buf.getvalue(), proof["sha256"])


def rebuild_sets():
    """由封存清单决定每个版本的内容。两组可能用到同一票，只解码一次。"""
    pool = {r["pixel"]: r for r in read(STORE / "reserve/manifest.json")}
    seeds = {r["file"] for r in read(STORE / "seed/manifest.json")}
    done = set()
    total = 0
    for tag in TAGS:
        seal = read(LIVE / "jobs" / tag / "sealed.json")
        folder = (BASE / "data/sroie" if tag == "v0" else LIVE / "sets") / seal["dataset"]
        manifest = folder / "manifest.json"
        check(sha(manifest) == seal["manifest"], f"{tag} 数据清单与模型不匹配")
        for row in read(manifest):
            name, split, expected = row["file"], row["split"], row["sha256"]
            if name in seeds:
                source = STORE / "seed/images" / split / name
            else:
                pixel = Path(name).stem.split("_", 1)[1]
                source = LIVE / "normalized" / (pixel + ".png")
                if pixel not in done:
                    record = pool[pixel]
                    with Image.open(STORE / "reserve/images" / (record["id"] + ".jpg")) as im:
                        image = ImageOps.exif_transpose(im).convert("RGB")
                    raw = image.tobytes()
                    check(digest(str(image.size).encode() + raw) == pixel, "像素与核验记录不一致")
                    save(source, png(Image.frombytes("RGB", image.size, raw)), expected)
                    restore_preview(image, pixel, record["round"])
                    done.add(pixel)
            target = folder / "images" / split / name
            save(target, source.read_bytes(), expected)
            total += 1
        print("已核对数据版本", seal["dataset"], flush=True)
    check(total == 390 and len(done) == 66, "样本数量与实验版本不匹配")
    print(f"7 个版本共 {total} 条训练和验证记录，去重后 {len(seeds) + len(done)} 张。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", action="store_true", help="额外准备微调所需的预训练权重和 PaddleOCR 源码")
    parser.add_argument("--evaluation", action="store_true", help="额外恢复 160 张独立测试图片和 15 张扩展验证图片")
    parser.add_argument("--offline", action="store_true", help="只使用本地已验证缓存")
    parser.add_argument("--cache", type=Path, default=Path(".cache/piaojian"), help="项目内的下载缓存目录")
    args = parser.parse_args()
    check(Image.__version__ == "13.0.0",
          "原实验 PNG 使用 Pillow 13.0.0。请用仓库根目录的 .venv（YOLO 环境）运行恢复。")
    cache = (BASE / args.cache).resolve()
    check(cache.is_relative_to(BASE), "缓存目录必须在项目内")
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for group in ["models", "data"] + (["pretrained"] if args.training else []):
            install(client, cache, group, args.offline)
        get_seeds(client, cache, args.offline)
        get_wild(client, cache, args.offline, args.evaluation)
        rebuild_sets()
        if args.evaluation:
            get_s100(client, cache, args.offline)
            print("已恢复 160 张独立测试和 15 张扩展验证图片。")
        if args.training:
            fetch(client, OCR_SOURCE[0], ROOT / ".cache/paddleocr-src.zip", OCR_SOURCE[1], args.offline)
            subprocess.run([sys.executable, "-B", str(ROOT / "amount_ocr.py"), "--download"],
                           cwd=ROOT, check=True)
    print("恢复完成。该操作不会启动训练或向 Label Studio 提交任务。")


if __name__ == "__main__":
    try:
        main()
    except httpx.HTTPError as exc:
        sys.exit(f"下载失败（{type(exc).__name__}）。请检查网络后重新运行，已校验的文件将被复用。")
    except (ValueError, OSError) as exc:
        sys.exit(f"恢复中止：{exc}")
