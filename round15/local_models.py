"""本地模型的只读解析。版本由已完成任务和父版本决定，浏览器不提供权重路径。"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

from common import (MODELS, RUN, STATIC, digest, encode, picture, pixel, read,
                    require, sealed, sha, valid_amount)
import local_data as ld

CUSTOM = re.compile(r"local-([a-f0-9]{24})")
STATIC_FILES = ("inference.json", "inference.pdiparams", "chars.json", "metadata.json")


@dataclass(frozen=True)
class Version:
    tag: str
    id: str
    seal: str
    detector: Path
    static: Path
    head: Path
    imgsz: int

    @property
    def key(self):
        return self.tag + "@" + self.id


def job_info(tag):
    m = CUSTOM.fullmatch(tag) if isinstance(tag, str) else None
    require(m, "请从训练记录选择模型。")
    job = ld.getdir(ld.JOBS, m[1])
    require(read(job/"progress.json")["status"] == "done" and (job/"result.json").is_file(),
            "只能使用已完成的本地模型。")
    spec, result = read(job/"job.json"), read(job/"result.json")
    require(spec["id"] == job.name and spec["config"] == read(job/"config.json")
            and result["config"] == sha(job/"config.json")
            and all(spec[k] == result[k] for k in ("parent_id", "dataset", "train", "val")),
            "本地模型训练记录不一致。")
    if "job_sha" in result:
        require(sha(job/"job.json") == result["job_sha"] and
                sha(job/"dataset/manifest.json") == result["manifest_sha"], "训练清单发生变化。")
    if "code_id" in result:
        require(spec.get("code_id") == result["code_id"] == sha(job/"source.json"), "训练代码清单已变化。")
    return job, spec, result


def choices():
    """列举时不逐一加载大权重。推理或训练之前会再验证所选版本的完整链路。"""
    titles = [dict(id=tag, title=title, custom=False, train=read(RUN/tag/"sealed.json")["train"]) for tag, (title, _) in ld.sources().items()]
    paths = sorted(ld.JOBS.glob("*/result.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for src in paths:
        tag = "local-" + src.parent.name
        try:
            job, spec, result = job_info(tag)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        titles.append(dict(id=tag, title=f"本地 {job.name[:6]} · {spec['name'][:48]}",
                           custom=True, train=spec["train"], val=spec["val"], metrics=result["metrics"],
                           parent=spec["config"]["parent"], mode=spec["config"]["mode"]))
    return titles


def lineage(tag):
    """从当前模型向前追溯到一份封存的项目模型，拒绝损坏的循环指针。"""
    seen = set()
    require(isinstance(tag, str), "请先选择模型。")
    while CUSTOM.fullmatch(tag):
        require(tag not in seen, "本地模型的父版本引用重复。")
        seen.add(tag)
        job, spec, result = job_info(tag)
        yield tag, job, spec, result
        tag = spec["config"]["parent"]
        require(isinstance(tag, str), "起始模型缺失。")
    require(tag in ld.sources(), "起始模型未封存或不存在。")
    yield tag, None, None, None


def resolve(tag):
    """只训练一个组件时，另一个沿用实际父模型，不能退回到任意默认权重。"""
    chain = list(lineage(tag))
    base = chain.pop()[0]
    entry = sealed(base)["entry"]
    version = Version(base, entry["id"], sha(RUN/base/"sealed.json"),
                      MODELS/base/"best.pt", STATIC/base, MODELS/base/"ocr/head.pdparams", 1280)
    for name, job, spec, result in reversed(chain):
        require(spec["parent_seal"] == version.seal and spec["parent_id"] == version.id,
                "父模型已变化，无法复用本次训练。")
        cfg = spec["config"]
        mode = cfg["mode"]
        require(mode in ld.MODES, "本地模型训练类型错误。")
        weights = job/"weights"
        needed = []
        detector, static, head, size = version.detector, version.static, version.head, version.imgsz
        if mode in ("both", "detector"):
            detector = weights/"best.pt"
            size = cfg["detector"]["imgsz"]
            needed.append(detector)
        if mode in ("both", "ocr"):
            static, head = weights/"ocr-static", weights/"ocr/head.pdparams"
            needed.extend([head] + [static/f for f in STATIC_FILES])
        for path in needed:
            require(path.resolve().is_relative_to(job.resolve()) and path.is_file() and
                    result["weights"].get(path.relative_to(job).as_posix()) == sha(path),
                    "本地模型文件不齐或摘要不匹配。")
        seal = sha(job/"result.json")
        identity = digest(encode([name, seal, version.id]))[:16]
        version = Version(name, identity, seal, detector, static, head, size)
    return version


def source_rows(tag):
    """只返回该型号实际选中的训练样本及其固定验证集，保留原始像素和标签。"""
    if CUSTOM.fullmatch(tag):
        _, spec, _ = job_info(tag)
        folder, doc = ld.dataset(spec["dataset"])
        require(sha(folder/"data.json") == spec["source_manifest"], "模型对应的训练数据已变化。")
        selected = set(spec["selected"])
        rows = [row for row in doc["samples"] if row["split"] == "val" or row["file"] in selected]
        require(sum(r["split"] == "train" for r in rows) == spec["train"] == len(selected)
                and len(rows) == spec["train"] + spec["val"], "训练样本选择与封存记录不符。")
        for row in rows:
            require(re.fullmatch(r"[0-9a-f]{64}\.png", row["file"]) and row["file"] == row["pixel"]+".png",
                    "本地样本名无效。")
            path = folder/"originals"/row["file"]
            require(ld.rooted(path), "原图路径错误。")
            yield row, path
    else:
        require(tag in ld.sources(), "历史数据集未封存。")
        folder = ld.sources()[tag][1]
        manifest = folder/"manifest.json"
        require(sha(manifest) == read(RUN/tag/"sealed.json")["manifest"], "原模型的训练清单已发生变化。")
        for row in read(manifest):
            path = folder/"images"/row["split"]/row["file"]
            require(path.resolve().is_relative_to(folder.resolve()) and row["split"] in ("train", "val")
                    and valid_amount(row["amount"]), "项目样本无效。")
            yield row, path


@lru_cache(maxsize=512)
def _image_key(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, "原模型的训练图发生变化。")
    return pixel(picture(raw))


def partitions(tag):
    # 即使上轮只用一小批数据继续微调，较早父模型看过的样本仍不能算新票。
    train, val = set(), set()
    for name, *_ in lineage(tag):
        for row, path in source_rows(name):
            group = train if row["split"] == "train" else val
            group.update([row["sha256"], row.get("pixel") or _image_key(path, row["sha256"])])
    return train, val

