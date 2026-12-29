"""线上候选版本、验证证据和准入。历史实验只读，新产物单独保存。"""
from pathlib import Path
import math
import re

from common import (WORK, ROOT, RUN, SEED, digest, encode, read, require, sha)
import local_data as ld
import local_models as lm
from validate import gate

ONLINE = WORK/"online"
PACKAGES = ONLINE/"packages"
RULES = ROOT/"configs/admission.json"
POLICY_SHA = "b7e1c6cb003d8b2ce949bdebdffc63fc657d4a2ba723246232b1c5ff54b033f1"
HALF = "fp16-"
TAG = re.compile(r"(?:fp16-)?(?:v0|n[1-3]-(?:feedback|random)|local-[0-9a-f]{24})")
METRICS = ("n", "map50", "joint", "location", "exact", "miss", "crop_p95", "bytes", "p50", "p95")


def policy():
    require(sha(RULES) == POLICY_SHA, "准入配置与原实验不一致，请核对。")
    return read(RULES)


def base(tag):
    require(isinstance(tag, str) and TAG.fullmatch(tag), "模型版本无效。")
    return tag.removeprefix(HALF)


def package(tag):
    path = PACKAGES/base(tag)
    require(path.resolve().is_relative_to(WORK.resolve()) and path.resolve() == path,
            "轻量版本目录异常。")
    return path


def titles():
    return {m["id"]:m for m in lm.choices()}


def title(tag, options=None):
    name = base(tag)
    options = titles() if options is None else options
    return options.get(name, {}).get("title", name) + (" · FP16" if tag != name else "")


def dev_rows():
    from protocol import seed_rows
    rows = [r for r in seed_rows() if r["split"] == "val"]
    require(len(rows) == 6, "固定开发验证集异常。")
    return rows


def history_proof(tag):
    """历史 mAP 来自该版首次验证。门槛保持原值，核对指标与当轮结果的引用关系。"""
    require(tag in ld.sources(), "没有对应的历史验证。")
    n = 1 if tag == "v0" else int(tag[1])
    folder = RUN/f"n{n}"
    result = read(folder/"result.json")
    file = folder/"evaluation.json"
    require(sha(file) == result["evaluation"] and sha(folder/"plan.json") == result["plan"],
            "原实验验证引用发生变化。")
    record = read(file)
    require(record["split"] == "val" and record["locked_test_used"] is False
            and record["plan"] == result["plan"] and read(folder/"plan.json")["admission"] == policy(),
            "验收分区或准入条件不一致。")
    model = record["models"][tag]
    require(model["id"] == read(RUN/tag/"sealed.json")["entry"]["id"] and model["n"] == 6
            and model["gate_failures"] == gate(model, policy()), "历史版本与验证记录不符。")
    if tag != "v0":
        require(sha(RUN/tag/"sealed.json") == result["models"][tag]["seal"], "历史模型摘要不一致。")
    return model, result["evaluation"]


def proof(tag):
    folder = package(tag)
    path = folder/"report.json"
    require(path.is_file() and (folder/"report.sha256").is_file() and
            sha(path) == (folder/"report.sha256").read_text(encoding="ascii").strip(),
            "尚未完成轻量化验证，或记录已变化。")
    report = read(path)
    require(report["tag"] == base(tag) and report["policy"] == POLICY_SHA
            and report["split"] == "val" and report["locked_test_used"] is False
            and report["validation_manifest"] == sha(SEED/"manifest.json")
            and report["csv"] == sha(folder/"comparison.csv"),
            "轻量化验证使用了其他版本或分区。")
    return report


def lightweight(core, folder):
    """半精度只替换推理图，检测器、训练头和下一轮微调的起点保持原版。"""
    from static_ocr import inspect_model
    static = folder/"ocr-fp16"
    meta = inspect_model(static)
    require(meta["training_head"] == sha(core.head) and meta["precision"] == "amp-o2-fp16"
            and meta["parent"] == core.key, "半精度模型与原版不一致。")
    key = digest(encode(dict(parent=core.key, parent_seal=core.seal, files=meta["files"],
                             precision=meta["precision"], detector=sha(core.detector))))
    return lm.Version(HALF+core.tag, key[:16], key, core.detector, static, core.head, core.imgsz)


def resolve(tag):
    name = base(tag)
    core = lm.resolve(name)
    if tag == name:
        return core
    report = proof(tag)
    lite = lightweight(core, package(tag))
    require(report["source"] == core.key and report["source_seal"] == core.seal and
            report["lite"] == lite.key and report["lite_seal"] == lite.seal,
            "半精度版本与实测记录不一致。")
    return lite


def model_bytes(ver):
    return ver.detector.stat().st_size + sum((ver.static/file).stat().st_size for file in
                                              ("inference.json", "inference.pdiparams", "chars.json"))


def compare(tag):
    report = proof(tag)
    return {k:report[k] for k in ("tag","source","lite","when","device","repeats","split",
                                  "full","half","rule","detector_sha","same_boxes","same_amounts")}


def choices():
    versions = lm.choices()
    additional = []
    for m in versions:
        name = m["id"]
        if not (package(name)/"report.json").exists():
            continue
        try:
            result = proof(name)
            score = result["half"]
            additional.append(dict(m, id=HALF+name, title=m["title"]+" · FP16", origin=name, lite=True,
                                   metrics={"joint":score["joint"]}, val=score["n"]))
        except (KeyError, ValueError, TypeError, OSError):
            continue
    return versions + additional


def assessment(tag):
    """自选集在不同验证集上的训练日志不能直接充当统一的上线依据。"""
    name = base(tag)
    if tag == name and name in ld.sources():
        score, evidence = history_proof(tag)
        key = name+"@"+score["id"]
    else:
        if not (package(name)/"report.json").exists():
            return dict(eligible=False, reasons=["尚未在固定 6 张开发验证票上验收"], metrics=None,
                        key=None, evidence=None)
        report = proof(tag)
        score = report["half" if tag != name else "full"]
        key = report["lite" if tag != name else "source"]
        evidence = sha(package(name)/"report.json")
    m = {k:score[k] for k in METRICS}
    require(m["n"] == 6 and all(isinstance(v,(int,float)) and math.isfinite(v) and v >= 0 for v in m.values())
            and m["map50"] <= 1 and m["joint"] <= m["exact"] <= 6 and
            m["joint"] + m["miss"] + m["location"] <= 6 and m["bytes"] > 0 and m["crop_p95"] > 0,
            "候选版本验收指标异常。")
    reasons = gate(m, policy())
    return dict(eligible=not reasons, reasons=reasons, metrics=m, key=key, evidence=evidence)


def approved(tag):
    verdict = assessment(tag)
    require(verdict["eligible"], "未通过准入，" + "、".join(verdict["reasons"]))
    version = resolve(tag)
    require(version.key == verdict["key"] and version.tag == tag and
            model_bytes(version) == verdict["metrics"]["bytes"], "验证记录与推理权重不一致。")
    return dict(tag=tag, version=version.key, seal=version.seal, evidence=verdict["evidence"])

