"""用户测试记录。每次预测绑定唯一模型，复核和训练只引用已落盘的预测。"""
from collections import Counter
import csv
from functools import lru_cache
import io
import re
from urllib.parse import unquote

from common import (MAX_BYTES, digest, encode, exclusive, picture, pixel, png,
                    read, require, save, sha, stamp, store, valid_amount, validate_box)
import local_data as ld
import local_models as lm
import online_models as om
import quality

HOME = ld.HOME / "user_tests"
STATES = {"unchecked":"待核验","checked":"已核验","sending":"待重试",
          "pending":"待标注","invalid":"需修改","ready":"已复核"}


def area(tag):
    origin = om.base(tag)
    if tag != origin:
        om.proof(tag)
    if lm.CUSTOM.fullmatch(origin):
        lm.job_info(origin)
    else:
        require(origin in ld.sources(), "请选择可用的试用模型。")
    root = HOME/tag
    require(ld.rooted(root), "用户测试目录无效。")
    return root


def ticket(root, key):
    require(isinstance(key, str) and re.fullmatch("[a-f0-9]{64}", key), "票号不正确。")
    path = root/"receipts"/key
    require(ld.rooted(path) and (path/"scan.json").is_file(), "用户测试中找不到这张票。")
    return path


def scan_record(path):
    record = read(path/"scan.json")
    require(record["pixel"] == path.name and
            record["prediction"]["version"].split("@")[0] == path.parent.parent.name,
            "识别记录与试用版本不匹配。")
    return record


def photo(path):
    source = path/"image.png"
    require(ld.rooted(source) and sha(source) == scan_record(path)["image"], "留存的票面已变化。")
    return source


def feedback(path):
    record = read(path/"feedback.json")
    require(record["scan"] == sha(path/"scan.json"), "原预测与反馈不一致。")
    return record


def _candidate(path, source, model):
    """只信任本机生成、绑定原识别快照的预标注。浏览器不能上传替代框。"""
    om.base(model)
    file = path/"prelabels"/(model+".json")
    require(ld.rooted(file) and file.is_file(), "请先为这张票生成所选模型的预标注。")
    entry = read(file)
    pred = entry["prediction"]
    require(entry["scan"] == digest(encode(source)) and entry["model"] == model and
            pred["version"].split("@")[0] == model and entry["pixel"] == path.name,
            "预标注与原票或模型不一致。")
    if pred["lines"]:
        validate_box(pred["lines"][0]["box"], source["width"], source["height"])
    return dict(entry, id=digest(encode(entry)))


def prelabel_choice(path, source):
    """未指定时完全沿用原送标规则。已送标时始终展示当时固化的来源。"""
    submitted = path/"submission.json"
    if submitted.exists():
        return read(submitted)["link"].get("assistant")
    chosen = path/"prelabel.json"
    if not chosen.exists():
        return None
    choice = read(chosen)
    require(choice["scan"] == digest(encode(source)), "预标注选择与识别记录不一致。")
    if choice["model"] == path.parent.parent.name:
        return None
    item = _candidate(path, source, choice["model"])
    require(item["id"] == choice["id"], "已选择的预标注发生变化，请重新核对。")
    return item


def view(path):
    row = scan_record(path)
    pred = row["prediction"]
    human = feedback(path) if (path/"feedback.json").exists() else {}
    chosen = prelabel_choice(path, row)
    candidates = {f.stem:_candidate(path,row,f.stem) for f in (path/"prelabels").glob("*.json")}
    if chosen:
        candidates[chosen["model"]] = chosen
    # 选择变化会让旧网页的送标请求过期。仅生成对比结果不影响已保存的核验。
    revision = digest(encode([human,chosen["id"]] if chosen else human))
    link = read(path/"task.json") if (path/"task.json").exists() else {}
    review = read(path/"review.json") if (path/"review.json").exists() else {}
    if review:
        require(link and review["link"] == sha(path/"task.json"), "复核与任务不一致。")
    reserved = (path/"submission.json").exists() or (path/"requested.json").exists()
    state = ("unchecked" if not human else "checked" if not reserved
             else "sending" if not link else review.get("state", "pending"))
    label = review.get("label") or {}
    return dict(key=row["pixel"], name=row["name"], code=row["code"], at=row["created"],
                width=row["width"], height=row["height"], prediction=pred,
                kind=human.get("kind", ""), correction=human.get("correction", ""),
                revision=revision, state=state, task=link.get("id"), online=human.get("online"),
                prelabel_model=chosen["model"] if chosen else path.parent.parent.name, candidates=candidates,
                reason=review.get("reason", ""), label=label, verdict=review.get("verdict"),
                label_id=label.get("result_sha", ""))


def listing(tag):
    root = area(tag)
    rows = [view(p.parent) for p in sorted((root/"receipts").glob("*/scan.json"),
                                           key=lambda f:f.stat().st_mtime_ns, reverse=True)]
    c = Counter(r["state"] for r in rows)
    counts = quality.counts([r["kind"] for r in rows])
    stats = dict(total=len(rows), checked=len(rows)-c["unchecked"], pending=c["pending"]+c["invalid"]+c["sending"],
                 ready=c["ready"], errors=sum(counts.values())-counts["correct"], **counts)
    project = read(root/"project.json") if (root/"project.json").exists() else {}
    outputs = [read(p) for p in sorted((root/"datasets").glob("*.json"),
                                       key=lambda f:f.stat().st_mtime_ns, reverse=True)]
    return dict(rows=rows, stats=stats, tag=tag, project=project.get("id"), outputs=outputs)


def clean_name(value, fallback):
    name = unquote(value).replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]", "", name).strip()
    return name[:100] or fallback


@lru_cache(maxsize=1)
def _guard():
    # 静态清单已校验。每次生成快照和启动训练时仍会从磁盘复核排除清单。
    return ld.protection()


def verify_new(version, key, original, blocked, fixed, train, val):
    ids = {key, original}
    require(ids.isdisjoint(blocked) and ids.isdisjoint(fixed),
            "这是锁定测试票或固定验证票。请改用新小票，测试票只用于独立评估。")
    require(ids.isdisjoint(val), "这张票已经是当前模型或父版本的验证票。")
    require(ids.isdisjoint(train), "当前模型或父版本已经训练过这张票。请换一张新票。")


def prelabel(tag, key, model, predict=None):
    """对留存原图做独立推理。既不新增试用记录，也不复制别的版本的人工反馈。"""
    import dashboard
    import local_train
    from local_runtime import predict as infer
    path = ticket(area(tag), key)
    scan = scan_record(path)
    om.base(model)
    require(model != tag, "试用模型的原始预测已保留，可直接选用。")
    version = om.resolve(model)
    require(version.tag == model, "预标注模型版本不匹配。")
    verify_new(version, key, scan["original"], *_guard(), *lm.partitions(om.base(model)))
    file = path/"prelabels"/(model+".json")
    require(ld.rooted(file), "预标注目录无效。")
    if file.exists():
        item = _candidate(path,scan,model)
        require(item["seal"] == version.seal and item["prediction"]["version"] == version.key,
                "预标注模型已变化，请选择其他版本。")
        return dict(candidate=item, cached=True)
    raw = photo(path).read_bytes()
    image = picture(raw)
    require(pixel(image) == key, "留存图片与识别记录不符。")
    # 同一模型已经识别过相同票面时，只复用原始预测，不读取更正金额和人工标注。
    other = HOME/model/"receipts"/key
    require(ld.rooted(other), "预标注模型目录无效。")
    reused = (other/"scan.json").is_file()
    if reused:
        previous = scan_record(other)
        require(previous["seal"] == version.seal and previous["image"] == scan["image"],
                "历史预测与当前票面或模型不匹配。")
        result = previous["prediction"]
    else:
        require(not dashboard.active_process() and not local_train.active(), "训练正在使用显卡，请稍后再生成预标注。")
        with exclusive("gpu"):
            result = (predict or infer)(version, image, raw)
    require(result["version"] == version.key, "推理返回了其他模型的结果。")
    if result["lines"]:
        validate_box(result["lines"][0]["box"], image.width, image.height)
    save(file, dict(model=model, seal=version.seal, pixel=key, scan=sha(path/"scan.json"),
                    prediction=result, created=stamp(), reused=reused))
    return dict(candidate=_candidate(path,scan,model), cached=reused)


def choose_prelabel(tag, model, items):
    """先检查整批再保存选择。已经送标或正在重试的任务不能替换建议。"""
    require(isinstance(items,list) and 1 <= len(items) <= 500 and all(isinstance(i,dict) for i in items),
            "请勾选 1 至 500 张小票。")
    root = area(tag)
    om.base(model)
    version = om.resolve(model)
    pending = {}
    for item in items:
        path = ticket(root,item.get("key"))
        require(path not in pending, "重复选择了同一张小票。")
        row = view(path)
        require(row["state"] in ("checked","unchecked"), "已送标或正在送标的票只能查看对比。")
        require(row["revision"] == item.get("revision"), "核验或预标注选择已更新，请刷新页面。")
        choice = dict(model=model, scan=sha(path/"scan.json"), at=stamp())
        if model != tag:
            candidate = row["candidates"].get(model)
            require(candidate and candidate["id"] == item.get("id") and
                    candidate["seal"] == version.seal and candidate["prediction"]["version"] == version.key,
                    "预标注已变化或尚未生成，请重新核对。")
            require(candidate["prediction"]["lines"], "该预标注没有检测框，请换一个模型或沿用原预测。")
            choice["id"] = candidate["id"]
        pending[path] = choice
    for path, choice in pending.items():
        save(path/"prelabel.json", choice, replace=True)
    return dict(model=model, count=len(pending))


def recognize(tag, raw, filename, predict=None, *, deployment=None, image=None, sample_key=None):
    import dashboard
    import local_train
    from local_runtime import predict as infer
    root = area(tag)
    image = image if image is not None else picture(raw)
    key = sample_key if sample_key is not None else pixel(image)
    path = root/"receipts"/key
    require(ld.rooted(path), "用户测试目录无效。")
    version = om.resolve(tag)
    if (path/"scan.json").exists():
        item = view(path)
        require(item["prediction"]["version"] == version.key, "该版本的模型文件已变化。")
        return dict(duplicate=True, row=item)
    verify_new(version, key, digest(raw), *_guard(), *lm.partitions(om.base(tag)))
    encoded = png(image)
    require(len(encoded) <= MAX_BYTES, "去除图片元数据后超过 12 MB。请缩小图片再上传。")
    require(not dashboard.active_process() and not local_train.active(), "训练正在使用显卡，请稍后再识别。")
    with exclusive("gpu"):
        result = (predict or infer)(version, image, raw)
    require(result["version"] == version.key, "识别返回了其他模型的结果。")
    code = "U-" + key[:8].upper()
    record = dict(code=code, name=clean_name(filename, code+".png"), created=stamp(), pixel=key,
                  original=digest(raw), image=digest(encoded), width=image.width, height=image.height,
                  seal=version.seal, prediction=result, deployment=deployment)
    store(path/"image.png", encoded)
    save(path/"scan.json", record)
    return dict(duplicate=False, row=view(path))


def report(tag, key, kind, correction, revision, *, online=None):
    path = ticket(area(tag), key)
    item = view(path)
    require(kind in quality.NAMES and isinstance(correction, str), "请选择核验结果。")
    correction = correction.strip()
    require(not correction or valid_amount(correction), "实付金额请填写两位小数，例如 3.90。")
    pred = item["prediction"]
    require(bool(pred["lines"]) == (kind != "miss"), "没有金额框请选漏检，已有框请核对位置和读数。")
    if kind == "correct":
        require(pred["amount"] and not correction, "请确认检出了有效金额，正确时无需改写。")
    if kind == "wrong_text":
        require(not correction or correction != pred["amount"], "更正金额和原读数相同，请核对是否框错行。")
    if item["kind"] == kind and item["correction"] == correction:
        return item
    require(item["state"] in ("unchecked", "checked"), "已送标的反馈保留原记录，请到标注平台修改。")
    require(item["revision"] == revision, "另一页面已更新此票，请刷新核对。")
    record = dict(kind=kind, correction=correction, at=stamp(), scan=sha(path/"scan.json"),
                  previous=revision)
    if online:
        require(online["version"] == pred["version"], "线上请求与已核验版本不一致。")
        record["online"] = online
    save(path/"history"/(digest(encode(record))+".json"), record)
    save(path/"feedback.json", record, replace=True)
    return view(path)


def export_csv(tag):
    buf = io.StringIO(newline="")
    sheet = csv.writer(buf)
    sheet.writerow(["用户票号","文件名","模型版本","模型金额","模型框 xyxy","检测分数","识别耗时 ms",
                    "人工核验","用户更正","状态","标注任务","正式金额","正式框 xyxy","复核结论",
                    "框 IoU","像素指纹","识别时间 UTC","上报部署号","线上请求编号","演示票编号",
                    "送标预标注版本","预标金额","预标框 xyxy"])
    for r in listing(tag)["rows"]:
        p = quality.raw_prediction(r["prediction"])
        a, v, entry = r["label"], r["verdict"] or {}, r["online"] or {}
        alternate = r["candidates"].get(r["prelabel_model"])
        suggested = quality.raw_prediction(alternate["prediction"]) if alternate else p
        amount = suggested["amount"] if alternate else r["correction"] or p["amount"]
        name = r["name"]
        if name.lstrip().startswith(("=", "+", "-", "@")):
            name = "'" + name
        sheet.writerow([r["code"], name, p["version"], p["amount"], " ".join(map(str,p["box"] or [])),
                        p["score"], r["prediction"]["ms"], quality.NAMES.get(r["kind"],""), r["correction"],
                        STATES[r["state"]], r["task"], a.get("amount","")," ".join(map(str,a.get("box",[]))),
                        quality.NAMES.get(v.get("kind"),""), v.get("iou",""), r["key"], r["at"],
                        entry.get("deployment",""),entry.get("id",""),entry.get("demo",""),
                        suggested["version"],amount," ".join(map(str,suggested["box"] or []))])
    return buf.getvalue().encode("utf-8-sig")

