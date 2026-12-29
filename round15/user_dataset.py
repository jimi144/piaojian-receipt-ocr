"""将用户勾选的正式标注转为可复用的本地快照。这里不启动训练。"""
from pathlib import Path
import tempfile

from common import (MAX_BYTES, digest, encode, picture, pixel, png, read, require,
                    save, sha, stamp, store)
import local_data as ld
import local_models as lm
import online_models as om
from user_review import project, pull_one, selected
from user_trials import feedback, photo, scan_record, verify_new


def build(tag, choices, include_train):
    require(type(include_train) is bool, "请确认是否保留上轮训练票。")
    require(isinstance(choices, list) and all(isinstance(c, dict) for c in choices), "请选择复核结果。")
    root, paths = selected(tag, [item.get("key") for item in choices])
    expected = {item["key"]:item.get("label_id") for item in choices}
    version = om.resolve(tag)
    source = om.base(tag)
    parent = lm.resolve(source)
    pid = project(root, False)
    blocked, fixed = ld.protection()
    train, val = lm.partitions(source)
    reviewed = []
    for path in paths:
        scan = scan_record(path)
        require(expected[path.name], "请先同步已正式提交的标注。")
        verify_new(version, path.name, scan["original"], blocked, fixed, train, val)
        # 在生成快照的时刻再回读，拒绝草稿、跳过、撤销和用户没核对过的新标注。
        review = pull_one(path, pid)
        require(review["state"] == "ready", scan["code"] + " 尚无有效的正式标注，请先同步。")
        require(review["label"]["result_sha"] == expected[path.name], "标注已更新，请先刷新，核对新金额后再选。")
        reviewed.append((path, scan, review))

    ld.DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ld.DATA, prefix="feedback-") as temp:
        dest = Path(temp)/"data"
        rows, seen = [], set()

        def add(row, raw):
            require(digest(raw) == row["sha256"], "原始样本与版本记录不一致。")
            im = picture(raw)
            key = pixel(im)
            require(key not in seen and row.get("pixel", key) == key, "回流样本与所选数据重复或像素已变。")
            seen.add(key)
            require({key, row["sha256"]}.isdisjoint(blocked), "训练快照含有测试票。")
            if row["split"] == "train":
                require(key not in fixed and key not in val, "不能把验证票转入训练集。")
            data = raw if row.get("pixel") else png(im)
            require(len(data) <= MAX_BYTES, "样本过大，无法生成训练快照。")
            file = key + ".png"
            store(dest/"originals"/file, data)
            rows.append(dict(row, file=file, name=row.get("name", row.get("file", file)),
                             width=im.width, height=im.height, pixel=key, sha256=digest(data),
                             source_sha256=row.get("source_sha256",row["sha256"])))

        # 回流样本排在前面，方便在训练页直接检查新增的几张图和最终金额框。
        for path, scan, review in reviewed:
            verdict = review["verdict"]
            label = review["label"]
            user = feedback(path)
            trace = dict(version=version.key, scan=user["scan"], kind=user["kind"],
                         corrected=user["correction"], feedback=sha(path/"feedback.json"),
                         prediction=scan["prediction"], verdict=verdict, label=label)
            if user.get("online"):
                trace["online"] = user["online"]
            # 辅助预标注单独追溯，不改动原预测、正式标签或微调父版本。
            assistant = read(path/"task.json").get("assistant")
            if assistant:
                trace["assistant"] = assistant
            row = dict(name=scan["code"]+" · "+scan["name"], split="train", pixel=scan["pixel"],
                       sha256=scan["image"], source_sha256=scan["original"], box=label["box"],
                       amount=label["amount"], review=trace)
            add(row, photo(path).read_bytes())
        for row, path in lm.source_rows(source):
            if include_train or row["split"] == "val":
                add(row, path.read_bytes())
        n = sum(r["split"] == "train" for r in rows)
        require(0 < n < len(rows), "缺少训练票或独立验证票。")
        boxes, amounts = all(r["box"] for r in rows), all(r["amount"] for r in rows)
        require(boxes or amounts, "原数据集标注不完整。")
        mode = "both" if boxes and amounts else "detector" if boxes else "ocr"
        title = om.title(tag)
        note = f"本轮新增 {len(paths)} 张人工复核票，保留 {n-len(paths)} 张原训练票，沿用 {len(rows)-n} 张验证票。"
        warnings = [note]
        if mode != "both":
            warnings.append("原数据标签仅支持"+ld.MODES[mode]+"，另一部分继承起始模型。")
        if n < 5:
            warnings.append("训练样本不足 5 张，适合流程演示。")
        if tag != source:
            warnings.append("半精度版的反馈保留原预测，微调从对应的原精度训练权重继续。")
        origin = dict(tag=source, origin_tag=tag, train_version=parent.key, version=version.key, seal=version.seal, project=pid,
                      count=len(paths), include_train=include_train, keys=[p.name for p in paths])
        meta = dict(name=f"{title} · 回流 {len(paths)} 张", samples=rows, train=n, val=len(rows)-n,
                    mode=mode, warnings=warnings, return_from=origin)
        key = digest(encode(meta))[:24]
        save(dest/"data.json", meta)
        try:
            dest.rename(ld.DATA/key)
        except OSError:
            if not (ld.DATA/key/"data.json").is_file() or ld.dataset(key)[1] != meta:
                raise
        result = dict(id=key, tag=tag, added=len(paths), train=n, val=len(rows)-n, mode=mode,
                      keys=origin["keys"], name=meta["name"])
        status = root/"datasets"/(key+".json")
        if not status.exists():
            save(status, dict(result, created=stamp()))
        return result

