"""自选回流。一个试用模型一个独立标注项目，经 Label Studio 公开 API 送标和回读。"""
import base64
import io
import secrets
from PIL import Image

from common import (SANDBOX, digest, encode, picture, pixel, read, require, save, sha,
                    stamp, store, valid_amount)
import labels
import online_models as om
import quality
from user_trials import area, ticket, feedback, photo, prelabel_choice, scan_record, view


def project(root, create):
    identity = root/"workspace.json"
    if not identity.is_file():
        require(create, "尚未选择送标的小票。")
        save(identity, dict(id=secrets.token_hex(6)))
    title = ("QA " if SANDBOX else "") + "用户测试 " + root.name[:12] + " · " + read(identity)["id"]
    file = root/"project.json"
    if file.exists():
        pid = read(file)["id"]
    else:
        require(create, "请先发送勾选的样本。")
        page, ids = 1, []
        while True:
            result = labels.request("GET", f"projects/?page_size=100&page={page}")
            ids += [p["id"] for p in result["results"] if p["title"] == title]
            if not result.get("next"):
                break
            page += 1
        require(len(ids) <= 1, "有多个同名项目，请核对标注平台。")
        pid = ids[0] if ids else labels.request("POST", "projects/", json=dict(
            title=title, label_config=labels.CONFIG, show_collab_predictions=True))["id"]
    info = labels.request("GET", f"projects/{pid}/")
    require(info["id"] == pid and info["title"] == title and type(pid) is int,
            "标注服务返回了其他项目。")
    save(file, dict(id=pid, title=title, host=labels.HOST))
    return pid


def suggestion(scan, human, width, height, assistant=None):
    """辅助模型提供它自己的框和金额。原用户更正仍显示在标注员提示中。"""
    pred = quality.raw_prediction((assistant or scan)["prediction"])
    result = []
    if pred["box"]:
        x, y, r, b = pred["box"]
        value = dict(x=x*100/scan["width"], y=y*100/scan["height"],
                     width=(r-x)*100/scan["width"], height=(b-y)*100/scan["height"],
                     rotation=0, rectanglelabels=["paid_amount"])
        result.append(dict(id="area1", from_name="box", to_name="pic", type="rectanglelabels",
                           original_width=width, original_height=height, image_rotation=0, value=value))
    correction = "" if assistant else human["correction"]
    amount = correction or pred["amount"]
    if valid_amount(amount):
        result.append(dict(id="text1", from_name="amount", to_name="pic", type="textarea",
                           value=dict(text=[amount])))
    if not result:
        return None
    version = pred["version"] + ("+user" if correction else "")
    item = dict(model_version=version, result=result)
    if pred["score"] is not None:
        item["score"] = pred["score"]
    return item


def pack(path, pid):
    record = scan_record(path)
    human = feedback(path)
    preview = path/"preview.jpg"
    if not preview.exists():
        im = picture(photo(path).read_bytes())
        require(pixel(im) == path.name, "源图与预测不一致。")
        store(preview, labels.representation(im)[0])
    data = preview.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        w, h = image.size
        image.verify()
    assistant = prelabel_choice(path, record)
    pred = suggestion(record, human, w, h, assistant)
    info = dict(pixel=path.name, digest=digest(data), width=w, height=h, project=pid,
                scan=human["scan"], feedback=sha(path/"feedback.json"),
                prelabel=pred["model_version"] if pred else None)
    if assistant:
        info["assistant"] = assistant
    save(path/"submission.json", dict(link=info, prediction=pred))
    hint = "用户核验为“" + quality.NAMES[human["kind"]] + "”。"
    if assistant:
        hint += "当前预标注来自 "+assistant["model"]+"，请核对金额框和读数。"
    else:
        hint += ("请补画实付金额框。" if human["kind"] == "miss" else "请检查实付数字所在行。")
    if human["correction"]:
        hint += " 用户更正为 " + human["correction"] + "，请再次核对。"
    task = dict(data=dict(key=path.name, image="data:image/jpeg;base64," + base64.b64encode(data).decode(),
                          hint=hint, source="user_test", scan=info["scan"], code=record["code"],
                          sha256=info["digest"], feedback=info["feedback"]))
    if pred:
        task["predictions"] = [pred]
    return task, info


def selected(tag, keys):
    require(isinstance(keys, list) and 1 <= len(keys) <= 500 and all(isinstance(k, str) for k in keys)
            and len(set(keys)) == len(keys), "请勾选 1 至 500 张不同的小票。")
    root = area(tag)
    version = om.resolve(tag)
    paths = [ticket(root, k) for k in sorted(keys)]
    for path in paths:
        scan = scan_record(path)
        require(scan["prediction"]["version"] == version.key and scan["seal"] == version.seal,
                "选中的小票与试用模型不匹配。")
    return root, paths


def send(tag, items):
    require(isinstance(items, list) and all(isinstance(r, dict) for r in items), "请重新选择回流票。")
    root, paths = selected(tag, [r.get("key") for r in items])
    revisions = {r["key"]:r.get("revision") for r in items}
    for path in paths:
        row = view(path)
        require(row["kind"] and row["revision"] == revisions[path.name],
                "有小票尚未核验或已被修改，请刷新后重新选择。")
    pid = project(root, True)
    remote = labels.index(pid)
    # 每小批单独发送。上一次请求超时时先查已导入的票，重试不会重新建任务。
    pending = []
    meta = {}
    for path in paths:
        task, info = pack(path, pid)
        meta[path.name] = info
        if path.name not in remote:
            require(not (path/"task.json").exists(), "原标注任务已移除，请检查标注项目。")
            if pending and (len(pending) >= 3 or sum(len(t["data"]["image"]) for t in pending)
                            + len(task["data"]["image"]) > 1900000):
                labels.request("POST", f"projects/{pid}/import", json=pending)
                pending = []
            pending.append(task)
    if pending:
        labels.request("POST", f"projects/{pid}/import", json=pending)
        remote = labels.index(pid)
    for path in paths:
        require(path.name in remote, "有票尚未导入完成，请重试送标。")
        obj = remote[path.name]
        link = dict(meta[path.name], id=obj["id"])
        labels.check_task(obj, link)
        require(obj["data"].get("feedback") == link["feedback"], "平台任务的反馈版本与送标时不一致。")
        require(not link["prelabel"] or obj["total_predictions"] >= 1, "平台未保留预标注。")
        save(path/"task.json", link)
    return dict(project=pid, count=len(paths))


def pull_one(path, pid):
    require((path/"task.json").exists(), "有小票尚未送标。")
    link = read(path/"task.json")
    saved = read(path/"submission.json")
    require(link == dict(saved["link"], id=link["id"]) and link["project"] == pid and
            link["scan"] == sha(path/"scan.json") and link["feedback"] == sha(path/"feedback.json"),
            "本地反馈、识别快照或标注版本不一致。")
    task = labels.request("GET", f'tasks/{link["id"]}/')
    labels.check_task(task, link)
    record = scan_record(path)
    try:
        pred = saved["prediction"]
        stored = task.get("predictions") or []
        require((not pred and not stored) or (pred and any(
            p.get("model_version") == pred["model_version"] and p.get("result") == pred["result"] for p in stored)),
            "平台预标注与送标快照不一致。")
        require(task["data"].get("feedback") == link["feedback"], "标注服务上的反馈已变化。")
        require(not task.get("drafts"), "仍有未提交的草稿，请在标注平台提交。")
        accepted = [v for v in task["annotations"] if v.get("completed_by") and v.get("result")
                    and not v.get("was_cancelled") and not v.get("skipped")]
        result = dict(state="pending")
        if accepted:
            annotation = max(accepted, key=lambda r:(r.get("updated_at") or "", r["id"]))
            label = labels.parse(annotation, link, record)
            verdict = quality.compare(quality.raw_prediction(record["prediction"]), label)
            result = dict(state="ready", label=label, verdict=verdict)
    except (ValueError, KeyError, IndexError, TypeError) as e:
        result = dict(state="invalid", reason=str(e) if isinstance(e, ValueError) else "标注格式有误。")
    save(path/"review.json", dict(result, checked_at=stamp(), link=sha(path/"task.json")), replace=True)
    return result


def sync(tag, keys):
    root, paths = selected(tag, keys)
    pid = project(root, False)
    results = [pull_one(path, pid) for path in paths]
    return dict(total=len(paths), ready=sum(r["state"] == "ready" for r in results),
                invalid=sum(r["state"] == "invalid" for r in results))

