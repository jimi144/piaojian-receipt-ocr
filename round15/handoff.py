"""只读核对每次模型交接。旧实验的归属由已封存的清单决定，禁止回填历史选样。"""
import base64
import csv
import io
import json

from common import ARMS, ROOT, MODELS, RUN, SETS, SEED, name_for, read, require, sha
from intake import folder, policy, scan_path
from quality import NAMES, raw_prediction, compare


def check_arm(n, arm, spec, result, previous, chosen, labels):
    tag, parent = name_for(n, arm), name_for(n-1, arm)
    dest = SETS/spec["dataset"]
    require(spec["tag"] == tag and spec["parent"] == parent
            and spec["dataset"] == tag+"-"+spec["manifest"][:16]
            and spec["parent_seal"] == sha(RUN/parent/"sealed.json")
            and result["models"][tag]["seal"] == sha(RUN/tag/"sealed.json")
            and spec["manifest"] == sha(dest/"manifest.json")
            and spec["provenance"] == sha(dest/"provenance.json"), "模型与数据版本不对应。")
    model, start = read(RUN/tag/"sealed.json"), read(RUN/parent/"sealed.json")
    det, ocr = read(MODELS/tag/"metadata.json"), read(MODELS/tag/"ocr/metadata.json")
    require(model["parent"] == parent and model["manifest"] == det["manifest"] == ocr["manifest"] == spec["manifest"]
            and model["initial_detector"] == det["initial"] == start["entry"]["detector"]
            and model["initial_head"] == ocr["initial_head_sha256"] == start["head"], "微调起点校验失败。")
    rows, provenance = read(dest/"manifest.json"), read(dest/"provenance.json")
    added = rows[len(previous):]
    require(rows[:len(previous)] == previous and provenance["previous"] == start["manifest"]
            and not provenance["locked_test_used"] and len(added) == len(chosen)
            and len({r["sha256"] for r in rows}) == len(rows), "累计数据与本组上轮记录不一致。")
    ids = set()
    for r in added:
        info = provenance["sources"][r["file"]]
        key = info["pixel"]
        gold = labels[key]
        require(r["split"] == "train" and info["round"] == n and info["annotation"] == gold["annotation"]
                and r["box"] == gold["box"] and r["amount"] == gold["amount"], "入训框或金额与正式提交不一致。")
        ids.add(key)
    count = sum(r["split"] == "train" for r in rows)
    require(ids == set(chosen) and count == spec["train"] == model["train"] == det["train"] == ocr["train"]
            and len(rows)-count == spec["val"] == 6, "入训票数或固定验证分区异常。")
    return rows, dict(parent=parent, version=tag, parent_id=start["entry"]["id"], id=model["entry"]["id"],
                      train=count, added=len(added), dataset=spec["dataset"], manifest=spec["manifest"])


def history():
    """每个反馈只出现一次。仅两组都未使用的报错票可以算尚未使用的历史候选。"""
    initial = read(SEED/"manifest.json")
    previous = {a: initial for a in ARMS}
    transitions, events, seen = [], [], set()
    for n in range(1, policy()["rounds"]+1):
        src, job = folder(n), RUN/f"n{n}"
        if not (job/"result.json").is_file():
            break
        result, plan = read(job/"result.json"), read(job/"plan.json")
        require(result["round"] == plan["round"] == n and result["plan"] == sha(job/"plan.json")
                and not plan["locked_test_used"] and plan["initial"] == sha(SEED/"manifest.json")
                and plan["selection"] == sha(src/"selection.json") and plan["labels"] == sha(src/"labels.json")
                and plan["quality"] == sha(src/"quality/sealed.json"), "历史数据未通过交接核对。")
        require(result["evaluation"] == sha(job/"evaluation.json"), "模型验证记录与完成记录不一致。")
        validation = read(job/"evaluation.json")
        require(validation["split"] == "val" and not validation["locked_test_used"], "验证分区记录异常。")
        if n>1:
            advance = read(folder(n-1)/"advance.json")
            require(advance["next_round"] == n and advance["result"] == sha(RUN/f"n{n-1}/result.json"),
                    "上一轮的结果与交接记录不一致。")
        selection = read(src/"selection.json")
        manual = read(src/"labels.json")["labels"]
        audit = read(src/"quality/sealed.json")["rows"]
        arms = {}
        for a in ARMS:
            previous[a], arms[a] = check_arm(n, a, plan["schedule"][name_for(n,a)], result, previous[a],
                                             selection["arms"][a], manual)
            metrics = validation["models"][arms[a]["version"]]
            require(metrics["id"] == arms[a]["id"], "验证版本错位。")
            arms[a].update(gate=metrics["gate_failures"], deployed=result["deployed"])
        require(len(audit) == len(selection["window"]) and {r["pixel"] for r in audit}
                == {r["pixel"] for r in selection["window"]}, "候选票与核验记录不一致。")
        batch = []
        for t in audit:
            key = t["pixel"]
            groups = [a for a in ARMS if key in selection["arms"][a]]
            require(key not in seen and t["arms"] == groups and bool(groups) == (key in manual)
                    and all(t[k]["version"] == arms[a]["parent"]+"@"+arms[a]["parent_id"]
                            for a,k in (("feedback","model"),("random","control"))), "重复票面、预测版本或分组错误。")
            scan = scan_path(n,key)
            require(t["scan"]==sha(scan) and t["report"]==sha(src/"feedback"/(key+".json")),
                    "原始预测或上报记录无法核对。")
            original = read(scan)
            require(original["code"]==t["code"] and original["pixel"]==key
                    and raw_prediction(original["feedback"])==t["model"]
                    and raw_prediction(original["random"])==t["control"], "原始预测与记录不同。")
            if groups:
                require(manual[key]==t["manual"] and manual[key]["scan"]==t["scan"]
                        and compare(t["model"],manual[key])==t["model_review"]
                        and compare(t["control"],manual[key])==t["control_review"], "正式标注与复核记录不一致。")
            seen.add(key)
            pending = not groups and t["reported"] != "correct"
            batch.append(dict(n=n, code=t["code"], key=key, arms=groups, pending=pending, at=t["at"],
                              model=t["model"], reported=t["reported"], correction=t["correction"],
                              scan=t["scan"], report=t["report"], task=t.get("task"), project=t.get("project"),
                              control=t["control"], control_verified=t.get("control_review",{}).get("kind"),
                              final=manual.get(key,{}).get("amount"), verified=t.get("model_review",{}).get("kind")))
        transitions.append(dict(n=n, arms=arms, total=len(batch), errors=sum(r["reported"]!="correct" for r in batch),
                                approved=len(manual), pending=sum(r["pending"] for r in batch),
                                random_only=sum(r["arms"]==["random"] and r["reported"]!="correct" for r in batch),
                                reported=sum("feedback" in r["arms"] and r["reported"]!="correct" for r in batch),
                                confirmed=sum("feedback" in r["arms"] and r["verified"]!="correct" for r in batch)))
        events.extend(batch)
    return dict(rounds=transitions, events=events, total=len(events), pending=sum(t["pending"] for t in events),
                seed=sum(t["split"]=="train" for t in initial), val=sum(t["split"]=="val" for t in initial))


def export_trace(report):
    f = io.StringIO(newline="")
    writer = csv.writer(f)
    writer.writerow(["票号","预测模型","模型金额","上报类型","用户更正","标注任务","最终金额","复核结论",
                     "反馈组新增","随机组新增","反馈组后续保留","随机组后续保留","遗留报错","图像指纹","预测快照摘要"])
    for t in report["events"]:
        def later(arm):
            return " ".join("N"+str(r["n"]) for r in report["rounds"] if r["n"]>t["n"] and arm in t["arms"])
        writer.writerow([t["code"],t["model"]["version"],t["model"]["amount"],NAMES[t["reported"]],t["correction"],
                         t["task"],t["final"],NAMES.get(t["verified"],"未送标"),
                         *[int(a in t["arms"]) for a in ARMS], *[later(a) for a in ARMS],
                         int(t["pending"]),t["key"],t["scan"]])
    return f.getvalue().encode("utf-8-sig")


def page(*, offline=False):
    """网页和离线版使用同一份核对结果。只嵌入数值和版本记录，不内嵌原图。"""
    report = history()
    template = (ROOT/"handoff.html").read_text(encoding="utf8")
    if offline:
        css = (ROOT/"handoff.css").read_text(encoding="utf8")
        js = (ROOT/"handoff.js").read_text(encoding="utf8")
        template = template.replace('<link rel="stylesheet" href="/handoff.css">',f"<style>{css}</style>")
        template = template.replace('<script src="/handoff.js"></script>',f"<script>{js}</script>")
        template = template.replace('<a id="back" href="/">返回工作台</a>', '<span>离线快照</span>')
    encoded = json.dumps(report,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    return (template.replace("{{EXPORT}}",base64.b64encode(export_trace(report)).decode("ascii"))
            .replace("{{SNAPSHOT}}",encoded))


if __name__ == "__main__":
    (ROOT/"数据流转.html").write_text(page(offline=True),encoding="utf8")

