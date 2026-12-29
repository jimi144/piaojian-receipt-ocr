"""复核交替计时原始记录，输出每个已验收模型一行的轻量化对比。"""
import csv
import io

from common import require, sha, store
import online_models as models


def verified(tag):
    from online_bench import summarize
    record = models.proof(tag)
    package = models.package(tag)
    for name, expected in record["code"].items():
        path = package/"source"/name
        require(path.resolve().is_relative_to((package/"source").resolve()) and sha(path) == expected,
                "导出或评估代码副本与实测记录不一致。")
    rows = record["rows"]
    files = {d["file"]:d["amount"] for d in models.dev_rows()}
    for key, ident in (("full",tag),("half",models.HALF+tag)):
        version = models.resolve(ident)
        samples = rows[key]
        require({r["file"]:r["expected"] for r in samples} == files and len(samples) == len(files)
                and all(len(r["ms"]) == len(r["crop_ms"]) == record["repeats"] for r in samples),
                "开发样本或原始计时数量不符。")
        require(record[key] == summarize(version,samples,record["full"]["map50"])
                and sha(version.detector) == record["detector_sha"], "原始计时或权重与汇总值不一致。")
    first = {r["file"]:r for r in rows["full"]}
    require(record["same_boxes"] and all(first[r["file"]]["box"] == r["box"] for r in rows["half"])
            and record["same_amounts"] == sum(first[r["file"]]["amount"] == r["amount"] for r in rows["half"]),
            "定位框或金额一致性统计异常。")
    return record


def summary():
    buf = io.StringIO(newline="")
    out = csv.writer(buf)
    out.writerow(["原版","轻量版","验证票数","每版每票计时次数","原版 MB","轻量版 MB","总大小减少 %",
                  "原版整票 P50 ms","轻量版整票 P50 ms","P50 变化 ms","原版整票 P95 ms","轻量版整票 P95 ms",
                  "原版联合正确张数","轻量版联合正确张数","两版输出一致张数（含漏检）","检测 mAP@0.5",
                  "原版金额正确张数","轻量版金额正确张数","原版 OCR MB","轻量版 OCR MB",
                  "原版 OCR P50 ms","轻量版 OCR P50 ms","原版 OCR P95 ms","轻量版 OCR P95 ms",
                  "原版准入（历史模型用归档值）","轻量版准入","设备","实测时间 UTC","明细位置（相对 online 目录）"])

    def gate(name):
        result = models.assessment(name)
        return "通过" if result["eligible"] else "、".join(result["reasons"])

    for tag in models.titles():
        if not models.package(tag).exists():
            continue
        report = verified(tag)
        f,h = report["full"],report["half"]
        out.writerow([report["source"],report["lite"],f["n"],report["repeats"],f["bytes"]/1e6,h["bytes"]/1e6,
                      round(100*(1-h["bytes"]/f["bytes"]),3),f["p50"],h["p50"],round(h["p50"]-f["p50"],5),
                      f["p95"],h["p95"],f["joint"],h["joint"],report["same_amounts"],round(f["map50"],6),
                      f["exact"],h["exact"],f["ocr_bytes"]/1e6,h["ocr_bytes"]/1e6,
                      f["crop_p50"],h["crop_p50"],f["crop_p95"],h["crop_p95"],
                      gate(tag),gate(models.HALF+tag),report["device"],report["when"],f"packages/{tag}/report.json"])
    return buf.getvalue().encode("utf-8-sig")


if __name__ == "__main__":
    dest = models.ONLINE/"轻量化实测.csv"
    store(dest,summary(),replace=True)
    print(dest)
