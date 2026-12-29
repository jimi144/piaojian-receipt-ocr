"""逐轮微调。两组都从各自上轮出发，训练和验证串行使用同一块显卡。"""
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import traceback

from common import (ROOT, RUN, SETS, WORK, MODELS, STATIC, DET, OCR, ARMS, SANDBOX,
                    read, save, sha, store, require, name_for, sealed, exclusive, stamp)
from intake import current, folder, policy
from protocol import prepare, training_input

STEPS={"prepare":"核对选样与人工提交","detector":"微调金额检测器","recognizer":"微调金额识别头",
       "ap":"验证检测框","infer":"验证整票读数与耗时","finish":"写入本轮记录","done":"两组训练完成"}


def mark(n,step,model="",status="running",error=""):
    record=dict(round=n,status=status,model=model,step=step,label=STEPS[step],message=error,
                process=os.getpid(),updated=stamp())
    save(RUN/f"n{n}"/"progress.json",record,replace=True)
    print(step,model,error,flush=True)


def call(n,env,script,*args):
    log=RUN/f"n{n}"/"training.log"
    with log.open("ab") as dst:
        dst.write(("\n"+stamp()+" "+script+" "+" ".join(args)+"\n").encode())
        dst.flush()
        proc=subprocess.run([env,"-B","-u",ROOT/script,*args],cwd=ROOT,stdout=dst,stderr=subprocess.STDOUT,
            env=dict(os.environ,PYTHONUTF8="1",PYTHONIOENCODING="utf-8",YOLO_OFFLINE="true"),
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    if proc.returncode:
        raise RuntimeError(f"训练步骤 {script} 未完成。请查看本轮 training.log 后重试。")


def check_model(tag):
    _,spec,path,parent=training_input(tag)
    sealed_model=sealed(tag)
    det=read(MODELS/tag/"metadata.json")
    ocr=read(MODELS/tag/"ocr/metadata.json")
    require(sealed_model["parent"]==spec["parent"] and
            det["manifest"]==ocr["manifest"]==spec["manifest"]==sealed_model["manifest"] and
            det["initial"]==sealed_model["initial_detector"]==parent["entry"]["detector"] and
            ocr["initial_head_sha256"]==sealed_model["initial_head"]==parent["head"] and
            det["init_check"]["matched"]==det["init_check"]["tensors"]>0 and
            det["changed_tensors"]>0 and ocr["matched_tensors"]==2 and ocr["weight_change_l2"]>0 and
            all(sha(MODELS/tag/f)==h for f,h in sealed_model["files"].items()),
            "父模型或子模型权重无法核实。")
    return sealed_model


def conclude(n):
    directory=RUN/f"n{n}"
    plan=read(directory/"plan.json")
    measured=read(directory/"evaluation.json")
    require(measured["plan"]==sha(directory/"plan.json") and measured["ap"]==sha(directory/"ap.json")
            and measured["n"]==6 and measured["split"]=="val" and not measured["locked_test_used"],
            "验证记录不匹配。")
    checked={}
    buf=io.StringIO(newline="")
    sheet=csv.writer(buf)
    sheet.writerow(["轮次","选样","从哪个模型继续","新模型","训练数","验证数","累计上传","累计候选新增","数据集",
          "清单摘要","代码摘要","mAP@0.5","金额正确","框和金额均正确","漏检","错框","框对字错",
          "新增正确","原本正确现出错","P50(ms)","P95(ms)","体积(MB)","准入检查"])
    for arm in ARMS:
        tag=name_for(n,arm)
        version=check_model(tag)
        m=measured["models"][tag]
        require(m["id"]==version["entry"]["id"] and m["parent"]==version["parent"],"验证信息不属于本模型。")
        totals=read(SETS/version["dataset"]/"provenance.json")["counts"]
        checked[tag]=dict(seal=sha(RUN/tag/"sealed.json"),dataset=version["dataset"],counts=totals)
        sheet.writerow([n,"反馈" if arm=="feedback" else "随机",version["parent"],tag,m["train"],m["n"],
            totals.get("upload",0),totals.get("wildreceipt",0),version["dataset"],version["manifest"],
            plan["git"],round(m["map50"],5),m["exact"],m["joint"],m["miss"],m["location"],m["read"],
            m["gained"],m["lost"],round(m["p50"],3),round(m["p95"],3),round(m["bytes"]/1e6,4),
            "、".join(m["gate_failures"]) or "符合验证条件，仅供独立试用"])
    ledger=store(directory/"ledger.csv",buf.getvalue().encode("utf-8-sig"))
    save(directory/"result.json",dict(round=n,plan=measured["plan"],models=checked,ledger=ledger,
         evaluation=sha(directory/"evaluation.json"),deployed=False,sandbox=bool(SANDBOX)))


def train(n):
    require(n==current(),"当前轮次有变化。")
    directory=RUN/f"n{n}"
    if (directory/"result.json").is_file():
        return
    with exclusive("gpu"):
        step,model="prepare",""
        try:
            mark(n,step)
            plan=prepare(n)
            for arm in ARMS:
                model=name_for(n,arm)
                training_input(model)
                if not (MODELS/model/"metadata.json").exists():
                    step="detector"
                    mark(n,step,model)
                    call(n,DET,"detector.py",model)
                if not (RUN/model/"sealed.json").exists():
                    step="recognizer"
                    mark(n,step,model)
                    call(n,OCR,"recognizer.py",model)
                check_model(model)
            model=""
            for step,env,out in [("ap",DET,"ap.json"),("infer",OCR,"evaluation.json")]:
                if not (directory/out).exists():
                    mark(n,step)
                    call(n,env,"validate.py",step,str(n))
            step="finish"
            mark(n,step)
            conclude(n)
            mark(n,"done",status="done")
        except Exception as error:
            with (directory/"training.log").open("a",encoding="utf8") as dst:
                traceback.print_exc(file=dst)
            info=str(error) if type(error) in (ValueError,RuntimeError) else "训练未完成，请查看本轮日志。"
            mark(n,step,model,status="failed",error=info[:180])
            raise


def advance(n):
    require(n<policy()["rounds"],"第三轮已是本次对照实验的最后一轮。")
    require(n==current(),"当前试用轮次已变化。")
    directory=RUN/f"n{n}"
    result=read(directory/"result.json")
    require(result["round"]==n and result["evaluation"]==sha(directory/"evaluation.json") and
            result["plan"]==sha(directory/"plan.json") and result["ledger"]==sha(directory/"ledger.csv"),
            "尚未完成本轮评估或文件发生变化。")
    for a in ARMS:
        tag=name_for(n,a)
        require(result["models"][tag]["seal"]==sha(RUN/tag/"sealed.json"),"模型版本已变化。")
        sealed(tag)
    save(folder(n)/"advance.json",dict(round=n,next_round=n+1,result=sha(directory/"result.json"),
        mode="isolated_trial",at=stamp()))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("请不要关闭训练校验。")
    train(int(sys.argv[1]))

