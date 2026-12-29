"""新项目只通过公开 API 与 Label Studio 交互。仅正式提交的标注可以进入训练清单。"""
import base64
from contextlib import closing
import io
import math
import os
from pathlib import Path
import re
import secrets

import httpx
import quality
from PIL import Image, ImageOps

from common import (ORIGIN, SANDBOX, WORK, read, save, sha, store, pixel, stamp, require, digest,
                    validate_box, valid_amount, encode)
from intake import folder, scan_record, preview, image_for, identities, KINDS

HOST="http://127.0.0.1:"+("8092" if SANDBOX else "8091")
ACCOUNT=WORK/"qa-login.json" if SANDBOX else ORIGIN/"data/ls-login.json"
_client=None
CONFIG="""<View>
<Header value="确认合计行，仅框选实付数字，不含币种。提交前核对下方两位小数金额。"/>
<Header value="$hint" size="4"/>
<Image name="pic" value="$image"/>
<RectangleLabels name="box" toName="pic" canRotate="false">
<Label value="paid_amount" background="#009174"/></RectangleLabels>
<TextArea name="amount" toName="pic" rows="1" maxSubmissions="1" required="true"/>
</View>"""


def request(method,path,**kwargs):
    global _client
    if not ACCOUNT.exists():
        raise RuntimeError("标注账号尚未配置。")
    try:
        if _client is None:
            _client=httpx.Client(timeout=(4,60),trust_env=False)
        r=_client.request(method,HOST+"/api/"+path,
                        headers={"Authorization":"Token "+read(ACCOUNT)["user_token"]},**kwargs)
    except httpx.HTTPError:
        raise RuntimeError("标注服务未连接。请启动标注平台，再点同步。") from None
    if r.status_code in (401,403):
        raise RuntimeError("标注平台登录已失效，请检查本机账号。")
    if r.is_error:
        raise RuntimeError("标注服务暂时无法同步，HTTP "+str(r.status_code))
    return r.json()


def project(n):
    """每轮独立项目。网络超时后先查标题，禁止把任务发往原来任一标注项目。"""
    marker=WORK/"workspace.json"
    if not marker.exists():
        save(marker,dict(id=secrets.token_hex(5)))
    title=("QA " if SANDBOX else "")+f"三轮选样 N{n} · "+read(marker)["id"]
    here=folder(n)/"project.json"
    if here.is_file():
        pid=read(here)["id"]
    else:
        page=1
        ids=[]
        while True:
            result=request("GET",f"projects/?page_size=100&page={page}")
            ids.extend(p["id"] for p in result["results"] if p["title"]==title)
            if not result.get("next"):
                break
            page+=1
        require(len(ids)<=1,"同名项目不唯一，请检查标注服务。")
        pid=ids[0] if ids else request("POST","projects/",json=dict(
            title=title,label_config=CONFIG,show_collab_predictions=True))["id"]
    info=request("GET",f"projects/{pid}/")
    require(info["title"]==title and info["id"]==pid,"标注项目不属于当前新票副本。")
    save(here,dict(id=pid,title=title,host=HOST))
    return pid


def representation(im):
    # 仅压缩发给标注端的预览图。坐标以百分比返回，导出时恢复到当时的原图尺寸。
    im=im.copy()
    im.thumbnail((1900,1900),Image.Resampling.LANCZOS)
    buf=io.BytesIO()
    clean=Image.frombytes("RGB",im.size,im.tobytes())
    clean.save(buf,"JPEG",quality=95,subsampling=0,optimize=True)
    return buf.getvalue(),clean.size


def task(row):
    pid=row["pixel"]
    pred=row["feedback"]
    label=read(folder(row["round"])/"feedback"/(pid+".json"))
    # 两个 GPU 环境的 Pillow 小版本可能不同，重编码大图时字节不一定相同。
    # 封存首次实际上传的 JPEG。每次仍校验原图、预览摘要、原始快照及服务器实际内容。
    im=image_for(row)
    preview_dir=folder(row["round"])/"previews"
    path=preview_dir/(pid+".jpg")
    proof=preview_dir/(pid+".json")
    if not path.is_file():
        jpg,_=representation(im)
        store(path,jpg)
    jpg=path.read_bytes()
    with Image.open(io.BytesIO(jpg)) as saved:
        w,h=saved.size
        saved.verify()
    save(proof,dict(scan=label["scan"],source=row["saved"],sha256=digest(jpg),width=w,height=h))
    basis=pred["version"]
    box=pred["lines"][0]["box"] if pred["lines"] else None
    score=pred["lines"][0]["score"] if box else None
    amount=pred["amount"]
    hint="模型原始建议，请核对实付行和数字。"
    # 只有用户已经完成反馈后，才允许用公开标注帮忙补框。原始漏检记录始终不变。
    if row["source"]=="wildreceipt" and label["kind"] in ("miss","wrong_box","wrong_text"):
        public=identities()[1][pid]
        basis="WildReceipt-train-reference"
        box,amount,score=public["box"],public["amount"],None
        hint="此框为公开数据参考，非模型结果，请以票面为准。"
    elif not box:
        hint="模型漏检。选择 paid_amount，框选合计数字，再填写两位小数。"
    if label["correction"] and label["kind"]!="correct":
        amount=label["correction"]
        hint+=" 用户填入金额 "+amount+"，请再次核对。"
        basis+="+review"
    data=dict(image="data:image/jpeg;base64,"+base64.b64encode(jpg).decode("ascii"),key=pid,
              code=row["code"],source=row["source"],hint=hint,scan=label["scan"],sha256=digest(jpg))
    out=dict(data=data)
    result=[]
    if box:
        x,y,r,b=box
        val=dict(x=100*x/row["width"],y=100*y/row["height"],
                 width=100*(r-x)/row["width"],height=100*(b-y)/row["height"],
                 rotation=0,rectanglelabels=["paid_amount"])
        result.append(dict(id="area1",from_name="box",to_name="pic",type="rectanglelabels",
                           original_width=w,original_height=h,image_rotation=0,value=val))
    if valid_amount(amount):
        result.append(dict(id="text1",from_name="amount",to_name="pic",type="textarea",value=dict(text=[amount])))
    if result:
        prediction=dict(model_version=basis,result=result)
        if score is not None:
            prediction["score"]=score
        out["predictions"]=[prediction]
    suggestion_sha=quality.suggestion(row["round"],row,prediction if result else None,
                                      basis if result else None,box,amount)
    return out,dict(pixel=pid,digest=data["sha256"],width=w,height=h,
                    suggestion_sha=suggestion_sha,prelabel=basis if result else None,scan=data["scan"])


def index(pid):
    out={}
    page=1
    while True:
        data=request("GET",f"tasks/?project={pid}&fields=all&page_size=4&page={page}"
                           "&include=id,project,data,total_predictions")
        for row in data["tasks"]:
            key=row["data"].get("key")
            require(row["project"]==pid and type(key)==str and key not in out,"标注任务重复或属于其他项目。")
            out[key]=row
        if len(out)==data["total"]:
            return out
        require(data["tasks"] and len(out)<data["total"],"标注任务分页不完整。")
        page+=1


def check_task(task_record,link):
    data=task_record["data"]
    require(task_record["id"]==link["id"] and task_record["project"]==link["project"] and
            data["key"]==link["pixel"] and data["scan"]==link["scan"],"标注任务或识别批次不一致。")
    encoded=data["image"]
    require(encoded.startswith("data:image/jpeg;base64,") and
            digest(base64.b64decode(encoded.split(",",1)[1],validate=True))==link["digest"]==data["sha256"],
            "标注图片已变化，请核对任务。")


def add_tasks(n,keys):
    """确认两组名单后只给并集建任务，每张票仅需复核一次。"""
    keys=sorted(set(keys))
    if not keys:
        return
    # 先写满 30 张的核验记录并冻结分组，再接触标注服务。重试只允许原名单。
    quality.capture(n,freeze=True)
    require(set(keys)==set(preview(n)["members"]),"只能发送已选定的本轮任务。")
    root=folder(n)/"tasks"
    pid=project(n)
    current=index(pid)
    missing=[]
    meta={}
    for key in keys:
        item,info=task(scan_record(n,key))
        meta[key]=info
        if key not in current:
            require(not (root/(key+".json")).exists(),"原任务不再存在，请在标注平台检查。")
            missing.append(item)
    groups=[]
    for item in missing:
        if not groups or len(groups[-1])==3 or (
            sum(len(t["data"]["image"]) for t in groups[-1])+len(item["data"]["image"])>1900000):
            groups.append([])
        groups[-1].append(item)
    for group in groups:
        # 写请求若超时，重试由下一次同步先查已存在的任务，避免重复导入。
        request("POST",f"projects/{pid}/import",json=group)
    if missing:
        current=index(pid)
    for key in keys:
        require(key in current,"待标注任务尚未导入完成，请再点一次同步。")
        item=current[key]
        link=dict(meta[key],id=item["id"],project=pid)
        check_task(item,link)
        if link["prelabel"] is not None:
            require(item["total_predictions"]>=1,"标注平台未保留预标注。")
        path=root/(key+".json")
        if path.exists():
            old=read(path)
            check_task(item,old)
            require(old==link,"任务的预标注与上次发送记录不一致。")
        else:
            save(path,link)


def parse(annotation,link,scan):
    result=annotation["result"]
    boxes=[v for v in result if v.get("type")=="rectanglelabels"]
    texts=[v for v in result if v.get("type")=="textarea"]
    require(len(boxes)==len(texts)==1 and len(result)==2,"需要且只允许一个金额框和一条金额。")
    rect,field=boxes[0],texts[0]
    require(rect.get("from_name")=="box" and field.get("from_name")=="amount" and
            rect.get("to_name")==field.get("to_name")=="pic","使用的标注模板有误。")
    values=field["value"]["text"]
    require(len(values)==1 and valid_amount(values[0].strip()),"请填写两位小数的实付金额。")
    amount=values[0].strip()
    v=rect["value"]
    require(not v.get("rotation") and not rect.get("image_rotation") and
            v["rectanglelabels"]==["paid_amount"] and rect.get("original_width")==link["width"] and
            rect.get("original_height")==link["height"], "请检查图片尺寸、标签和旋转角度。")
    x,y,a,b=[v[k] for k in ("x","y","width","height")]
    require(all(type(i) in (int,float) and math.isfinite(i) for i in [x,y,a,b])
            and min(x,y)>=-1e-6 and min(a,b)>0 and max(x+a,y+b)<=100.000001,"框超出图片或比例无效。")
    w,h=scan["width"],scan["height"]
    box=validate_box([round(x*w/100),round(y*h/100),round((x+a)*w/100),round((y+b)*h/100)],w,h)
    require(type(annotation.get("id"))==int,"标注未正式提交。")
    return dict(project=link["project"],task=link["id"],annotation=annotation["id"],
                prelabel=link["prelabel"],scan=link["scan"],amount=amount,box=box,pixel=scan["pixel"],
                annotated_at=annotation.get("updated_at"),result_sha=digest(encode(result)))


def sync(n):
    """每次以 API 中当前有效版本重算，草稿、取消、跳过的标注都不能通过。"""
    base=folder(n)
    require(not (base/"labels.json").exists(),"本轮标注已经封存。")
    frozen=(base/"selection.json").exists()
    selection=preview(n)
    require(frozen,"请先确认本轮的两组名单。")
    keys=selection["members"]
    if not keys:
        return {}
    add_tasks(n,keys)
    pid=read(base/"project.json")["id"]
    records={}
    # 逐个按任务 ID 读取正式标注，所有内容通过公开 API 获取。
    for key in keys:
        link=read(base/"tasks"/(key+".json"))
        require(link["project"]==pid,"标注项目变化。")
        response=request("GET",f'tasks/{link["id"]}/')
        check_task(response,link)
        try:
            quality.verify_remote(n,key,link,response)
        except ValueError as exc:
            records[key]=dict(state="invalid",reason=str(exc))
            continue
        if response.get("drafts"):
            records[key]=dict(state="invalid",reason="还有未提交的草稿，请先保存正式标注。")
            continue
        accepted=[a for a in response["annotations"] if not a.get("was_cancelled")
                  and not a.get("skipped") and a.get("result") and a.get("completed_by")]
        if not accepted:
            records[key]=dict(state="pending")
        else:
            try:
                newest=max(accepted,key=lambda a:(a.get("updated_at") or "",a["id"]))
                item=parse(newest,link,scan_record(n,key))
                records[key]=dict(state="ready",label=item)
            except (ValueError,IndexError,KeyError,TypeError) as exc:
                records[key]=dict(state="invalid",reason=str(exc) if isinstance(exc,ValueError) else "标注格式无效")
    quality_sha=quality.sync_review(n,records)
    save(base/"sync.json",dict(at=stamp(),records=records,quality=quality_sha),replace=True)
    return records

