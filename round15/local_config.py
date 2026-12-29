"""本地试训参数。只传递经过类型和范围校验的训练参数，不执行导入文件中的指令。"""
import json
import math
import re
import yaml
from common import ROOT, read, require

SCHEMA="receipt-local-v1"
MODES=("auto","both","detector","ocr")
MAX_CONFIG=128*1024
DET_LIMITS={
    "epochs":(int,1,1000),"batch":(int,1,128),"nbs":(int,1,1024),"imgsz":(int,64,2560),
    "lr0":(float,1e-8,1),"seed":(int,0,2147483647),"warmup_epochs":(float,0,100),
    "warmup_bias_lr":(float,0,1),"scale":(float,0,1),"degrees":(float,0,180),
    "translate":(float,0,1),"mosaic":(float,0,1),"flipud":(float,0,1),"fliplr":(float,0,1),
    "lrf":(float,0,1),"momentum":(float,0,1),"weight_decay":(float,0,1),
    "patience":(int,0,1000),"close_mosaic":(int,0,1000),"workers":(int,0,8),
    "hsv_h":(float,0,1),"hsv_s":(float,0,1),"hsv_v":(float,0,1),"mixup":(float,0,1),
}
OCR_LIMITS={"epochs":(int,1,1000),"batch":(int,1,256),"learning_rate":(float,1e-8,1),"seed":DET_LIMITS["seed"]}


def defaults():
    return {"schema":SCHEMA,"mode":"auto","parent":"v0",
            "detector":read(ROOT/"configs/det-tune.json"),"ocr":read(ROOT/"configs/ocr-tune.json")}


def unique(items):
    result={}
    for k,v in items:
        require(isinstance(k,(str,int)) and k not in result,"配置中含重复键或不合法键名。")
        result[k]=v
    return result


class StrictYaml(yaml.SafeLoader):
    def compose_node(self,parent,index):
        require(not self.check_event(yaml.AliasEvent),"不支持 YAML 别名。")
        return super().compose_node(parent,index)

    def construct_mapping(self,node,deep=False):
        return unique(self.construct_pairs(node,deep=deep))


def document(raw):
    require(0<len(raw)<=MAX_CONFIG,"请导入 128 KB 以内的 JSON 或 YAML 参数文件。")
    try:
        text=raw.decode('utf-8-sig')
        data=(json.loads(text,object_pairs_hook=unique) if text.lstrip().startswith(('{','['))
              else yaml.load(text,Loader=StrictYaml))
    except (UnicodeError,RecursionError,yaml.YAMLError,json.JSONDecodeError,TypeError):
        raise ValueError("配置解析失败，请检查 UTF-8 编码、括号、缩进与键名。") from None
    require(isinstance(data,dict) and data and all(type(k) is str for k in data),"配置必须是键值对象。")
    return data


def number(k,v,spec):
    tp,low,high=spec
    require(type(v) in (str,int,float) and len(str(v))<=36,"参数 "+k+" 必须为数字。")
    try:
        num=float(v)
    except (ValueError,OverflowError):
        raise ValueError("参数 "+k+" 必须为数字。") from None
    require(math.isfinite(num) and low<=num<=high and (tp is float or num.is_integer()),
            f"{k} 需要在 {low} 到 {high} 之间"+("的整数。" if tp is int else "。"))
    return tp(num)


def normalize(data,base=None):
    require(isinstance(data,dict) and data,"请先选择配置。")
    cfg=defaults()
    notes=[]
    if base is not None:
        cfg=normalize(base)[0]
    if "train" in data and ("val" in data or "names" in data):
        raise ValueError("这是数据集描述文件。请从“训练数据”选择它所在的文件夹，训练参数可用默认值。")
    if not any(k in data for k in ('detector','ocr','yolo','paddleocr','mode','schema','parent')):
        data={'ocr' if any(k in data for k in ("alphabet","training","pretrained","learning_rate","selection")) else 'detector':data}
    require(data.get('schema',SCHEMA)==SCHEMA,"无法识别该配置版本，请下载本页模板。")
    for key,part in data.items():
        if key=='schema':
            continue
        if key=='mode':
            require(part in MODES,"训练方式只能为 auto、both、detector 或 ocr。")
            cfg['mode']=part
            continue
        if key=='parent':
            require(isinstance(part,str) and re.fullmatch(r'v0|n[1-3]-(feedback|random)|local-[0-9a-f]{24}',part),"请选择已完成的项目或本地模型。")
            cfg['parent']=part
            continue
        block={'yolo':'detector','paddleocr':'ocr'}.get(key,key)
        require(block in ('detector','ocr') and isinstance(part,dict),"未知配置分区 "+str(key)[:48])
        require(key==block or block not in data,"请勿重复配置 "+block)
        limits=DET_LIMITS if block=='detector' else OCR_LIMITS
        for k,v in part.items():
            require(type(k) is str,"参数名必须为文字。")
            label=block+"."+k[:60]
            if k in ('project','name','save_dir'):
                notes.append("已忽略 "+label+"，结果统一写入独立目录。")
                continue
            if k in limits:
                cfg[block][k]=number(label,v,limits[k])
            elif block=="detector" and k in ("amp","deterministic","plots","cos_lr"):
                require(type(v) is bool,label+" 必须为 true 或 false。")
                cfg[block][k]=v
            elif block=="detector" and k=="optimizer":
                require(v in ("SGD","Adam","AdamW","auto","RMSProp"),"不支持该 YOLO 优化器。")
                cfg[block][k]=v
            elif k in cfg[block]:
                require(type(v)==type(cfg[block][k]) and v==cfg[block][k],f"{label} 与本机模型架构或设备不匹配。")
            else:
                raise ValueError("不支持参数 "+label+"，请按模板导入。")
    require(cfg['detector']['imgsz']%32==0,"YOLO 图像尺寸必须是 32 的倍数。")
    return cfg,notes
