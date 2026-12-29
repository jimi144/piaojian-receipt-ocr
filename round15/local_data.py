"""本地目录和 ZIP 只作为数据读取。校验后重建不含用户路径或可执行配置的快照。"""
import csv
import io
import json
import math
import re
import stat
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, BadZipFile

from common import (ROOT, ORIGIN, WORK, SEED, RUN, SETS, MAX_BYTES, digest, pixel, picture, png, read,
                    save, store, encode, require, sha, stamp, valid_amount, validate_box)
from local_config import document
from protocol import yolo

HOME=WORK/'local_training'
DATA=HOME/'datasets'
JOBS=HOME/'runs'
INCOMING=HOME/'incoming'
MAX_TOTAL=2*1024**3
MAX_FILES=20000
IMAGES=('.jpg','.jpeg','.png')
TEXT=('.txt','.yaml','.yml','.csv','.json')
IGNORE={'test','tests','testing','__macosx','.git','runs','__pycache__','weights','models','.cache'}
VAL_NAMES={'val','valid','validation','dev','eval'}
TRAIN_NAMES={'train','training'}
SEPARATORS=TRAIN_NAMES|VAL_NAMES
MODES={'both':'检测和识别','detector':'YOLO 检测','ocr':'金额识别'}


def safe_rel(name):
    require(isinstance(name,str) and len(name)<=900,"文件名过长或缺失。")
    name=name.replace('\\','/').removeprefix('./')
    require(name and all(p not in ('','.','..') and not re.search(r'[:\x00-\x1f]',p) for p in name.split('/')),
            '数据集包含越界路径或绝对路径，请使用相对路径。')
    return name


def accepted(name):
    path=PurePosixPath(name)
    return (not any(p.lower() in IGNORE or p.startswith('.') for p in path.parts[:-1])
            and not path.name.startswith('.') and path.suffix.lower() in IMAGES+TEXT)


def rooted(p):
    return p.resolve().is_relative_to(HOME.resolve()) and HOME.resolve().is_relative_to(WORK.resolve())


def getdir(folder,id):
    require(isinstance(id,str) and re.fullmatch(r'[0-9a-f]{24}',id),'无效编号。')
    path=folder/id
    require(rooted(path) and path.is_dir(),"本地记录不存在，请重新选择。")
    return path


def sources():
    """只列出已封存的项目快照。"""
    available={'v0':('V0 冷启动',ORIGIN/'data/sroie'/read(RUN/'v0/sealed.json')['dataset'])}
    for n in range(1,4):
        src=RUN/f'n{n}/result.json'
        if not src.exists():break
        for tag,item in read(src)['models'].items():
            available[tag]=(f"N{n} "+('反馈组' if tag.endswith('feedback') else '随机组'),SETS/item['dataset'])
    return available


class Files:
    def __init__(self):
        self.index={}
        self.total=0
    def add(self,name,size,reader):
        name=safe_rel(name)
        if not accepted(name):return
        require(0<=size<=MAX_BYTES,'单文件超过 12 MB 上限 '+name[-88:])
        key=name.casefold()
        self.total+=size
        require(self.total<=MAX_TOTAL and len(self.index)<MAX_FILES,'单次导入最多 2 GB、20000 个文件。')
        require(key not in self.index,'有重复文件名 '+name[-88:])
        self.index[key]=(name,reader)
    def strip(self):
        require(self.index,"找不到可用数据。请选择包含图片和标注的文件夹。")
        while True:
            parts={k.split('/')[0] for k in self.index}
            if len(parts)!=1 or any('/' not in k for k in self.index) or next(iter(parts)) in SEPARATORS|{'images','labels','ocr'}:
                return self
            self.index={k.split('/',1)[1]:(n.split('/',1)[1],load) for k,(n,load) in self.index.items()}
    def bytes(self,key):
        where,reader=self.index[key]
        try:
            raw=reader()
        except (OSError,RuntimeError,BadZipFile,NotImplementedError):
            raise ValueError("无法读取 "+where[-90:]) from None
        require(len(raw)<=MAX_BYTES,"文件过大 "+where[-90:])
        return raw
    def text(self,key):
        try:return self.bytes(key).decode('utf-8-sig')
        except UnicodeError:raise ValueError('请使用 UTF-8 编码 '+self.index[key][0][-90:]) from None


def disk_files(path):
    """只对下拉框列出的项目目录使用服务端路径。"""
    c=Files()
    for src in path.rglob('*'):
        if src.is_file() and not src.is_symlink() and src.resolve().is_relative_to(path.resolve()):
            c.add(src.relative_to(path).as_posix(),src.stat().st_size,src.read_bytes)
    return c.strip()


def import_zip(blob,title):
    try:
        with ZipFile(blob) as z:
            require(len(z.infolist())<=MAX_FILES+2000,'压缩包目录过大。')
            c=Files()
            for item in z.infolist():
                if item.is_dir():continue
                require(not stat.S_ISLNK(item.external_attr>>16) and not item.flag_bits&1,'不支持链接或加密 ZIP。')
                c.add(item.filename,item.file_size,lambda i=item:z.read(i))
            return build(c.strip(),title)
    except (BadZipFile,EOFError,NotImplementedError):
        raise ValueError("ZIP 损坏或压缩格式不支持。") from None


def import_folder(blob,title):
    # 浏览器按文件列表发送一个带长度的只读数据流。任何客户端路径都不会用于写文件。
    blob.seek(0)
    header=blob.readline(6*1024*1024)
    require(header.endswith(b'\n'),"目录清单过大。")
    try:files=json.loads(header)
    except (ValueError,RecursionError):raise ValueError("目录清单无效。") from None
    require(isinstance(files,list) and 1<=len(files)<=MAX_FILES,'请选择包含图片与标签的文件夹。')
    pos=len(header)
    c=Files()
    def part(start,size):
        blob.seek(start)
        return blob.read(size)
    for row in files:
        require(isinstance(row,list) and len(row)==2 and type(row[1]) is int and 0<=row[1]<=MAX_BYTES,"文件大小错误。")
        name,size=row
        c.add(name,size,lambda p=pos,s=size:part(p,s))
        pos+=size
    require(pos==blob.seek(0,2) and pos<=MAX_TOTAL+len(header),'目录内容不完整，请重新选择。')
    return build(c.strip(),title)


def split_for(key):
    dirs=set(PurePosixPath(key).parts[:-1])
    if dirs & VAL_NAMES:return 'val'
    if dirs & TRAIN_NAMES:return 'train'
    return None


def parse_box(c,key,w,h):
    lines=[line for line in c.text(key).splitlines() if line.strip()]
    require(len(lines)==1,f'{key} 需要一个实付金额框。')
    parts=lines[0].split()
    require(len(parts)==5 and parts[0]=='0',f'{key} 需要类别 0 的 YOLO 矩形框。')
    try:x,y,ww,hh=map(float,parts[1:])
    except ValueError:raise ValueError(f'{key} 框坐标错误。') from None
    require(all(math.isfinite(v) for v in (x,y,ww,hh)) and ww>0 and hh>0
            and min(x-ww/2,y-hh/2)>=-1e-5 and max(x+ww/2,y+hh/2)<=1.00001,f'{key} 框超出范围。')
    return validate_box([round((x-ww/2)*w),round((y-hh/2)*h),round((x+ww/2)*w),round((y+hh/2)*h)],w,h)


def manifest(c):
    entries={}
    if 'manifest.json' in c.index:
        try:raw=json.loads(c.text('manifest.json'))
        except (ValueError,RecursionError):raise ValueError('manifest.json 格式无效。') from None
        require(isinstance(raw,list) and all(isinstance(r,dict) and isinstance(r.get('file'),str) for r in raw),
                'manifest.json 需要使用项目导出的票据清单格式。')
        for item in raw:
            if item.get('split')=='test':continue
            name=safe_rel(item['file']).casefold()
            s=item.get('split')
            require(s in ('train','val',None) and (s,name) not in entries,'清单存在重复文件或未知分区。')
            entries[s,name]=item
    return entries


def transcripts(c):
    data={}
    for key in c.index:
        part=PurePosixPath(key)
        if part.name not in ('train.txt','valid.txt','val.txt','validation.txt','rec_gt_train.txt','rec_gt_val.txt','label.txt','rec_gt.txt'):continue
        s='train' if 'train' in part.stem else 'val' if 'val' in part.stem else split_for(key)
        for line_no,line in enumerate(c.text(key).splitlines(),1):
            if not line.strip():continue
            if '\t' not in line:
                if line.strip().lower().endswith(IMAGES):continue
                raise ValueError(f'{key} 第 {line_no} 行需要图片相对路径、制表符和金额。')
            file,value=line.rsplit('\t',1)
            file=safe_rel(file.strip()).casefold()
            split=s or split_for(file)
            require(valid_amount(value.strip()),f'{key} 第 {line_no} 行金额需为两位小数。')
            token=(split,PurePosixPath(file).stem)
            require(token not in data,'金额表中图片名重复 '+file[-80:])
            data[token]=(file,value.strip())
    return data


def yolo_label(c,key):
    path=PurePosixPath(key)
    parts=list(path.with_suffix('.txt').parts)
    choices=[]
    if 'images' in parts:
        parts[parts.index('images')]='labels'
        choices.append('/'.join(parts))
    if path.parent.as_posix()!='.':
        choices.append('labels/'+str(path.with_suffix('.txt')))
    choices.extend(('labels/'+path.stem+'.txt',str(path.with_suffix('.txt'))))
    return next((v for v in choices if v in c.index),None)


def read_examples(c):
    provided=manifest(c)
    texts=transcripts(c)
    imagekeys=sorted(k for k in c.index if k.endswith(IMAGES))
    require(imagekeys,'没有找到 JPG 或 PNG 图片。')
    table={}
    for k in imagekeys:
        table.setdefault(PurePosixPath(k).name,[]).append(k)
    def match(name,s):
        options=table.get(PurePosixPath(name).name,[])
        for k in (f'images/{s}/{name}',f'{s}/images/{name}',f'{s}/{name}',name,'images/'+name):
            if k in options:return k
        options=[k for k in options if split_for(k) in (s,None)]
        return options[0] if len(options)==1 else None
    if provided:
        for (s,name),r in provided.items():
            k=match(name,s)
            require(k is not None,"清单找不到对应图片 "+name[-95:])
            explicit=split_for(k)
            require(not explicit or not s or explicit==s,"清单分区与目录不一致 "+name[-95:])
            yield k,s or explicit,yolo_label(c,k),r,texts.get((s,PurePosixPath(name).stem)),False
        return
    primary=[k for k in imagekeys if 'ocr' not in PurePosixPath(k).parts[:-1]]
    if any(yolo_label(c,k) for k in primary):
        for k in primary:
            s=split_for(k)
            label=yolo_label(c,k)
            require(label,"缺少同名 YOLO 标签 "+k[-95:])
            t=texts.get((s,PurePosixPath(k).stem)) or texts.get((None,PurePosixPath(k).stem))
            yield k,s,label,{},t,False
        return
    if texts:
        for (s,stem),entry in texts.items():
            k=match(entry[0],s)
            require(k,"金额表找不到图片 "+entry[0][-95:])
            yield k,s or split_for(k),None,{},entry,True
        return
    raise ValueError("只有原图，无法监督训练。请选择包含 images 和 labels 的上层目录、项目快照，或带 train.txt 的 OCR 数据。")


def protection():
    # 固定验证和测试分区不得被移入本地训练。只读取测试指纹。
    locked=ORIGIN/'data/sroie/test.lock.json'
    require(sha(locked)=='483d31614807e8ff2bb593280bb12ba777b29e33122759ba4a26948665db0b3f','测试锁清单无法核实。')
    blocked=set()
    for r in read(locked):blocked.update([r['id'],r['sha256']])
    for r in read(ROOT/'扩展验证15/manifest.json'):blocked.update([r['pixel'],r['sha256']])
    for p,key in [('sroie-test100/sampling.json','samples'),('sroie-continual/fresh236/references.json',None)]:
        path=ORIGIN/'data'/p
        if path.is_file():
            content=read(path)
            for r in (content[key] if key else content):blocked.update([r['pixel_sha256'],r['sha256']])
    # 独立评估只提供排除指纹。新票核验、目录导入和训练前复查共用同一个边界。
    holdout=ROOT/'独立测试'
    if holdout.exists():
        plan=holdout/'plan.json'
        require(plan.is_file() and (holdout/'plan.sha256').is_file() and
                sha(plan)==(holdout/'plan.sha256').read_text(encoding='utf8').strip(),
                '独立测试清单无法核实。')
        sets=read(plan)['sets']
        for name in ('SROIE100','WildReceipt60'):
            path=holdout/name/'manifest.json'
            require(name in sets and sha(path)==sets[name]['manifest'],'独立测试分区发生变化。')
            for r in read(path):blocked.update([r['pixel'],r['sha256']])
    val=set()
    for row in read(SEED/'manifest.json'):
        if row['split']=='val':
            im=picture((SEED/'images/val'/row['file']).read_bytes())
            val.update([row['sha256'],pixel(im),pixel(im.crop(row['box']))])
    return blocked,val


def dataset(key):
    d=getdir(DATA,key)
    meta=read(d/'data.json')
    require(digest(encode(meta))[:24]==key,'数据集清单已变化。')
    return d,meta


def public(meta,key):
    info={k:v for k,v in meta.items() if k!='samples'}
    new=set(meta.get('return_from',{}).get('keys',[]))
    return dict(info,id=key,samples=[dict({k:r[k] for k in ('file','name','split','amount','box','width','height')},
                                          added=r['pixel'] in new) for r in meta['samples']])


def build(c,title):
    require(isinstance(title,str) and 0<len(title.strip())<=180,"数据集名称过长或为空。")
    DATA.mkdir(parents=True,exist_ok=True)
    blocked,protected=protection()
    seen={}
    warnings=[]
    rows=[]
    with tempfile.TemporaryDirectory(dir=DATA,prefix='import-') as temp:
        stage=Path(temp)/'set'
        for k,s,label,entry,t,crop_only in read_examples(c):
            raw=c.bytes(k)
            name=c.index[k][0]
            im=picture(raw)
            w,h=im.size
            ident=pixel(im)
            rawsha=digest(raw)
            require(rawsha not in blocked and ident not in blocked,f'{name} 属于隔离测试或扩展验证票，不能导入。')
            require(ident not in seen,f"{name} 与 {seen.get(ident,'')} 图片重复，请去重后再导入。")
            seen[ident]=name
            if entry.get('sha256'):
                require(rawsha==entry['sha256'],name+" 与原始清单摘要不同。")
            if s!='val' and (ident in protected or rawsha in protected):
                raise ValueError(name+' 是固定开发验证图，不能用于训练。')
            box=entry.get('box')
            if box is not None:box=validate_box(box,w,h)
            if label:
                candidate=parse_box(c,label,w,h)
                require(box is None or all(abs(a-b)<=1 for a,b in zip(box,candidate)),name+' 的 YOLO 框与清单不一致。')
                box=box or candidate
            amount=entry.get('amount') or (t and t[1]) or ''
            require(isinstance(amount,str) and (not amount or valid_amount(amount)),name+' 的金额必须为两位小数。')
            require(not t or amount==t[1],name+' 的金额表和清单不一致。')
            require(box or (crop_only and amount),name+' 缺少实付框或可用的 OCR 标签。')
            file=ident+'.png'
            encoded=png(im)
            store(stage/'originals'/file,encoded)
            rows.append(dict(file=file,name=name,split=s,box=box,amount=amount,width=w,height=h,
                             sha256=digest(encoded),pixel=ident,source_sha256=rawsha))
        require(len(rows)>=2,'至少需要 2 张不同图片，才能保留独立验证数据。')
        if not any(r['split']=='train' for r in rows) and all(r['split']=='val' for r in rows):
            raise ValueError("只找到了验证图，请同时选择训练目录。")
        if not any(r['split']=='val' for r in rows):
            n=max(1,round(len(rows)*.2))
            for row in sorted(rows,key=lambda r:r['pixel'])[:n]:row['split']='val'
            warnings.append(f'未提供验证集，已按图像指纹排序固定留出 {n} 张作为本次验证集。')
        for row in rows:
            row['split']=row['split'] or 'train'
        n=sum(r['split']=='train' for r in rows)
        require(0<n<len(rows),'训练集与验证集都需要图片。')
        has_det=all(r['box'] for r in rows)
        has_ocr=all(r['amount'] for r in rows)
        require(has_det or has_ocr,'有样本缺框或缺金额，无法构成一组完整标注。')
        mode='both' if has_det and has_ocr else 'detector' if has_det else 'ocr'
        if mode=='detector':
            warnings.append('金额文本不完整，只能训练 YOLO 检测器。')
        if mode=='ocr':
            warnings.append('已按金额裁剪图读取，只能训练 OCR 识别头。')
        if n<5:warnings.append('训练样本不足 5 张，适合流程演示。')
        rows.sort(key=lambda r:(r['split'],r['name']))
        meta=dict(name=title.strip(),samples=rows,train=n,val=len(rows)-n,mode=mode,warnings=warnings)
        did=digest(encode(meta))[:24]
        save(stage/'data.json',meta)
        try:stage.rename(DATA/did)
        except OSError:
            if not (DATA/did/'data.json').is_file() or dataset(did)[1]!=meta:raise
    return public(meta,did)
