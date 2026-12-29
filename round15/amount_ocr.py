"""PP-OCRv5 mobile 识别器的 CTC 分支，金额字表复用官方参数对应列。"""
import argparse
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from common import ROOT, digest

SRC = ROOT/".cache/PaddleOCR-3.3.2"
ZIP = ROOT/".cache/paddleocr-src.zip"
WEIGHTS = ROOT/"models/PP-OCRv5_mobile_rec_pretrained.pdparams"
ZIP_SHA = "3f7ade0af1c7c7761496e7a8e2108689e1aa0344a10e70e2c6bca28e576c1659"
PRE_SHA = "04745475b97a1faf029c7442a4c4421b156249b9395814e509bf4a9804e37750"
CONFIG = ROOT/"configs/ocr-tune.json"
URL = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"


def prepare(download=False):
    for path, sha, url in [
        (ZIP,ZIP_SHA,"https://codeload.github.com/PaddlePaddle/PaddleOCR/zip/refs/tags/v3.3.2"),
        (WEIGHTS,PRE_SHA,URL+WEIGHTS.name),
    ]:
        if not path.is_file() and download:
            import requests
            response=requests.get(url,timeout=(20,180))
            response.raise_for_status()
            if digest(response.content)!=sha:
                raise ValueError("下载内容哈希不匹配")
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(response.content)
        if not path.is_file() or digest(path.read_bytes())!=sha:
            raise ValueError(f"请先运行 amount_ocr.py --download 并核查文件 {path}")
    # 不执行归档中的安装脚本。只读取本项目使用的模块、字典、配置和许可证。
    with ZipFile(ZIP) as archive:
        for name in archive.namelist():
            if not name.startswith(SRC.name+"/") or name.endswith("/"):
                continue
            rel=name[len(SRC.name)+1:]
            if not (rel.startswith("ppocr/") or rel in ("LICENSE","configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml")):
                continue
            path=SRC/rel
            if not path.resolve().is_relative_to(SRC.resolve()):
                raise ValueError("非法归档路径")
            blob=archive.read(name)
            if not path.exists() and download:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(blob)
            if not path.is_file() or path.read_bytes()!=blob:
                raise ValueError(f"训练源文件已更改或缺失 {rel}")


def normalize(image):
    """输入是 PIL RGB。转 BGR，按比例缩放，右侧补零。"""
    bgr=np.asarray(image.convert("RGB"))[:,:,::-1]
    h,w=bgr.shape[:2]
    width=min(320,math.ceil(48*w/h))
    arr=cv2.resize(bgr,(width,48)).astype("float32").transpose(2,0,1)
    out=np.zeros((3,48,320),dtype="float32")
    out[:,:,:width]=(arr/255-0.5)/0.5
    return out


def decode(ids,chars):
    # CTC 先合并连续重复，再剔除空白，保留中间被空白隔开的重复数字。
    return "".join(chars[c] for i,c in enumerate(ids) if c and (not i or c!=ids[i-1]))


def load_layers(alphabet):
    import paddle
    sys.path.insert(0,str(SRC))
    from ppocr.modeling.backbones.rec_lcnetv3 import PPLCNetV3
    from ppocr.modeling.necks.rnn import SequenceEncoder
    dictionary=(SRC/"ppocr/utils/dict/ppocrv5_dict.txt").read_text(encoding="utf8").splitlines()
    chars=[""]+dictionary+[" "]
    labels=[""]+list(alphabet)
    if len(set(labels))!=len(labels):
        raise ValueError("金额字典中有重复字符")
    weights=paddle.load(str(WEIGHTS))
    backbone=PPLCNetV3(scale=0.95)
    encoder=SequenceEncoder(in_channels=backbone.out_channels,encoder_type="svtr",dims=120,
                            depth=2,hidden_dims=120,kernel_size=[1,3],use_guide=True)
    for layer,prefix in [(backbone,"backbone."),(encoder,"head.ctc_encoder.")]:
        params={k:weights[prefix+k] for k in layer.state_dict()}
        if any(t.shape!=params[k].shape for k,t in layer.state_dict().items()):
            raise ValueError("官方编码器形状不匹配")
        layer.set_state_dict(params)
        for p in layer.parameters():
            p.stop_gradient=True
    network=paddle.nn.Sequential(backbone,encoder)
    network.eval()
    head=paddle.nn.Linear(encoder.out_channels,len(labels))
    cols=paddle.to_tensor([chars.index(c) for c in labels],dtype="int64")
    init={}
    for name,param in head.state_dict().items():
        tensor=weights["head.ctc_head.fc."+name]
        if tensor.shape[-1]!=len(chars):
            raise ValueError("官方字典与 CTC 输出不匹配")
        init[name]=paddle.index_select(tensor,cols,axis=len(param.shape)-1)
    head.set_state_dict(init)
    return network,head,labels


def extract(encoder,images):
    import paddle
    with paddle.no_grad():
        return encoder(paddle.to_tensor(np.stack([normalize(im) for im in images])))


def read(head,features,labels):
    import paddle
    with paddle.no_grad():
        paths=head(features).argmax(axis=2).numpy()
    return [decode(ids,labels) for ids in paths]


def step_loss(logits,targets,labels):
    """和 PaddleOCR 的 CTCLoss 一致，对每个样本的序列损失求均值。"""
    import paddle
    batch,steps,_=logits.shape
    lengths=[len(s) for s in targets]
    if any(not s or len(s)+sum(x==y for x,y in zip(s,s[1:]))>steps for s in targets):
        raise ValueError("目标不满足 CTC 时间步要求")
    y=np.zeros((batch,max(lengths)),dtype="int32")
    for i,s in enumerate(targets):
        y[i,:len(s)]=[labels.index(c) for c in s]
    loss=paddle.nn.CTCLoss(blank=0,reduction="none")
    xlen=paddle.to_tensor([steps]*batch,dtype="int64",place=paddle.CPUPlace())
    ylen=paddle.to_tensor(lengths,dtype="int64",place=paddle.CPUPlace())
    return loss(logits.transpose([1,0,2]),paddle.to_tensor(y),xlen,ylen).mean()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--download",action="store_true")
    prepare(parser.parse_args().download)
    print("PaddleOCR v3.3.2 and pretrained weights verified.")
