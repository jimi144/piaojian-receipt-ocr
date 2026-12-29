"""独立副本的金额识别器。权重只从当前副本的模型目录读取。"""
import json
from common import STATIC, digest
from amount_ocr import PRE_SHA, ZIP_SHA, normalize, decode

def checksum(path):
    return digest(path.read_bytes())


def inspect_model(folder):
    meta=json.loads((folder/"metadata.json").read_bytes())
    paths=["inference.json","inference.pdiparams","chars.json"]
    if (meta["version"]!=folder.name or meta["source"]!=ZIP_SHA or meta["pretrained"]!=PRE_SHA
        or meta["files"]!={name:checksum(folder/name) for name in paths}
        or meta["bytes"]!=sum((folder/name).stat().st_size for name in paths)):
        raise ValueError(f"静态 OCR 模型校验失败 {folder.name}")
    return meta


class Reader:
    def __init__(self,tag):
        import paddle
        folder=STATIC/tag
        self.meta=inspect_model(folder)
        cfg=paddle.inference.Config(str(folder/"inference.json"),str(folder/"inference.pdiparams"))
        cfg.enable_use_gpu(64,0)
        cfg.disable_glog_info()
        cfg.switch_ir_optim(True)
        self.predictor=paddle.inference.create_predictor(cfg)
        self.input=self.predictor.get_input_handle(self.predictor.get_input_names()[0])
        self.output=self.predictor.get_output_handle(self.predictor.get_output_names()[0])
        self.chars=json.loads((folder/"chars.json").read_bytes())

    def __call__(self,image):
        self.input.copy_from_cpu(normalize(image)[None,...])
        self.predictor.run()
        return decode(self.output.copy_to_cpu()[0],self.chars)
