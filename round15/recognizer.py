"""Continue the same-arm PP-OCRv5 amount head. Keep the shared encoder frozen."""
import sys
import csv
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
from common import ROOT, RUN, MODELS, STATIC, sha, read, save, plan_path, store as persist, digest
from protocol import training_input, train_samples
from amount_ocr import (CONFIG, PRE_SHA, ZIP_SHA, extract, load_layers, prepare,
                        read as decode_batch, step_loss)
from static_ocr import inspect_model


def fit(cfg, folder, parent_sha, dest, plan, name, spec):
    count = spec["train"]
    import paddle
    paddle.set_device("gpu:0")
    seed=cfg["seed"]
    paddle.seed(seed)
    rng=np.random.default_rng(seed)
    batch=cfg["batch"]
    images,targets=train_samples(folder,read(folder/"manifest.json"))
    assert len(images)==len(targets)==count and cfg["training"]=="ctc_projection" and cfg["selection"]=="last"
    encoder,head,chars=load_layers(cfg["alphabet"])
    initial=MODELS/spec["parent"]/"ocr/head.pdparams"
    assert sha(initial)==parent_sha
    state=paddle.load(str(initial))
    assert set(state)==set(head.state_dict())
    head.set_state_dict(state)
    # Verify both tensors against the actual parent after loading. The original pre-trained encoder stays frozen.
    assert all(np.array_equal(state[k].numpy(),p.numpy()) for k,p in head.state_dict().items())
    before=head.weight.numpy().copy()
    start=time.perf_counter()
    features=paddle.concat([extract(encoder,images[i:i+batch]) for i in range(0,count,batch)])
    assert all(p.stop_gradient for p in encoder.parameters()) and features.stop_gradient
    assert cfg["optimizer"]=="Adam"
    optimizer=paddle.optimizer.Adam(learning_rate=cfg["learning_rate"],parameters=head.parameters())
    history=[]
    for epoch in range(cfg["epochs"]+1):
        if epoch:
            head.train()
            indices=rng.permutation(len(targets))
            for i in range(0,len(targets),batch):
                idx=indices[i:i+batch]
                sub=paddle.index_select(features,paddle.to_tensor(idx),axis=0)
                loss=step_loss(head(sub),[targets[j] for j in idx],chars)
                if not math.isfinite(float(loss)):
                    raise ValueError("Non-finite batch loss")
                loss.backward()
                optimizer.step()
                optimizer.clear_grad()
        head.eval()
        with paddle.no_grad():
            preds=decode_batch(head,features,chars)
            exact=sum(a==b for a,b in zip(preds,targets,strict=True))
            loss=float(step_loss(head(features),targets,chars))
        if not math.isfinite(loss):
            raise ValueError("Non-finite loss")
        history.append(dict(epoch=epoch,train_loss=loss,train_exact=exact))
    delta=float(np.linalg.norm(before-head.weight.numpy()))
    assert math.isfinite(delta) and delta>0
    dest.mkdir()
    file=dest/"head.pdparams"
    paddle.save(head.state_dict(),str(file))
    reload=paddle.nn.Linear(120,len(chars))
    reload.set_state_dict(paddle.load(str(file)))
    assert decode_batch(reload,features,chars)==preds
    hist=StringIO(newline="")
    writer=csv.DictWriter(hist,fieldnames=history[0])
    writer.writeheader()
    writer.writerows(history)
    persist(dest/"results.csv",hist.getvalue().encode())
    persist(dest/CONFIG.name,CONFIG.read_bytes())
    meta=dict(version=name,source=folder.name,manifest=sha(folder/"manifest.json"),parent=spec["parent"],
              train=count,epochs=cfg["epochs"],initial_head_sha256=parent_sha,matched_tensors=len(state),
              config_sha256=sha(CONFIG),train_git=plan["git"],plan=sha(plan_path(name)),
              pretrained_sha256=PRE_SHA,code_archive_sha256=ZIP_SHA,head_sha256=sha(file),
              environment=sha(ROOT/"requirements-ocr.lock"),trainable=sum(int(p.numel()) for p in head.parameters()),
              weight_change_l2=delta,seconds=round(time.perf_counter()-start,3),paddle=paddle.__version__,
              hardware=paddle.device.cuda.get_device_name(0),first=history[0],last=history[-1],
              locked_test_evaluated=False,script=sha(Path(__file__)))
    save(dest/"metadata.json",meta)
    print("OCR initialized from",spec["parent"],"matched",len(state),"tensors. Train",history[0],history[-1],flush=True)


def export(folder, name):
    """Apply the same rep folding and CTC greedy decode as static_ocr.export."""
    target = STATIC/name
    import paddle
    from paddle import nn
    paddle.set_device("cpu")
    encoder,head,chars=load_layers(read(CONFIG)["alphabet"])
    path=folder/"head.pdparams"
    assert sha(path)==read(folder/"metadata.json")["head_sha256"]
    head.set_state_dict(paddle.load(str(path)))
    with paddle.no_grad():
        blocks=[layer for layer in encoder.sublayers() if hasattr(layer,"rep")]
        for layer in blocks:
            layer.rep()

    class PathDecoder(nn.Layer):
        def forward(self,logits):
            return paddle.argmax(logits,axis=2)

    net=nn.Sequential(encoder,head,PathDecoder())
    net.eval()
    spec=paddle.static.InputSpec(shape=[1,3,48,320],dtype="float32",name="image")
    graph=paddle.jit.to_static(net,input_spec=[spec],full_graph=True)
    target.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work=Path(tmp)/name
        work.mkdir()
        paddle.jit.save(graph,str(work/"inference"))
        (work/"chars.json").write_bytes(json.dumps(chars,ensure_ascii=False).encode())
        paths=["chars.json","inference.json","inference.pdiparams"]
        save(work/"metadata.json",dict(version=name,classes=len(chars),fused_blocks=len(blocks),
            source=ZIP_SHA,pretrained=PRE_SHA,training_head=sha(path),
            files={name:sha(work/name) for name in paths},bytes=sum((work/name).stat().st_size for name in paths)))
        info=inspect_model(work)
        work.rename(target)
        print("Static OCR verified",info["bytes"],"bytes",flush=True)


def main(name):
    prepare()
    setup, spec, data, parent = training_input(name)
    target = MODELS/name
    detector = read(target/"metadata.json")
    assert detector["version"] == name and detector["parent"] == spec["parent"]
    assert detector["initial"] == parent["entry"]["detector"]
    assert detector["init_check"] == read(RUN/name/"initial.json")
    assert detector["plan"] == sha(plan_path(name)) and setup["ocr"] == read(CONFIG)
    assert sha(target/"best.pt") == detector["weights_sha256"]
    out = target/"ocr"
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            stage = Path(tmp)/"ocr"
            fit(setup["ocr"], data, parent["head"], stage, setup, name, spec)
            stage.rename(out)
    ocr = read(out/"metadata.json")
    assert ocr["plan"] == detector["plan"] and ocr["parent"] == spec["parent"]
    assert ocr["initial_head_sha256"] == parent["head"]
    assert ocr["script"] == sha(Path(__file__)) and ocr["head_sha256"] == sha(out/"head.pdparams")
    assert ocr["manifest"] == detector["manifest"] == spec["manifest"]
    assert ocr["train"] == detector["train"] == spec["train"]
    if not (STATIC/name).exists():
        export(out, name)
    info = inspect_model(STATIC/name)
    assert info["training_head"] == ocr["head_sha256"]
    entry = dict(tag=name, detector=detector["weights_sha256"], recognizer=info["files"])
    entry["id"] = digest(json.dumps(entry,sort_keys=True).encode())[:16]
    files = {path.relative_to(target).as_posix():sha(path) for path in target.rglob("*") if path.is_file()}
    record = dict(tag=name, plan=detector["plan"], entry=entry, head=ocr["head_sha256"],
        parent=spec["parent"], control=spec["control"], dataset=spec["dataset"], manifest=spec["manifest"],
        initial_detector=detector["initial"], initial_head=ocr["initial_head_sha256"], train=spec["train"],
        detector_git=setup["git"], ocr_git=setup["git"], bytes=detector["weights_bytes"]+info["bytes"],
        files=files, locked_test_evaluated=False)
    save(RUN/name/"sealed.json", record)
    print("Sealed", name, entry["id"], flush=True)


if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise ValueError("Expected one scheduled version")
    main(sys.argv[1])
