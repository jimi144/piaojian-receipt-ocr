"""Continue one YOLO11n detector and verify the in-memory weights before the first update."""
import csv
import math
import sys
import tempfile
import time
from pathlib import Path

import yaml

from common import ROOT, RUN, MODELS, read, save, sha, plan_path, store as persist
from protocol import training_input


def train(name):
    import torch
    from ultralytics import YOLO, __version__ as ultralytics_version
    setup, spec, folder, parent = training_input(name)
    target = MODELS/name
    if target.exists():
        raise FileExistsError(target)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device 0 required")
    first = MODELS/spec["parent"]/"best.pt"
    assert sha(first) == parent["entry"]["detector"]
    cfg = dict(setup["detector"], project=(RUN/name).as_posix(), name="detector")
    print("Starting", name, "from", spec["parent"], torch.cuda.get_device_name(0), flush=True)
    model = YOLO(str(first))
    init = {n: p.detach().cpu().clone() for n, p in model.model.named_parameters()}
    assert init
    checks = []

    def before(trainer):
        # Ultralytics may build a new model after YOLO(...). Check the actual trainer.
        actual = dict(trainer.model.named_parameters())
        mismatch = [n for n, p in init.items() if n not in actual or not torch.equal(p, actual[n].detach().cpu())]
        if mismatch or set(init) != set(actual):
            raise ValueError(f"Incorrect parent initialization {mismatch[:6]}")
        check = dict(initial=sha(first), tensors=len(init), matched=len(init), parent=spec["parent"],
                     train_images=len(trainer.train_loader.dataset), val_images=len(trainer.test_loader.dataset))
        assert check["initial"] == parent["entry"]["detector"]
        assert (check["train_images"], check["val_images"]) == (spec["train"], spec["val"])
        checks.append(check)
        save(RUN/name/"initial.json", check)
        print("VERIFIED PARENT", check, flush=True)

    model.add_callback("on_train_start", before)
    t0 = time.monotonic()
    model.train(data=str(folder/"receipt.yaml"), **cfg)
    seconds = round(time.monotonic()-t0, 3)
    run = model.trainer.save_dir.resolve()
    parsed = yaml.safe_load((run/"args.yaml").read_text(encoding="utf8"))
    control = yaml.safe_load((MODELS/"v0"/"args.yaml").read_text(encoding="utf8"))
    changes = sorted(k for k in set(control)|set(parsed) if parsed.get(k) != control.get(k))
    # 仅允许由微调配置明确改变的参数。核对训练器实际采用的值。
    expected = set(setup["detector"]) | {"model", "project", "name", "save_dir", "data"}
    unexpected = [k for k,v in setup["detector"].items() if str(parsed.get(k))!=str(v)
                  and parsed.get(k)!=v]
    if set(changes)-expected or unexpected or len(checks) != 1:
        raise ValueError(f"Unexpected training argument differences {changes}")
    with (run/"results.csv").open(encoding="utf8") as stream:
        history = list(csv.DictReader(stream))
    bad = [(int(r["epoch"]), k, v) for r in history for k, v in r.items() if not math.isfinite(float(v))]
    if len(history) != cfg["epochs"] or any(not k.startswith("val/") or ep == len(history) for ep,k,_ in bad):
        raise RuntimeError("Incomplete training or non-finite losses")
    best = run/"weights/best.pt"
    new = YOLO(str(best)).model
    moved = sum(not torch.equal(v.detach().cpu(), init[k]) for k,v in new.named_parameters())
    assert moved > 0 and sha(best) != sha(first) and all(torch.isfinite(v).all().item() for v in new.parameters())
    meta = dict(version=name, parent=spec["parent"], initial=sha(first), dataset=folder.name,
        manifest=sha(folder/"manifest.json"), config_sha256=sha(ROOT/"configs/det-tune.json"),
        environment=sha(ROOT/"requirements-yolo.lock"), train_git=setup["git"], plan=sha(plan_path(name)),
        train=spec["train"], val=spec["val"], epochs=len(history), seconds=seconds, validation_warnings=bad,
        torch=str(torch.__version__), ultralytics=ultralytics_version, hardware=torch.cuda.get_device_name(0),
        run=run.relative_to(ROOT).as_posix(), locked_test_evaluated=False, script=sha(Path(__file__)),
        weights_sha256=sha(best), weights_bytes=best.stat().st_size, changed_tensors=moved,
        peak_val_map50_95_epoch=int(max(history,key=lambda r:float(r["metrics/mAP50-95(B)"]))["epoch"]),
        init_check=checks[0], args_differences=changes)
    with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
        stage = Path(tmp)/name
        for file in (best, run/"args.yaml", run/"results.csv", folder/"manifest.json",
                     folder/"provenance.json", ROOT/"configs/det-tune.json"):
            persist(stage/file.name, file.read_bytes())
        save(stage/"metadata.json", meta)
        stage.rename(target)
    print("Completed detector", name, moved, seconds, flush=True)


if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise ValueError("Expected one scheduled version")
    train(sys.argv[1])
