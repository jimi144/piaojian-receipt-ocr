"""用户测试回归用例。在临时目录模拟模型和标注 API，不启动训练或连接正式平台。"""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from common import BASE, ROOT, digest, pixel, png, read, save, sha, store
import common
import labels
import local_config
import local_data as ld
import local_models as lm
import local_train as lt
import user_dataset as builder
import user_review as review
import user_routes
import user_trials as trial


class Studio:
    """仅实现送标、查重、按任务 ID 取回正式标注几个公开接口。"""
    def __init__(self):
        self.title = None
        self.tasks = {}

    def __call__(self, method, path, **kw):
        if path.startswith("projects/?"):
            return {"results": [], "next": None}
        if method == "POST" and path == "projects/":
            self.title = kw["json"]["title"]
            return {"id": 1}
        if path == "projects/1/":
            return {"id": 1, "title": self.title}
        if method == "POST" and path == "projects/1/import":
            for t in kw["json"]:
                k = len(self.tasks)+1
                self.tasks[k] = dict(deepcopy(t), id=k, project=1,
                                     total_predictions=len(t.get("predictions", [])), annotations=[])
            return {}
        if path.startswith("tasks/?project=1"):
            return dict(tasks=list(self.tasks.values()), total=len(self.tasks))
        if re.fullmatch(r"tasks/\d+/", path):
            return self.tasks[int(path.split("/")[1])]
        raise AssertionError((method,path))

    def submit(self, k, amount="8.30"):
        t = self.tasks[k]
        rect = dict(from_name="box", to_name="pic", type="rectanglelabels", original_width=120,
                    original_height=100, value=dict(x=50, y=60, width=25, height=10, rectanglelabels=["paid_amount"]))
        field = dict(from_name="amount", to_name="pic", type="textarea", value=dict(text=[amount]))
        t["annotations"] = [dict(id=k, completed_by=1, result=[rect, field])]


class UserLoop(unittest.TestCase):
    def setUp(self):
        (BASE/"sandbox").mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=BASE/"sandbox")
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.ver = lm.Version("v0", "abcd", "seal", root/"model", root/"static", root/"head", 1280)
        self.studio = Studio()
        self.train, self.val = set(), set()
        self.blocked, self.fixed = set(), set()
        home = root/"local_training"
        self.rows = []
        for i, part in enumerate(("train", "val")):
            im = Image.new("RGB", (120,100), (i+20,30,40))
            path = root/f"{part}.png"
            store(path, png(im))
            (self.train if part=="train" else self.val).add(pixel(im))
            self.rows.append((dict(file=path.name, split=part, box=[60,60,90,70],
                                   sha256=sha(path), amount="7.10"), path))
        for p in (patch.object(common, "WORK", root),  # 接口的跨进程锁也放在测试目录
                  patch.multiple(ld, WORK=root, HOME=home, DATA=home/"datasets", JOBS=home/"runs"),
                  patch.object(trial, "HOME", home/"user_tests"),
                  patch.object(trial, "exclusive", return_value=nullcontext()),
                  patch.object(trial, "_guard", return_value=(self.blocked, self.fixed)),
                  patch.object(ld, "protection", return_value=(self.blocked, self.fixed)),
                  # local_train 单独导入了同一函数，也要使用测试中的临时排除集合。
                  patch.object(lt, "protection", return_value=(self.blocked, self.fixed)),
                  patch.object(ld, "sources", return_value={"v0":("V0",root)}),
                  patch.object(trial.om, "titles", return_value={"v0":{"title":"V0"}}),
                  patch.object(lm, "resolve", return_value=self.ver),
                  patch.object(lm, "source_rows", return_value=self.rows),
                  patch.object(lm, "partitions", return_value=(self.train, self.val)),
                  patch("dashboard.active_process",return_value=False), patch.object(lt,"active",return_value=False),
                  patch.object(labels, "request", side_effect=self.studio)):
            p.start()
            self.addCleanup(p.stop)

    def scan(self, color="white", missing=True):
        raw = png(Image.new("RGB", (120,100), color))
        def predict(version, im, blob):
            lines = [] if missing else [dict(box=[60,60,90,70], text="8.30", score=.81)]
            return dict(version=version.key, ms=20, amount="" if missing else "8.30",lines=lines)
        return trial.recognize("v0", raw, "file.png", predict)

    def sent(self):
        row = self.scan()["row"]
        key = row["key"]
        human = trial.report("v0", key, "miss", "8.31", row["revision"])
        items = [dict(key=key, revision=human["revision"])]
        review.send("v0",items)
        review.send("v0",items)
        return key

    def ready(self):
        key = self.sent()
        self.studio.submit(1)
        self.assertEqual(review.sync("v0",[key])["ready"],1)
        row = trial.listing("v0")["rows"][0]
        return dict(key=key,label_id=row["label_id"])

    def test_dedup_feedback_and_stale_form(self):
        row = self.scan()["row"]
        self.assertTrue(self.scan()["duplicate"])
        key = row["key"]
        with self.assertRaises(ValueError):
            trial.report("v0", key, "correct", "", row["revision"])
        report = trial.report("v0",key,"miss","4.00",row["revision"])
        self.assertEqual(trial.report("v0",key,"miss","4.00",row["revision"]),report)
        with self.assertRaisesRegex(ValueError,"另一页面"):
            trial.report("v0",key,"miss","7.00",row["revision"])
        self.assertEqual(trial.listing("v0")["stats"]["errors"],1)
        self.assertFalse(self.studio.tasks)

    def test_reject_unreviewed_and_wrong_stage(self):
        row = self.scan(missing=False)["row"]
        with self.assertRaises(ValueError):
            review.send("v0",[dict(key=row["key"],revision=row["revision"])])
        with self.assertRaises(ValueError):
            trial.report("v0",row["key"],"miss","",row["revision"])
        self.assertFalse(self.studio.tasks)

    def test_blocked_or_seen_ticket(self):
        for target, color in zip((self.blocked,self.fixed,self.train,self.val),("white","red","yellow","blue")):
            target.add(pixel(Image.new("RGB",(120,100),color)))
            with self.assertRaises(ValueError):
                self.scan(color)
        self.assertEqual(trial.listing("v0")["stats"]["total"],0)

    def test_task_retry_and_draft(self):
        key=self.sent()
        self.assertEqual(len(self.studio.tasks),1)
        self.assertEqual(review.sync("v0",[key])["ready"],0)
        self.studio.submit(1)
        self.studio.tasks[1]["drafts"]=[{"id":1}]
        self.assertEqual(review.sync("v0",[key])["invalid"],1)
        with self.assertRaises(ValueError):
            builder.build("v0",[dict(key=key,label_id="invalid")],True)
        self.assertFalse(ld.DATA.exists())

    def test_frozen_label_not_filled_from_user_hint(self):
        row = self.ready()
        self.scan("blue")
        result = builder.build("v0",[row],True)
        self.assertEqual(result, builder.build("v0",[row],True))
        self.assertEqual((result["train"],result["val"]),(2,1))
        _, data = ld.dataset(result["id"])
        entry = data["samples"][0]
        self.assertEqual(entry["amount"],"8.30")
        self.assertEqual(entry["review"]["corrected"],"8.31")
        self.assertEqual(entry["review"]["prediction"]["amount"],"")
        self.assertEqual(entry["box"],[60,60,90,70])
        self.assertEqual(entry["review"]["verdict"]["kind"],"miss")
        cfg = local_config.defaults()
        plan = lt.plan_for(result["id"],[entry["file"]],cfg)
        self.assertEqual((plan["returned"],plan["train"],plan["val"]),(1,1,1))
        self.assertFalse(ld.JOBS.exists())
        with self.assertRaises(ValueError):
            lt.plan_for(result["id"],[data["samples"][1]["file"]],cfg)
        with self.assertRaises(ValueError):
            lt.plan_for(result["id"],[data["samples"][2]["file"]],cfg)
        with self.assertRaises(ValueError):
            lt.plan_for(result["id"],None,dict(cfg,parent="n1-random"))
        # 老票仅用于独立验证时，一张更正票也可形成有效的试训计划。
        only = builder.build("v0",[row],False)
        self.assertEqual((only["train"],only["val"]),(1,1))
        self.assertNotEqual(result["id"],only["id"])

    def test_changed_annotation_blocks_stale_snapshot(self):
        item=self.ready()
        self.studio.submit(1, amount="8.33")
        with self.assertRaisesRegex(ValueError,"标注已更新"):
            builder.build("v0",[item],True)
        self.assertFalse(ld.DATA.exists())

    def test_changed_platform_prediction(self):
        key=self.sent()
        self.studio.submit(1)
        self.studio.tasks[1]["predictions"][0]["result"]=[]
        self.assertEqual(review.sync("v0",[key])["invalid"],1)

    def test_assistant_is_only_a_studio_suggestion(self):
        initial = self.scan()["row"]
        key = initial["key"]
        human = trial.report("v0",key,"miss","8.31",initial["revision"])
        helper = replace(self.ver, tag="n2-feedback", id="secondary", seal="seal-2")
        def infer(version, image, raw):
            self.assertEqual(version,helper)
            return dict(version=version.key,ms=5,amount="8.25",
                        lines=[dict(box=[48,50,84,60],text="8.25",score=.91)])
        with patch.object(trial.om,"resolve",side_effect=lambda t:self.ver if t=="v0" else helper):
            item = trial.prelabel("v0",key,helper.tag,infer)["candidate"]
            cached = trial.prelabel("v0",key,helper.tag,lambda *a:self.fail("重复推理"))
            self.assertTrue(cached["cached"])
            self.assertEqual(item,cached["candidate"])
            choice = dict(key=key,revision=human["revision"],id=item["id"])
            self.assertEqual(trial.listing("v0")["rows"][0]["prelabel_model"],"v0")
            trial.choose_prelabel("v0",helper.tag,[choice])
            row = trial.listing("v0")["rows"][0]
            self.assertEqual(row["prediction"],initial["prediction"])
            self.assertEqual(row["correction"],"8.31")
            self.assertFalse(self.studio.tasks)
            with self.assertRaises(ValueError):
                review.send("v0",[choice])
            send = dict(key=key,revision=row["revision"])
            review.send("v0",[send])
            review.send("v0",[send])
            self.assertEqual(len(self.studio.tasks),1)
            task = self.studio.tasks[1]
            self.assertIn("8.31",task["data"]["hint"])
            pred = task["predictions"][0]
            self.assertEqual(pred["model_version"],helper.key)
            rect,text = pred["result"]
            self.assertEqual(rect["value"]["x"],40)
            self.assertEqual(rect["value"]["width"],30)
            self.assertEqual(text["value"]["text"],["8.25"])
            with self.assertRaisesRegex(ValueError,"已送标"):
                trial.choose_prelabel("v0","v0",[send])
            self.studio.submit(1,"8.30")
            self.assertEqual(review.sync("v0",[key])["ready"],1)
            ready = trial.listing("v0")["rows"][0]
            result = builder.build("v0",[dict(key=key,label_id=ready["label_id"])],True)
            _,doc = ld.dataset(result["id"])
            entry = doc["samples"][0]
            self.assertEqual((entry["amount"],entry["box"]),("8.30",[60,60,90,70]))
            self.assertEqual(entry["review"]["verdict"]["kind"],"miss")
            self.assertEqual(entry["review"]["assistant"],item)
            self.assertEqual(doc["return_from"]["tag"],"v0")
            plan=lt.plan_for(result["id"],None,local_config.defaults())
            self.assertEqual(plan["config"]["parent"],"v0")
            self.assertIn(helper.key+",8.25,",trial.export_csv("v0").decode("utf-8-sig"))
            self.assertFalse(ld.JOBS.exists())

    def test_choice_can_reset_but_missing_or_foreign_boxes_cannot_be_applied(self):
        a,b = self.scan()["row"],self.scan("red")["row"]
        helper=replace(self.ver,tag="n3-feedback",id="third",seal="seal-3")
        def infer(version, image, raw):
            return dict(version=version.key,ms=1,amount="7.10",
                        lines=[dict(box=[4,20,65,35],text="7.10",score=.91)])
        with patch.object(trial.om,"resolve",side_effect=lambda t:self.ver if t=="v0" else helper):
            self.train.add(b["key"])
            with self.assertRaises(ValueError):
                trial.prelabel("v0",b["key"],helper.tag,infer)
            self.train.clear()
            first = trial.prelabel("v0",a["key"],helper.tag,infer)["candidate"]
            second = trial.prelabel("v0",b["key"],helper.tag,
                lambda *args:dict(version=helper.key,ms=1,amount="",lines=[]))["candidate"]
            choice = dict(key=a["key"],revision=a["revision"],id=first["id"])
            with self.assertRaises(ValueError):
                trial.choose_prelabel("v0",helper.tag,[dict(choice,id=second["id"])])
            with self.assertRaisesRegex(ValueError,"没有检测框"):
                trial.choose_prelabel("v0",helper.tag,[choice,dict(key=b["key"],revision=b["revision"],id=second["id"])])
            self.assertTrue(all(r["prelabel_model"]=="v0" for r in trial.listing("v0")["rows"]))
            trial.choose_prelabel("v0",helper.tag,[choice])
            row = self.scan()["row"]
            self.assertEqual(row["prelabel_model"],helper.tag)
            trial.choose_prelabel("v0","v0",[dict(key=a["key"],revision=row["revision"])])
            self.assertEqual(self.scan()["row"]["prelabel_model"],"v0")
            self.assertFalse(self.studio.tasks)

    def test_prelabel_route_reuses_raw_prediction_without_human_feedback(self):
        row=self.scan()["row"]
        key=row["key"]
        helper=replace(self.ver,tag="n2-feedback",id="other",seal="other-seal")
        def infer(version, image, raw):
            return dict(version=version.key,ms=11,amount="7.25",
                        lines=[dict(box=[60,60,90,70],text="7.25",score=.92)])
        with patch.object(trial.om,"resolve",side_effect=lambda t:self.ver if t=="v0" else helper), \
             patch.object(ld,"sources",return_value={"v0":None,helper.tag:None}):
            raw=trial.photo(trial.ticket(trial.area("v0"),key)).read_bytes()
            other=trial.recognize(helper.tag,raw,"other.png",infer)["row"]
            trial.report(helper.tag,key,"wrong_text","8.30",other["revision"])
            payload=dict(key=key,model=helper.tag)
            with patch("local_runtime.predict",side_effect=AssertionError("不应重复推理")):
                result=user_routes.operation("v0","prelabel",payload)
            self.assertTrue(result["cached"])
            self.assertEqual(result["candidate"]["prediction"]["amount"],"7.25")
            chosen=dict(key=key,revision=row["revision"],id=result["candidate"]["id"])
            user_routes.operation("v0","choose-prelabel",dict(model=helper.tag,items=[chosen]))
            updated=trial.listing("v0")["rows"][0]
            self.assertEqual((updated["kind"],updated["correction"],updated["state"]),("","","unchecked"))
            self.assertEqual(trial.listing(helper.tag)["rows"][0]["correction"],"8.30")
            self.assertFalse(self.studio.tasks)

    def test_site_ids(self):
        for file in ("user_test.html","index.html","local.html"):
            ids = re.findall(r' id="([^"]+)"',(ROOT/file).read_text(encoding="utf8"))
            self.assertEqual(len(ids),len(set(ids)),file)


if __name__ == "__main__":
    unittest.main()

