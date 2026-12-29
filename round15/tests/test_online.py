"""在线服务回归。封闭临时目录、固定的假推理和内存标注 API，不接触正式项目。"""
from contextlib import nullcontext
import re
import unittest
from unittest.mock import patch

from PIL import Image

from common import ROOT, png, read, save
import labels
import local_data
import local_runtime
import online_deploy as deploy
import online_models as models
import online_service as service
import test_user_trials as fixtures
import user_routes
import user_trials as trial


def mock_pass(tag):
    models.base(tag)
    if tag not in ("v0","fp16-v0"):
        raise ValueError("未通过准入")
    return dict(tag=tag,version=tag+"@abcd",seal="seal",evidence="mock")


class Release(unittest.TestCase):
    def setUp(self):
        fixtures.UserLoop.setUp(self)
        root = local_data.WORK
        self.raw = png(Image.new("RGB",(120,100),"white"))
        self.framed = False

        def infer(version, image, raw):
            lines = [dict(box=[60,60,90,70],text="8.30",score=.96)] if self.framed else []
            return dict(version=version.key, ms=31, lines=lines, amount="8.30" if lines else "")

        for ctx in (patch.multiple(deploy, WORK=root, LOG=root/"deployments.json"),
                    patch.multiple(service, WORK=root, REQUESTS=root/"requests"),
                    patch.object(deploy, "exclusive", return_value=nullcontext()),
                    patch.object(service, "exclusive", return_value=nullcontext()),
                    patch.object(models, "approved", side_effect=mock_pass),
                    patch.object(models, "title", return_value="test"),
                    patch.object(local_runtime, "predict", side_effect=infer)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def scan(self):
        return service.recognize(self.raw, "sample.png")

    @staticmethod
    def request(record,kind="miss",correction="8.30"):
        return dict(request=record["request"]["id"], revision=record["row"]["revision"],
                    kind=kind,correction=correction)

    def test_distribution_and_rollback_restore_exact_state(self):
        grey = deploy.change(0,"fp16-v0",20)
        for key,tag in [(8,"fp16-v0"),(19,"fp16-v0"),(20,"v0"),(81,"v0")]:
            self.assertEqual(deploy.route(grey,f"{key:016x}")["tag"],tag)
        with self.assertRaisesRegex(ValueError,"灰度"):
            deploy.change(1,"v0",50)
        deploy.change(1,"fp16-v0")
        partial = deploy.change(2,rollback=True)
        self.assertEqual(partial["restored"],1)
        for k in ("primary","fallback","share","parent"):
            self.assertEqual(grey[k],partial[k])
        orig=deploy.change(3,rollback=True)
        self.assertEqual((orig["primary"]["tag"],orig["share"],orig["parent"]),("v0",100,None))
        with self.assertRaises(ValueError):
            deploy.change(4,rollback=True)

    def test_conflicts_and_integrity(self):
        for bad in (1,100.0,True,-1,"20"):
            with self.assertRaises(ValueError):
                deploy.change(0,"fp16-v0",bad)
        with self.assertRaisesRegex(ValueError,"准入"):
            deploy.change(0,"n3-feedback")
        self.assertFalse(deploy.LOG.exists())
        deploy.change(0,"fp16-v0")
        with self.assertRaisesRegex(ValueError,"刷新"):
            deploy.change(0,"v0")
        document=read(deploy.LOG)
        document["events"][-1]["primary"]["tag"]="v0"
        save(deploy.LOG,document,replace=True)
        with self.assertRaisesRegex(ValueError,"校验"):
            deploy.records()

    def test_delayed_report_after_switch_and_dedup(self):
        a,b = self.scan(),self.scan()
        self.assertTrue(b["request"]["duplicate"])
        self.assertNotEqual(a["request"]["id"],b["request"]["id"])
        deploy.change(0,"fp16-v0")
        first = service.feedback(dict(self.request(a),tag="fp16-v0",key="z"*64))
        again = service.feedback(self.request(b))
        self.assertEqual(first["pending"]["by_model"],{"v0":1})
        self.assertEqual(again["row"]["online"]["deployment"],0)
        self.assertEqual(again["row"]["online"]["id"],a["request"]["id"])
        self.assertIn(a["request"]["id"],trial.export_csv("v0").decode("utf-8-sig"))
        self.assertEqual(first["row"]["task"],again["row"]["task"])
        self.assertEqual(len(self.studio.tasks),1)
        self.assertEqual(self.studio.tasks[1]["predictions"][0]["model_version"],"v0@abcd+user")
        self.assertEqual(service.sync(self.request(a))["row"]["state"],"pending")
        self.studio.submit(1)
        end=service.sync(self.request(a))
        self.assertEqual((end["pending"]["pending"],end["pending"]["ready"]),(0,1))
        self.assertEqual(end["row"]["label"]["amount"],"8.30")

    def test_outage_before_project_can_retry(self):
        receipt=self.scan()
        request=self.request(receipt)
        with patch.object(labels,"request",side_effect=RuntimeError("标注服务未连接")):
            result=service.feedback(request)
        self.assertTrue(result["warning"])
        self.assertEqual(result["pending"]["retry"],1)
        self.assertEqual(result["row"]["state"],"sending")
        with self.assertRaisesRegex(ValueError,"送标"):
            service.feedback(dict(request,correction="9.00",revision=result["row"]["revision"]))
        self.assertFalse(self.studio.tasks)
        done=service.feedback(request)
        self.assertEqual((done["pending"]["waiting"],done["pending"]["retry"]),(1,0))
        self.assertEqual(done["row"]["task"],1)

    def test_lost_response_after_remote_import(self):
        def interrupted(method,path,**kw):
            data=self.studio(method,path,**kw)
            if path.endswith("/import"):
                raise RuntimeError("超时")
            return data
        request=self.request(self.scan())
        with patch.object(labels,"request",side_effect=interrupted):
            lost=service.feedback(request)
        self.assertTrue(lost["warning"])
        self.assertEqual(len(self.studio.tasks),1)
        recovered=service.feedback(request)
        self.assertEqual(recovered["row"]["task"],1)
        self.assertEqual(len(self.studio.tasks),1)

    def test_human_correct_and_standalone_error(self):
        self.framed=True
        record=self.scan()
        r=service.feedback(self.request(record,"correct",""))
        self.assertEqual((r["row"]["state"],r["pending"]["pending"]),("checked",0))
        self.assertFalse(self.studio.tasks)
        req=dict(key=r["row"]["key"],revision=r["row"]["revision"],kind="correct")
        with self.assertRaises(ValueError):
            user_routes.operation("v0","report-error",req)
        result=user_routes.operation("v0","report-error",dict(req,kind="wrong_text",correction="8.38"))
        self.assertEqual(result["pending"]["pending"],1)
        self.assertEqual(result["row"]["prediction"]["amount"],"8.30")
        self.assertEqual(result["row"]["correction"],"8.38")

    def test_request_must_match_saved_image(self):
        record=self.scan()
        for request_id in (None, "../v0", "0000","a"*32):
            with self.assertRaises(ValueError):
                service.lookup(request_id)
        file=trial.ticket(trial.area("v0"),record["row"]["key"])/"scan.json"
        save(file,dict(read(file),pixel="f"*64),replace=True)
        with self.assertRaisesRegex(ValueError,"不一致"):
            service.feedback(self.request(record))
        self.assertFalse(self.studio.tasks)

    def test_invalid_version_and_demo(self):
        for value in ["../models","fp16-fp16-v0",None,[],"v0.txt","n4-feedback","local-ABC"]:
            with self.assertRaises(ValueError):
                models.base(value)
        for value in ["../file","N1-A01",None,"N3-B04"]:
            with self.assertRaises(ValueError):
                service.demo_raw(value)


class Admission(unittest.TestCase):
    def test_real_policy_fails_closed(self):
        score=dict(n=6,map50=.75,joint=4,location=0,exact=4,miss=2,crop_p95=10,
                   bytes=15000000,p50=100,p95=200,id="test")
        for k,v in (("map50",.7492),("joint",3),("location",1),("crop_p95",10.0003),("bytes",15000001)):
            changed=dict(score,**{k:v})
            if k=="location":
                changed["miss"]=1
            with patch.object(models,"history_proof",return_value=(changed,"evidence")), \
                    patch.object(local_data,"sources",return_value={"v0":None}):
                self.assertFalse(models.assessment("v0")["eligible"])
                with self.assertRaisesRegex(ValueError,"准入"):
                    models.approved("v0")
        with patch.object(models,"history_proof",return_value=(score,"evidence")), \
                patch.object(local_data,"sources",return_value={"v0":None}):
            self.assertTrue(models.assessment("v0")["eligible"])

    def test_interface(self):
        page=(ROOT/"online.html").read_text(encoding="utf8")
        ids=re.findall(r' id="([^"]+)"',page)
        self.assertEqual(len(ids),len(set(ids)))
        references=set(re.findall(r"\$\('([A-Za-z0-9]+)'\)",(ROOT/"online.js").read_text(encoding="utf8")))
        self.assertEqual(references-set(ids),set())
        for name in ("index","local","user_test"):
            self.assertIn('href="/online"',(ROOT/(name+".html")).read_text(encoding="utf8"))


if __name__=="__main__":
    unittest.main()
