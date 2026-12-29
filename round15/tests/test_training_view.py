"""训练读数回归。文件均在临时目录，测试不启动训练，也不读取票面或改动模型。"""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import training_view as view


class TrainingViewTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.jobs,self.models=root/"jobs",root/"models"
        self.base=self.jobs/"n1"
        self.path=self.base/"progress.json"
        paths=patch.multiple(view,RUN=self.jobs,MODELS=self.models)
        paths.start()
        self.addCleanup(paths.stop)
        self.put(self.base/"plan.json",dict(detector=dict(epochs=12),ocr=dict(epochs=6)))
        self.row=dict(status="running",round=1,model="n1-feedback",step="detector",
                      process=29932,updated="2026-12-29T08:54:35Z")
        self.log=("2026-12-29T08:54:35Z detector.py n1-feedback\n"
                  "Starting n1-feedback from v0 NVIDIA GeForce RTX 4070 Laptop GPU\n"
                  "\r\x1b[K    2/12   1.71G     0.95 1.941 2.1 4 1280: 40% ━━━━━ 4/10  0.1s\r")
        self.csv=("epoch,train/box_loss,metrics/mAP50(B)\n1,1.1308,0.74917\n"
                  "2,NaN,0.2\n3,0.6,1.5\n4,0.7,0.8")

    def put(self,path,data):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(data if isinstance(data,str) else json.dumps(data),encoding="utf8")

    def test_venv_launcher_and_actual_pid_can_differ(self):
        attempt=dict(n=1,previous=None,at=time.time(),pid=2016)
        self.assertEqual(view.status(1),{})
        self.assertEqual(view.status(1,launch=attempt,alive=True)["step"],"prepare")
        self.put(self.path,self.row)
        self.put(self.base/"training.log",self.log)
        self.put(self.jobs/"n1-feedback/detector2/results.csv",self.csv)
        state=view.status(1,launch=attempt,alive=True)
        self.assertEqual((state["step"],state["epoch"],state["process"]),("detector",1,29932))
        m=state["monitor"]
        self.assertIn("4070",m["device"])
        self.assertEqual(m["arms"]["feedback"]["batch"],dict(epoch=2,batch=4,total=10))
        self.assertEqual(m["arms"]["feedback"]["detector"],[dict(epoch=1,loss=1.1308,ap=.74917)])
        self.assertEqual(m["arms"]["random"]["detector"],[])

    def test_restart_does_not_reuse_previous_progress(self):
        self.put(self.path,dict(self.row,status="failed",message="old"))
        attempt=dict(n=1,previous=view.revision(self.path),at=time.time())
        self.assertEqual(view.status(1,launch=attempt,alive=True)["step"],"prepare")
        self.assertEqual(view.status(1,launch=attempt)["status"],"failed")
        # 重试的新 CSV 尚未落盘，不能把上次尝试的曲线、批次读成这一次。
        self.put(self.jobs/"n1-feedback/detector/results.csv",self.csv)
        self.put(self.base/"training.log",self.log)
        self.put(self.path,dict(self.row,updated="2099-01-01T00:00:00Z"))
        arm=view.status(1,launch=attempt,alive=True)["monitor"]["arms"]["feedback"]
        self.assertEqual(arm["det_epoch"],0)
        self.assertIsNone(arm["batch"])

    def test_restart_service_and_disconnect(self):
        self.put(self.path,self.row)
        self.assertEqual(view.status(1,occupied=lambda:True)["status"],"running")
        self.assertEqual(view.status(1,occupied=lambda:False)["status"],"failed")
        self.assertEqual(json.loads(self.path.read_bytes()),self.row)
        self.put(self.path,dict(self.row,status="done",step="done"))
        self.assertEqual(view.status(1)["status"],"failed")
        self.put(self.base/"result.json",dict(round=1))
        self.assertEqual(view.status(1)["status"],"done")

    def test_no_batches_from_next_group(self):
        log=self.log+"\n"+self.log.replace("n1-feedback","n1-random").replace("4/10","9/10")
        self.assertEqual(view.batch_info(log,"n1-feedback",0,12)["batch"],4)
        self.assertEqual(view.batch_info(log,"n1-random",0,12)["batch"],9)

    def test_ocr_has_no_invented_epochs(self):
        self.put(self.path,dict(self.row,step="recognizer"))
        dest=self.models/"n1-feedback"
        self.put(dest/"metadata.json",{"hardware":"GPU"})
        self.put(dest/"results.csv",self.csv)
        def arm():
            return view.status(1,alive=True)["monitor"]["arms"]["feedback"]
        self.assertTrue(arm()["det_done"])
        self.assertEqual(arm()["ocr_epoch"],0)
        self.put(dest/"ocr/results.csv","epoch,train_loss,train_exact\n0,0.0088,39\n6,0.0075,39\n")
        self.assertEqual(arm()["ocr_epoch"],6)
        self.assertEqual(arm()["recognizer"][0]["epoch"],0)
        self.assertFalse(arm()["sealed"])
        self.put(self.jobs/"n1-feedback/sealed.json",{"ok":True})
        self.assertTrue(arm()["sealed"])

    def test_evaluation_counts_only_distinct_current_versions(self):
        self.put(self.path,dict(self.row,step="infer",model=""))
        self.put(self.base/"training.log",
                 "val n1-random mAP50 0.4\n2026-12-29T08:57:24Z validate.py infer 1\n"
                 "val v0 mAP50 0.76\nval v0 mAP50 0.76\nval n1-feedback mAP50 0.74\n")
        m=view.status(1,alive=True)["monitor"]
        self.assertEqual((m["evaluated"],m["eval_total"]),(2,3))
        self.put(self.base/"evaluation.json",{})
        self.assertTrue(view.status(1,alive=True)["monitor"]["eval_done"])
        self.put(self.jobs/"n2/progress.json",dict(self.row,round=2,step="infer"))
        self.assertEqual(view.status(2,alive=True)["monitor"]["eval_total"],4)


if __name__=="__main__":
    unittest.main()
