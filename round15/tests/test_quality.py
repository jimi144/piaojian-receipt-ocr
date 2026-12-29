"""只读检查预标注判定、差异记录和回流边界。"""
import csv
import io
import unittest
from unittest.mock import patch

from quality import compare, counts, csv_bytes, verify_remote


class QualityTests(unittest.TestCase):
    truth=dict(box=[445,891,516,933],amount="41.87")

    def test_different_amount_on_wrong_line(self):
        # 此票把含税小计 15.26 当作合计。即使数字也不同，主要错因仍是定位。
        result=compare(dict(box=[445,791,512,829],amount="15.26"),self.truth)
        self.assertEqual(result["kind"],"wrong_box")
        self.assertEqual(result["iou"],0)
        self.assertTrue(result["box_changed"] and result["amount_changed"])
        self.assertEqual(compare(dict(box=None,amount="41.87"),self.truth)["kind"],"miss")

    def test_small_moves_and_price(self):
        pred=dict(box=[445,891,516,912],amount="41.87")
        diff=compare(pred,self.truth)
        self.assertTrue(diff["correct"] and diff["box_changed"])
        self.assertFalse(diff["amount_changed"])
        self.assertEqual(diff["iou"],.5)
        self.assertEqual(compare(dict(pred,amount="41.81"),self.truth)["kind"],"wrong_text")
        self.assertEqual(compare(dict(pred,amount=""),self.truth)["kind"],"wrong_text")
        self.assertEqual(compare(dict(pred,box=[445,891,516,911]),self.truth)["kind"],"wrong_box")

    def test_quality_export(self):
        self.assertEqual(counts(["miss","miss","correct"]),dict(correct=1,miss=2,wrong_box=0,wrong_text=0))
        raw=dict(version="v0",amount="",box=None,score=None)
        record=dict(code="N1-01",position=1,pixel="abc",model=raw,reported="miss",
                    correction="41.87",at="2026-01-01",arms=None)
        def export():
            content=csv_bytes(dict(round=1,rows=[record])).decode("utf-8-sig")
            return next(csv.DictReader(io.StringIO(content)))
        first=export()
        self.assertEqual(first["人工上报"],"漏检")
        self.assertEqual(first["最终金额"],"")
        self.assertEqual(first["反馈组入选"],"")
        record.update(arms=["feedback","random"],manual=self.truth,model_review=compare(raw,self.truth),
                      suggestion=dict(self.truth,version="WildReceipt-train-reference"),
                      suggestion_review=compare(self.truth,self.truth),agrees=True,state="ready")
        after=export()
        self.assertEqual(after["模型复核结论"],"漏检")
        self.assertEqual(after["预标注结论"],"正确")
        self.assertEqual(after["最终金额"],"41.87")
        self.assertEqual(after["上报与复核一致"],"是")

    def test_platform_snapshot_must_match(self):
        proposed=[dict(type="textarea",value=dict(text=["41.87"]))]
        with patch("quality.sent",return_value=dict(version="v0",result=proposed)):
            verify_remote(1,"k",{},dict(predictions=[dict(model_version="v0",result=proposed)]))
            for preds in ([],[dict(model_version="v1",result=proposed)],[dict(model_version="v0",result=[])]):
                with self.assertRaises(ValueError):
                    verify_remote(1,"k",{},dict(predictions=preds))


if __name__=="__main__":
    unittest.main()
