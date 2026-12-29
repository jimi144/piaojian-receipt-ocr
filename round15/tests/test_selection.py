"""选样边界测试。仅在内存中模拟反馈，永不调用推理、标注服务或训练。"""
from collections import Counter
import random
import unittest
from unittest.mock import patch, Mock

import intake
from common import digest, read


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.draws={n:intake.drawing(n) for n in (1,2,3)}
        cls.cfg=intake.policy()
        # 真实抽签配置搭配模拟票号，公开源码无需携带任何图像指纹或原始票据。
        cls.bank={code:dict(id=code, pixel=digest(code.encode()))
                  for draw in cls.draws.values() for code in draw["candidates"]+draw["backup"]}
        cls.catalog={r["pixel"]:r for r in cls.bank.values()}

    def setUp(self):
        # 使用真实的冻结清单，模拟空的反馈目录，运行时无需停止工作台。
        self.folder=Mock()
        self.folder.__truediv__=Mock(return_value=self.folder)
        self.folder.glob.return_value=[]
        for patcher in [patch.object(intake,"identities",return_value=({},self.catalog)),
                        patch.object(intake,"folder",return_value=self.folder),
                        patch.object(intake,"drawing",side_effect=lambda n:self.draws[n]),
                        patch.object(intake,"policy",return_value=self.cfg)]:
            patcher.start()
            self.addCleanup(patcher.stop)

    def records(self,n,kinds,slots=None):
        ids=slots or self.draws[n]["candidates"]
        return [dict(code=code,pixel=self.bank[code]["pixel"],kind=kind,
                     model="a",other_model="b",source="wildreceipt",score=j/32)
                for j,(code,kind) in enumerate(zip(ids,kinds,strict=True))]

    def test_every_error_composition(self):
        # 30 张分成错行、漏检、读错、正确，共有 5456 种计数组合。
        seen=0
        for a in range(31):
            for b in range(31-a):
                for c in range(31-a-b):
                    seen+=1
                    n=1+seen%3
                    d=30-a-b-c
                    kinds=["wrong_box"]*a+["miss"]*b+["wrong_text"]*c+["correct"]*d
                    rows=self.records(n,kinds)
                    expected=[r["pixel"] for i,r in enumerate(rows,1) if i in self.draws[n]["random_slots"]]
                    byid={r["pixel"]:r for r in rows}
                    random.Random(73+seen).shuffle(rows)
                    v=intake.select(n,rows)
                    self.assertTrue(v["ready"])
                    self.assertEqual(v["arms"]["random"],expected)
                    chosen=[byid[p] for p in v["arms"]["feedback"]]
                    counts=Counter(r["kind"] for r in chosen)
                    total=30-d
                    errors=min(total,max(11,15-d))
                    self.assertEqual(counts['correct'],15-errors)
                    self.assertEqual(v["errors"],total)
                    self.assertEqual(v["members"],[r["pixel"] for r in v["window"] if r["pixel"] in set(
                        v["arms"]["feedback"]+v["arms"]["random"])])
                    self.assertEqual(len(v["members"]),30-v["overlap"])
                    self.assertEqual(len(set(v["arms"]["feedback"])),15)
                    for typ,size in [("wrong_box",a),("miss",b),("wrong_text",c),("correct",d)]:
                        self.assertLessEqual(counts[typ],size)
                        if typ!="correct" and total:
                            self.assertLess(abs(counts[typ]*total-errors*size),total)
                        self.assertEqual([r["score"] for r in chosen if r["kind"]==typ],
                                         sorted(r["score"] for r in rows if r["kind"]==typ)[:counts[typ]])
        self.assertEqual(seen,5456)

    def test_incomplete_and_mixed(self):
        for n in (1,2,3):
            rows=self.records(n,["correct"]*30)
            for i in (0,4,11,15,29):
                partial=intake.select(n,rows[:i])
                self.assertFalse(partial["ready"])
                self.assertEqual(partial["members"],[])
            with self.assertRaises(ValueError):
                intake.select(n,rows[:-1]+[rows[0]])
            with self.assertRaises(ValueError):
                intake.select(n,rows[:-1]+[dict(rows[-1],model="different")])
            with self.assertRaises(ValueError):
                intake.select(n,rows[:-1]+self.records(1+n%3,["miss"]*30)[:1])
            self.assertEqual(intake.select(n,rows),intake.select(n,rows[::-1]))

    def test_largest_remainder_and_fallback(self):
        for n in (1,2,3):
            for bad,expected in [((0,0,0),(0,0,0,15)),((3,2,1),(3,2,1,9)),((6,3,2),(6,3,2,4)),
                                 ((10,6,4),(6,3,2,4)),((5,5,5),(4,4,3,4)),((0,29,0),(0,14,0,1)),
                                 ((10,10,10),(5,5,5,0))]:
                kinds=["wrong_box"]*bad[0]+["miss"]*bad[1]+["wrong_text"]*bad[2]+["correct"]*(30-sum(bad))
                allocation=intake.select(n,self.records(n,kinds))["allocation"]
                self.assertEqual(tuple(allocation[t] for t in self.cfg["priority"]),expected)

    def test_replacement_does_not_redraw(self):
        for n in (1,2,3):
            plan=self.draws[n]
            first=plan["random_slots"][0]
            other=next(i for i in range(1,31) if i not in plan["random_slots"])
            codes=[plan["candidates"][first-1],plan["candidates"][other-1],plan["backup"][0]]
            events=[dict(pixel=self.bank[code]["pixel"],kind="skip",event=i) for i,code in enumerate(codes)]
            self.folder.glob.return_value=events[::-1]
            with patch.object(intake,"read",side_effect=lambda f:f if isinstance(f,dict) else read(f)):
                slots,logs=intake.assignments(n)
                self.assertEqual([r["position"] for r in logs],[first,other,first])
                self.assertEqual(slots[first-1],plan["backup"][2])
                self.assertEqual(slots[other-1],plan["backup"][1])
                result=intake.select(n,self.records(n,["correct"]*30,slots))
                ids=plan["random_ids"].copy()
                ids[0]=plan["backup"][2]
                self.assertEqual(result["arms"]["random"],[self.bank[x]["pixel"] for x in ids])


if __name__=="__main__":
    unittest.main(verbosity=2)
