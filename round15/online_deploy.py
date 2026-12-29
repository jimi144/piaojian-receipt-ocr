"""本机识别服务的版本路由。初始使用通过原门槛的 V0，试用选择不改变线上流量。"""
from common import WORK, digest, encode, exclusive, read, require, save, stamp
import online_models as models

LOG = models.ONLINE/"deployments.json"
SHARES = (10,20,50,100)


def initial():
    return dict(id=0, action="initial", primary=models.approved("v0"), share=100, fallback=None,
                parent=None, previous=None, when=None, policy=models.POLICY_SHA)


def records():
    require(LOG.resolve().is_relative_to(WORK.resolve()), "部署目录异常。")
    if not LOG.exists():
        return [initial()]
    document = read(LOG)
    events = document["events"]
    require(events and digest(encode(events)) == document["digest"], "部署记录校验失败。")
    for i, item in enumerate(events):
        require(item["id"] == i and item["policy"] == models.POLICY_SHA and
                (item["parent"] is None or 0 <= item["parent"] < i)
                and item["share"] in SHARES and bool(item["fallback"]) == (item["share"] < 100),
                "部署版本或切换记录异常。")
    return events


def ensure(slot):
    if slot is not None:
        require(slot == models.approved(slot["tag"]), "模型或准入证据已变化，不能继续分配。")


def change(expected, tag=None, share=100, rollback=False):
    # 跨进程互斥 + 客户端所见版本号，避免旧页面覆盖其他操作。原子替换整份短账本。
    with exclusive("online-change"):
        events = records()
        current = events[-1]
        require(type(expected) is int and current["id"] == expected, "部署已变化，请刷新记录后再操作。")
        if rollback:
            require(current["parent"] is not None, "已是初始部署，没有可回滚版本。")
            target = events[current["parent"]]
            primary, fallback, share = target["primary"], target["fallback"], target["share"]
            ensure(primary)
            ensure(fallback)
            parent = target["parent"]
        else:
            require(type(share) is int and share in SHARES, "请选择 10%、20%、50% 或全部流量。")
            require(share == 100 or current["share"] == 100, "已有灰度流量，请先全量切换或回滚。")
            primary = models.approved(tag)
            require(current["primary"] != primary or current["share"] != 100, "该版本已在处理全部流量。")
            fallback = current["primary"] if share < 100 else None
            ensure(fallback)
            parent = current["id"]
        item = dict(id=len(events), action="rollback" if rollback else "publish", primary=primary,
                    share=share, fallback=fallback, parent=parent, previous=current["id"],
                    restored=current["parent"] if rollback else None, when=stamp(), policy=models.POLICY_SHA)
        events.append(item)
        save(LOG,dict(events=events,digest=digest(encode(events))),replace=True)
        return item


def route(event, key):
    """同一张图在同一灰度中总走相同分支。请求方不能覆盖模型版本。"""
    chosen = event["primary"] if int(key[:16],16) % 100 < event["share"] else event["fallback"]
    ensure(chosen)
    return chosen


def public(event, options):
    def entry(slot):
        return dict(tag=slot["tag"],version=slot["version"],title=models.title(slot["tag"],options)) if slot else None
    return dict(id=event["id"], action=event["action"], when=event["when"], share=event["share"],
                primary=entry(event["primary"]),fallback=entry(event["fallback"]),
                rollback=event["parent"],restored=event.get("restored"))


def catalog():
    options = models.titles()
    events = records()
    versions = []
    comparisons = {}
    for item in models.choices():
        tag = item["id"]
        try:
            verdict = models.assessment(tag)
            if item.get("lite"):
                comparisons[item["origin"]] = models.compare(tag)
        except (KeyError, OSError, TypeError, ValueError):
            verdict = dict(eligible=False, metrics=None, reasons=["验收记录不可用"], key=None)
        versions.append(dict(item, **verdict))
    return dict(current=public(events[-1],options), history=[public(e,options) for e in reversed(events[-12:])],
                versions=versions,policy=models.policy(),comparisons=comparisons)

