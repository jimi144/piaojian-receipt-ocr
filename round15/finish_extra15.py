"""工作台入口。训练器和已有的开发验证记录保持独立。"""
import sys
import traceback
from common import ROOT, WORK, RUN, read, save, sha, stamp, require, SANDBOX

OUT=ROOT/'扩展验证15'


def summary():
    p=OUT/'evaluation.json'
    if SANDBOX or not p.is_file():
        return []
    value=read(p)
    require(value['n']==15 and value['selection']==sha(OUT/'selection.json'),"扩展验证版本不符")
    rows=[]
    for tag,m in value['models'].items():
        require(sha(OUT/'results'/(tag+'.json'))==value['fingerprints'][tag] and
                m==read(OUT/'results'/(tag+'.json')) and m['key']['seal']==sha(RUN/tag/'sealed.json'),
                "扩展评估文件不匹配")
        rows.append({k:m[k] for k in ('tag','train','n','map50','exact','joint','miss','location','read','crop_exact')})
    return sorted(rows,key=lambda t:(t['tag']!='v0',t['tag']))


def run(n=None):
    import extra15
    if n:
        from train import train
        train(n)
        require((RUN/f'n{n}/result.json').is_file(),'正式验证尚未完成')
    path=WORK/'extra15/status.json'
    save(path,dict(status='running',round=n,at=stamp()),replace=True)
    try:
        extra15.run()
        result=summary()
        require(len(result)>=3 if n else bool(result),'缺少扩展结果')
        save(path,dict(status='done',round=n,at=stamp(),models=len(result)),replace=True)
    except Exception:
        save(path,dict(status='failed',round=n,at=stamp()),replace=True)
        traceback.print_exc()
        raise


if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else None)
