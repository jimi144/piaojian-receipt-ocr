"""Windows 一键启动，复用本机标注服务，不创建账号或改动原项目配置。"""
import argparse
import json
import os
import socket
import subprocess
import webbrowser
from urllib.request import build_opener,ProxyHandler

from common import ROOT, ORIGIN, HOST, PORT, URL, WORK, SANDBOX, require, exclusive, DET, OCR


def listening(port):
    try:
        with socket.create_connection((HOST,port),timeout=.4):
            return True
    except OSError:
        return False


def ensure_studio():
    if listening(8091):
        return
    launcher=ORIGIN/"start_ls.py"
    python=ORIGIN/".venv-ls/Scripts/python.exe"
    login=ORIGIN/"data/ls-login.json"
    if not (python.exists() and launcher.exists() and login.exists()):
        print("标注平台未配置。可以先核验小票，启动标注服务后再同步。")
        return
    # 标注平台首次启动耗时较长。重复点击入口时，已有进程负责等待就绪。
    import time
    stamp=WORK/"studio-starting"
    if stamp.exists() and time.time()-stamp.stat().st_mtime<60:
        return
    stamp.touch()
    print("正在启动本机 Label Studio 8091，沿用已有账号。",flush=True)
    with (WORK/"studio.log").open("ab") as stream:
        subprocess.Popen([python,"-B",launcher],cwd=ORIGIN,stdin=subprocess.DEVNULL,stdout=stream,
                         stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,
                         env=dict(os.environ,PYTHONUTF8="1",PYTHONIOENCODING="utf-8"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--no-browser",action="store_true")
    entry=parser.add_mutually_exclusive_group()
    entry.add_argument("--user-test",action="store_true",help="直接打开用户测试")
    entry.add_argument("--online",action="store_true",help="直接打开在线识别与版本管理")
    args=parser.parse_args()
    target="/online" if args.online else "/user-test" if args.user_test else "/"
    require(not SANDBOX,"演练环境不能启动正式副本。")
    require(DET.is_file() and OCR.is_file(),"未找到本机 YOLO 或 OCR 环境。")
    with exclusive("launch"):
        already=listening(PORT)
        if already:
            try:
                with build_opener(ProxyHandler({})).open(URL+"/api/health",timeout=4) as r:
                    health=json.load(r)
                require(health.get("service")=="receipt-round15" and health.get("sandbox") is False,
                        "该端口正在运行其他服务或演练版本。")
            except Exception as err:
                raise RuntimeError("8778 端口已占用，请确认其他程序已退出后重试。") from err
        ensure_studio()
        print("票见工作台  "+URL+target,flush=True)
        if already:
            if not args.no_browser:
                webbrowser.open(URL+target)
            return
        import server
        import uvicorn
        server.OPEN=not args.no_browser
        server.OPEN_PAGE=target
    uvicorn.run(server.app,host=HOST,port=PORT,access_log=False)


if __name__=="__main__":
    main()
