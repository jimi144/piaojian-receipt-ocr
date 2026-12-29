"""仅启动本机标注平台，不读取其内部数据库。"""
import os, json, secrets, subprocess
from ipaddress import ip_network
from pathlib import Path
root = Path(__file__).resolve().parent
file = root/"data/ls-login.json"
if not file.exists():
    file.write_text(json.dumps(dict(username="receipt@localhost.test",password=secrets.token_urlsafe(20),
                                    user_token=secrets.token_hex(20)),indent=2))
for key,value in json.loads(file.read_bytes()).items():
    os.environ["LABEL_STUDIO_"+key.upper()] = value
os.environ.update(LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK="true",LABEL_STUDIO_COLLECT_ANALYTICS="false",
                  PYTHONUTF8="1",NO_PROXY="127.0.0.1,localhost")
# 本机课程实例需要调用预测后端。保留 URL 检查，只允许目标 IP 127.0.0.1。
# 这是该实例的 IP 规则，不限制目标端口。不要将此实例作为多人服务。
blocked = list(ip_network("0.0.0.0/0").address_exclude(ip_network("127.0.0.1/32")))
os.environ.update(LABEL_STUDIO_SSRF_PROTECTION_ENABLED="true",
                  LABEL_STUDIO_USE_DEFAULT_BANNED_SUBNETS="false",
                  LABEL_STUDIO_USER_ADDITIONAL_BANNED_SUBNETS=",".join(map(str, [*blocked, "::/0"])))
subprocess.run([root/".venv-ls/Scripts/label-studio.exe","start","--no-browser","--port","8091",
                "--internal-host","127.0.0.1","--data-dir",root/"data/ls","--enable-legacy-api-token"],check=True)
