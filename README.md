# 票见 · 小票实付金额识别

票见在本机运行。YOLO 定位小票上的实付金额，PaddleOCR 读取数字。用户可指出漏检、框错行或数字读错，在 Label Studio 复核后，把修正过的小票加入下一轮微调。

这个仓库保存新版工作台的源码、训练配置和可独立运行的测试。**完整识别与训练需要另行准备模型权重、数据集和版本清单。** 仓库不含小票原图、实际账号、标注数据库或本机运行记录。

## 一张错票如何进入下一轮

```mermaid
flowchart LR
    A[上传小票] --> B[试用模型识别]
    B --> C[用户核验]
    C --> D[选择预标注模型]
    D --> E[挑选回流样本]
    E --> F[Label Studio 人工修正]
    F --> G[生成数据集快照]
    G --> H[从原试用模型微调]
    H --> I[验证与试用]
    I --> J[部署或回滚]
    J --> C
```

例如，试用模型框到了优惠金额。用户记录「框错行」，可以换另一版模型给出候选框和金额。采用后，标注员在 Label Studio 中核对候选结果。只有正式提交的标注才能进入训练集。系统保留试用模型原来的错误记录，下一轮从它对应的训练权重继续。

## 先运行测试

在 Windows、Python 3.11 环境下，从仓库根目录打开 PowerShell。以下测试使用模拟票据和本地临时目录，无需显卡、权重或 Label Studio 账号。

```powershell
py -3.11 -m venv .venv-test
.\.venv-test\Scripts\python.exe -m pip install -r requirements-test.txt
Set-Location round15
..\.venv-test\Scripts\python.exe -B -m unittest discover -s tests -q
```

测试覆盖等预算选样、预标注与原预测分离、标注同步、训练计划、进度显示、版本切换和回滚。选样测试沿用三轮抽签配置，用模拟票号检查 5,456 种错误数量组合。

## 源码导览

| 功能 | 主要文件 |
| --- | --- |
| Web 服务及页面 | [server.py](round15/server.py) · [index.html](round15/index.html) · [app.js](round15/app.js) |
| 用户核验与模型预标注 | [user_test.js](round15/user_test.js) · [user_prelabel.js](round15/user_prelabel.js) · [user_trials.py](round15/user_trials.py) |
| 送标、复核与数据快照 | [labels.py](round15/labels.py) · [user_review.py](round15/user_review.py) · [user_dataset.py](round15/user_dataset.py) |
| 等预算选样与三轮对照 | [intake.py](round15/intake.py) · [protocol.py](round15/protocol.py) · [train.py](round15/train.py) |
| 本地微调和验证 | [local_train.py](round15/local_train.py) · [detector.py](round15/detector.py) · [recognizer.py](round15/recognizer.py) · [validate.py](round15/validate.py) |
| 识别接口、发布和轻量化 | [online_service.py](round15/online_service.py) · [online_deploy.py](round15/online_deploy.py) · [online_bench.py](round15/online_bench.py) |

## 完整工作台

原项目采用 Windows 和 NVIDIA GPU。三个 Python 环境位于仓库根目录，GPU 版 PyTorch 和 PaddlePaddle 需匹配本机驱动。锁文件记录开发时使用的包版本。

| 目录 | 用途 | 依赖清单 |
| --- | --- | --- |
| `.venv` | YOLO 检测、训练进程 | [requirements-yolo.lock](round15/requirements-yolo.lock) |
| `.venv-ocr` | FastAPI、PaddleOCR 与工作台 | [requirements-ocr.lock](round15/requirements-ocr.lock) |
| `.venv-ls` | Label Studio 标注平台 | [requirements-ls.lock](requirements-ls.lock) |

要恢复原实验，需要在仓库外取得相应的本地资源，再按原目录结构放置。仅安装依赖无法通过启动时的清单和模型校验。

- `round15/storage/seed`、`reserve`、`fixtures` 存放冷启动样本、候选池和隔离清单。实验从 30 张票起步，24 张训练、6 张验证。两组每轮各新增 15 张。
- `round15/storage/live` 下的 `jobs`、`models`、`sets` 和 `rounds` 存放配套模型、封存记录、数据版本和轮次记录。启动至少要有匹配的 V0 版本及其清单。
- `data/sroie` 与 `round15/扩展验证15` 提供原始数据和分区校验所需的文件。训练还使用 `round15/models` 与 `round15/.cache` 中的 PP-OCRv5 预训练参数和 PaddleOCR 源码。
- 复用已有快照时无需重新生成候选池。若要从头运行 `bootstrap.py`，还需要原始 WildReceipt 材料及旧数据排除清单。

资源齐备后，先运行 `start_label.cmd` 初始化本机标注服务，再用下列入口打开工作台。首次启动标注服务生成的凭据只保存在本机。

| 入口 | 地址 |
| --- | --- |
| `start_round15.cmd` 三轮对照 | http://127.0.0.1:8778/ |
| `start_user_test.cmd` 用户测试与迭代 | http://127.0.0.1:8778/user-test |
| `start_online.cmd` 在线识别与版本管理 | http://127.0.0.1:8778/online |
| `start_label.cmd` Label Studio | http://127.0.0.1:8091/ |

详细操作见[自选训练与用户测试](round15/自选训练与用户测试.md)和[在线识别与发布](round15/在线识别与发布.md)。
