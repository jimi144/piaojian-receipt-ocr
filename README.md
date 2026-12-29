# 票见 · 小票实付金额识别

票见在本机运行。YOLO 定位小票上的实付金额，PaddleOCR 读取数字。用户可指出漏检、框错行或数字读错，在 Label Studio 复核后，把修正过的小票加入下一轮微调。

## 下载模型和数据

[GitHub Releases · v1.0.0](https://github.com/jimi144/piaojian-receipt-ocr/releases/tag/v1.0.0) 提供以下三个文件。网页上的 **Code → Download ZIP** 只包含源码和配置。

| 文件 | 内容 | 大小 |
| --- | --- | ---: |
| [piaojian-models-v1.zip](https://github.com/jimi144/piaojian-receipt-ocr/releases/download/v1.0.0/piaojian-models-v1.zip) | V0 和三轮反馈组、随机组的 YOLO 检测权重、OCR 输出层、静态推理模型、对应的 7 个 FP16 版本和校验记录 | 104.56 MiB |
| [piaojian-data-v1.zip](https://github.com/jimi144/piaojian-receipt-ocr/releases/download/v1.0.0/piaojian-data-v1.zip) | 数据快照、YOLO 框、金额裁剪图和文字、三轮反馈与复核记录、独立测试标签和结果 | 3.57 MiB |
| [piaojian-pretrained-v1.zip](https://github.com/jimi144/piaojian-receipt-ocr/releases/download/v1.0.0/piaojian-pretrained-v1.zip) | 上游 YOLO11n 和 PP-OCRv5 mobile 预训练参数 | 118.39 MiB |

### 恢复到本机

在 Windows 的仓库根目录执行下面的命令。已有完整 YOLO 环境时直接执行最后一行。恢复脚本使用 Python 3.11 和 Pillow 13.0.0，确保重建的 PNG 与封存清单逐字节一致。不要在 OCR 环境里替换 Pillow。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "Pillow==13.0.0" "httpx==0.29.0"
.\.venv\Scripts\python.exe .\restore_data.py
```

默认下载前两个包，并从 [SROIE](https://huggingface.co/datasets/rajistics/sroie) 和 [WildReceipt](https://github.com/open-mmlab/mmocr/blob/main/dataset_zoo/wildreceipt/metafile.yml) 恢复 30 张冷启动票、99 张候选票及三轮用到的原图和标注预览。7 个版本共 390 条训练和验证记录，去重后是 96 张票。**恢复文件不会启动训练、部署或送标。** 启动工作台还需下文的 GPU 环境。

- 准备微调时，在完整的 YOLO 环境执行 `.\.venv\Scripts\python.exe .\restore_data.py --training`。它会再获取预训练包和 PaddleOCR v3.3.2 源码，并校验所用的配置与参数。
- 需要测试原图时增加 `--evaluation`，需安装 `polars`。脚本会恢复 [SROIE 测试集](https://huggingface.co/datasets/rth/sroie-2019-v2) 100 张、WildReceipt 测试集 60 张及扩展验证 15 张。测试票只用于评估。
- 网络不稳定时可把手动下载的三个 ZIP 原封不动放入 `.cache/piaojian/`，再执行相同命令。上游原图和源码也已缓存时可用 `--offline`。脚本会复用匹配的文件，同名文件内容不一致时保留本地版本并停止。
- 查看数据时，先打开 `round15/storage/seed/manifest.json` 和 `round15/storage/live/sets/`。每个包内的 `release-notes/` 提供来源说明及文件校验值。公开包不包含完整票面、个人上传、登录凭据或 Label Studio 数据库。请遵守上游数据和模型的使用条件。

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

## 只运行源码测试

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

恢复脚本按下面的目录放置文件。检测环境使用 PyTorch 2.9.1+cu126，识别环境使用 PaddlePaddle GPU 3.3.1。仅恢复模型和数据时无需安装 GPU 框架。

- `round15/storage/seed`、`reserve`、`fixtures` 存放冷启动样本、候选池和隔离清单。实验从 30 张票起步，24 张训练、6 张验证。两组每轮各新增 15 张。
- `round15/storage/live` 下的 `jobs`、`models`、`sets` 和 `rounds` 存放配套模型、封存记录、数据版本和轮次记录。启动至少要有匹配的 V0 版本及其清单。
- `data/sroie` 与 `round15/扩展验证15` 提供原始数据和分区校验所需的文件。训练还使用 `round15/models` 与 `round15/.cache` 中的 PP-OCRv5 预训练参数和 PaddleOCR 源码。
- 复用已有快照时无需重新生成候选池。若要从头运行 `bootstrap.py`，还需要原始 WildReceipt 材料及旧数据排除清单。

只做识别可直接双击 `start_online.cmd`。首次送标前请使用 `start_label.cmd` 初始化本机标注服务，账号只保存在本机。原三轮的任务号用于追溯历史，新的用户测试会创建自己的标注任务。

| 入口 | 地址 |
| --- | --- |
| `start_round15.cmd` 三轮对照 | http://127.0.0.1:8778/ |
| `start_user_test.cmd` 用户测试与迭代 | http://127.0.0.1:8778/user-test |
| `start_online.cmd` 在线识别与版本管理 | http://127.0.0.1:8778/online |
| `start_label.cmd` Label Studio | http://127.0.0.1:8091/ |

详细操作见[自选训练与用户测试](round15/自选训练与用户测试.md)和[在线识别与发布](round15/在线识别与发布.md)。
