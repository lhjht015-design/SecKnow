# SecKnow

在自己的电脑上管理、查询学习资料。把笔记、WP、教材和代码拖进窗口，入库后用关键词、自然语言或整段题干检索。每条结果保留文档位置，便于核对原文。

**仓库不提供个人知识库或模型权重。** 首次启动是空库。没有 GPU、Docker、向量模型或大语言模型，也可以导入、检索和使用自研推理。

## Windows 快速开始

1. 下载仓库并解压到可写的目录。首次启动需要联网安装依赖。
2. 双击根目录的 `Start-SecKnow.cmd`。启动器检查 Python 环境、前端依赖和构建产物，启动本机服务并打开浏览器。缺少 uv 或 Node.js 时，会尝试通过 Windows 的 winget 安装，按系统提示确认。
3. 默认地址为 [http://127.0.0.1:8765](http://127.0.0.1:8765)。已启动时再次双击可打开现有服务。自定义端口以本机配置为准。
4. 将文件拖到网页中，或进入「知识源」点击上传。等待提示入库完成，点击「去检索」。

没有 winget 时，请先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [Node.js](https://nodejs.org/) 22.12 或更高版本。安装 Python 依赖时使用仓库的 `uv.lock`。如果系统拦截下载的脚本，请先阅读并确认来源。启动出错时请保留终端里的错误信息。

双击 `Stop-SecKnow.cmd` 可以关闭工作台和由它启动的 Edge0。请等待当前入库任务完成。关掉浏览器不会停止本机服务。

## 导入和查找

每批最多 20 个文件，默认每个文件最大 256 MiB。原文件保存在 `book/uploads/`，上传后自动校验、拆分、去重、建索引。相同内容、相同解析类型的文件改名后再传会复用已有记录。手工放进 `book/` 的文件可在「知识源」点击增量索引。

| 输入 | 如何处理 |
| --- | --- |
| PDF | 按页提取，保留页码和原页预览。扫描件需要可用的 OCR 引擎与相应语言包 |
| DOCX、MD、MARKDOWN | 识别段落、标题和表格，Markdown 保留代码块 |
| PY | 只读取和解析源码，上传的代码不会运行 |
| TXT、TEXT、LOG、RST、CSV、TSV、JSON、JSONL、YAML、YML | 按文本检索，结构化导出不会自动转换为数据库 |
| SQL、JAVA、C、CPP、JS、TS、GO、RS | 作为文本资料导入 |

其他格式请先导出为上述文档或文本。带密码的文件请先在本机处理。对重要扫描件，请打开「知识源」查看需关注的页。资料库较大时，索引和语义向量更新需要时间，可在处理过程中切换页面。

在查询框按 Enter 检索，Shift + Enter 换行。可用 `《自己的文档名》关键词` 限定范围。题干最长 4,000 字符。使用完整题干时，系统会尝试区分题干和选项，识别可能考点，再结合实际文档的关键词、实体与章节关联寻找相关段落。

## 两种推理方式

- **自研推理**为默认方式。使用全文检索、TF-IDF 和本机知识图谱。对于条件明确的单级分页、无符号整数范围、未压缩图像容量等题型，可显示计算步骤。考点标签属于规则推断，原文证据来自本机资料。缺少条件或遇到不支持的题型时，请核对原文。
- **LLM 推理**需要先在「运行设置」配置本机模型。启用后还需在查询页选择 LLM 推理。每次只发送问题和有限的证据片段到本机服务。没有匹配证据时跳过生成，模型不可用时保留检索结果。请按证据编号核对回答。

检索方式可独立选择。严格词法模式关闭向量和生成请求，混合检索可使用 BGE-M3，增强检索支持已安装的可选重排器。服务端锁定为 `strict-lexical` 时，网页不能开启 LLM。

### BGE-M3 语义检索

打开「运行设置」点击「安装 BGE-M3」。确认后安装语义依赖并下载固定版本的 [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)，需要数 GB 空间。已有模型时可点击「补建向量索引」。此操作会读取本机的活动文档，保留原始资料。首次安装后请重启工作台并选择混合检索。安装进度和错误见 `logs/semantic-setup.log`。

本机向量索引随全文索引版本保存在 `data/dense/`。Milvus 和 Neo4j 为可选组件。独立运行时优先使用现有本地能力，语义组件不可用时仍可通过词法检索查资料。

### Edge0 或其他本机模型

如果已有兼容 OpenAI Chat Completions 的服务，在「运行设置」填入本机的接口地址和模型名，点击「测试连接」，确认后「保存并启用」。测试请求不使用个人资料。仅接受本机回环地址。

本地使用 Edge0 35B 时，先按 [Edge0 官方安装说明](https://github.com/Edge0-AI/Edge0/blob/main/edge0-infer/docs/getting-started.md) 准备 Windows 引擎和已转换的模型目录。

1. 双击 `Configure-Edge0.cmd`，选择可信的 `edge0-infer.exe` 和模型目录里的 `model.json`。无需将大文件复制到项目中。
2. 在「运行设置」点击「启动并启用 Edge0」。默认使用 CPU，监听 `127.0.0.1:18780`，服务地址为 `http://127.0.0.1:18780/v1`，模型别名为 `edge0`。
3. 回到查询页选择「LLM 推理」。关闭 LLM 后不再请求生成。重启工作台后，若模型进程没有运行，再点一次启动按钮。

## 本地数据和更新

| 路径 | 用途 |
| --- | --- |
| `book/` | 自备教材、笔记、WP、上传文件和预览资源 |
| `data/` | 元数据、索引、缓存和本机服务配置 |
| `models/` | 模型文件，仓库仅保留清单 |
| `runtime/` | 可选运行时和 Edge0 文件路径 |
| `.env` | 可选个人配置。默认无需创建，示例使用相对路径 |

升级前先停服务并备份上述目录。请勿将资料、向量文件、个人配置或第三方附件提交到 Git。历史实验报告可作方法参考，原始实验附件和运行结果由使用者在本机保管。请只导入自己有权使用的内容。

以前使用内置笔记的用户，可以在更新前将 `src/secknow/retrieval/study_notes.json` 备份到 `data/study_notes.json`，个人目录存在时会自动显示。新安装直接拖入自己的文件即可。

## 开发与验证

前端使用 React 和 Vite，后端使用 FastAPI、SQLite FTS5 与 NetworkX。默认内置索引工作线程。若另行运行 `python -m secknow.worker`，请为 API 设置 `SECKNOW_EMBEDDED_WORKER=false`。

```powershell
.\scripts\bootstrap.ps1 -Profile strict-lexical
.\.venv\Scripts\python.exe -m pytest tests/unit/test_workspace.py tests/unit/test_document_upload.py
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
```

API 文档位于 [本机接口文档](http://127.0.0.1:8765/api/docs)。工作台面向个人电脑，默认只在本机监听。
