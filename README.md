# FundAssistant

FundAssistant 是一个面向基金从业资格考试场景的 RAG 项目。它基于《证券投资基金》教材进行检索增强生成，支持向量检索、BM25、RRF 融合、rerank、选择题答案抽取，以及评测脚本。

当前仓库里包含多个实验版本目录。推荐作为主版本展示和运行的是 `src/`，其余目录保留为不同阶段的实验快照，便于在 GitHub 上完整展示项目演进过程。

## 项目特点

- 基于官方教材 PDF 的问答与做题辅助
- 支持向量检索 + BM25 混合召回
- 支持 rerank、multi-query、selective HyDE
- 支持单选题答案抽取与评测
- 预留了 Milvus 方案，当前主流程默认使用 FAISS

## 推荐主版本

主版本目录：`src/`

推荐使用下面几个入口脚本：

- `python src/ingest.py`：读取教材并构建索引
- `python src/cli_app.py`：启动命令行问答
- `python src/eval_dev.py`：对验证集做批量评测
- `python src/test_efund_api.py`：快速测试 EFund 接口

## 目录说明

- `src/`：当前最完整、最适合作为 GitHub 主展示版本的实现
- `src4/`：较早的 v4 baseline，包含 evidence guard 思路
- `src4h/`：章节解析和章节级索引实验版，部分脚本更偏研究性质
- `src6new/`：中间演化版本
- `src6p/`：另一套 v6plus 方向实验版
- `src6p_12_17/`：评测输出和日志，不建议作为代码主体上传
- `milvus/docker-compose.yml`：本地 Milvus 相关配置
- `milvus/volumes/`：本地运行产物，不应上传到 GitHub
- `data/`：教材、评测集、索引等数据目录
- `docs/`：GitHub 上传说明和项目结构说明

## 环境准备

建议使用 Python 3.10。

安装依赖：

```bash
pip install -r requirements.txt
```

或使用 Conda：

```bash
conda env create -f environment.yml
conda activate fund-assistant
```

## 环境变量

请参考 `.env.example` 创建本地 `.env` 文件。

你至少需要配置：

- `EFUND_BASE_URL`
- `EFUND_API_KEY`
- `EFUND_USER_NAME`
- `EFUND_ACC_TOKEN`
- `EFUND_SOURCE`

`.env` 不要上传到 GitHub。

## 数据文件说明

仓库代码会引用以下私有或大体积文件，但它们当前不应直接提交到 GitHub：

- 教材 PDF：放在 `data/raw/`
- 评测 Excel：放在 `data/eval/`
- 生成出来的 FAISS / BM25 索引：放在 `data/index_*`
- 评测输出 Excel：放在 `data/eval/`

原因通常是版权、隐私、体积和可复现性考虑。你可以在 GitHub 上保留目录说明文件，但不要把这些原始数据和运行产物一起提交。

## 快速开始

1. 按 `.env.example` 创建 `.env`
2. 把教材 PDF 放到 `data/raw/`
3. 运行 `python src/ingest.py` 构建索引
4. 运行 `python src/cli_app.py` 启动命令行问答

如果你有评测集，还可以运行：

```bash
python src/eval_dev.py
```

## GitHub 上传建议

请优先阅读：

- `docs/GITHUB_UPLOAD_GUIDE.md`
- `docs/PROJECT_STRUCTURE.md`

这两份文件已经把“哪些文件该上传、哪些不要上传、每个目录是什么用途”整理好了。
