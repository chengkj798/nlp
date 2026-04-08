# Project Structure

## 主体目录

### `src/`

当前最完整的一套实现，包含：

- `config.py`：环境变量和路径配置
- `ingest.py`：教材切分、向量索引、BM25 语料构建
- `rag_demo.py`：主 RAG 检索与答案生成逻辑
- `cli_app.py`：命令行交互入口
- `eval_dev.py`：验证集评测
- `test_efund_api.py`：EFund 接口联调脚本

推荐在 GitHub 上把它当作默认展示版本。

## 其他版本目录

### `src4/`

较早版本，重点是 evidence consistency guard。

### `src4h/`

章节解析、章节索引、分章节 chunking 的实验目录。更偏研究和试验，不建议当默认运行版本，但适合保留在 GitHub 展示探索过程。

### `src6new/`

中间演化版本，保留用于对照。

### `src6p/`

另一条 v6plus 实验路线，强调 option-aware 的单选题处理逻辑。

### `src6p_12_17/`

主要是评测输出和日志，不适合作为源码目录展示，建议忽略。

## 数据和部署相关目录

### `data/`

用于放教材、评测集、索引和元数据。

- `data/raw/`：教材 PDF
- `data/eval/`：评测 Excel 和输出结果
- `data/index*`：索引产物
- `data/meta/`：中间元数据

其中原始教材、评测集和索引产物一般不建议上传到 GitHub。

### `milvus/`

- `docker-compose.yml`：可保留
- `volumes/`：本地运行数据，不建议上传

## 推荐给 GitHub 访客看到的最小可读结构

- 根目录说明文件
- `src/` 主版本代码
- `docs/` 补充说明
- `milvus/docker-compose.yml`
- `data/raw/README.md`
- `data/eval/README.md`
