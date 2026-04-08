# GitHub Upload Guide

这份清单的目标是帮助你把当前项目整理成一个适合放到 GitHub 的仓库。

## 推荐上传的文件和目录

下面这些建议保留：

- `README.md`
- `.gitignore`
- `.env.example`
- `requirements.txt`
- `environment.yml`
- `src/`
- `src4/`
- `src4h/`
- `src6new/`
- `src6p/`
- `milvus/docker-compose.yml`
- `docs/`
- `data/raw/README.md`
- `data/eval/README.md`

如果你只想放“最干净、最容易解释”的主项目版本，也可以只上传：

- `README.md`
- `.gitignore`
- `.env.example`
- `requirements.txt`
- `environment.yml`
- `src/`
- `milvus/docker-compose.yml`
- `docs/`
- `data/raw/README.md`
- `data/eval/README.md`

## 不建议上传的内容

下面这些内容建议排除：

- `.env`
- `milvus/volumes/`
- `data/index/`
- `data/index_*`
- `data/meta/`
- `data/raw/*.pdf`
- `data/eval/*.xlsx`
- `data/eval/dev_with_pred*.xlsx`
- `src6p_12_17/`
- `.DS_Store`
- 本地日志、PID 文件、缓存目录

## 为什么这些内容不要上传

- API Key 和账号信息属于敏感信息
- PDF 教材和评测 Excel 往往涉及版权或内部数据
- 索引、日志和运行卷属于可再生成产物，不适合放源码仓库
- `milvus/volumes/` 是本地容器运行数据，不是项目源码

## 这个仓库里各个版本目录怎么理解

- `src/`：当前最推荐作为主项目展示的版本
- `src4/`：较早版本
- `src4h/`：章节解析实验
- `src6new/`：过渡版本
- `src6p/`：另一条 v6plus 试验线

如果你想让 GitHub 上能看到完整项目演化过程，可以把这些版本目录一起保留。

## 上传前最后检查

- 确认 `.env` 没有被上传
- 确认 `milvus/volumes/` 没有被上传
- 确认没有把 PDF、评测 Excel、索引文件一起传上去
- 确认 `README.md`、`.env.example`、依赖文件都已经存在
