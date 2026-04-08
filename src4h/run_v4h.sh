#!/bin/bash

set -e  # 任一步失败就退出

echo "Start time: $(date)"

python src4h/ingest_chapters.py
python src4h/ingest_chunks.py
python src4h/eval_dev.py

echo "End time: $(date)"
