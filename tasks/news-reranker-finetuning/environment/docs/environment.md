# GPU Docker Environment

This image provides a Conda-managed Python 3.12 environment with CUDA-enabled PyTorch, TorchVision, TorchCodec, and FAISS GPU, together with the common search, embedding, indexing, document-processing, media, HTTP, and service packages used by the tasks. Installed Python packages include `torch`, `torchvision`, `torchcodec`, `numpy`, `transformers`, `sentence-transformers`, `FlagEmbedding`, `deepspeed`, `faiss-gpu`, `bm25s`, `rank-bm25`, `pyserini`, `hnswlib`, `qdrant-client`, `docling`, `marker-pdf`, `pdf2image`, `pypdfium2`, `CairoSVG`, `av`, `imageio`, `imageio-ffmpeg`, `tiktoken`, `fastapi`, `uvicorn`, `python-multipart`, `requests`, `aiohttp`, `openai`, and `pydantic-settings`.

The task Python interpreter and its installed packages are available at `/opt/conda/bin/python`. Use `/opt/conda/bin/python` and `/opt/conda/bin/pip` when invoking Python or installing packages.

The image also includes the CUDA 13.0 toolkit and runtime, Java 21 runtime, Node.js 24.16.0 with npm 11.13.0, FFmpeg, Poppler utilities, Cairo, Git, curl, `jq`, `build-essential`, `ca-certificates`, `libffi`, `libgomp`, `netbase`, `netcat`, `procps`, `tzdata`, `unzip`, and the related system runtime libraries.

## Task resources

The runtime has 8 CPUs, 32768 MiB RAM, 102400 MiB storage and 1 GPU. Swap is disabled. You have 21600 seconds (6 hours) to train and export your checkpoint.

Work under `/app`; `/task` is read-only. Hugging Face and Transformers run offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) and load only local files. The editable starter is in `/app/starter`:

- `/app/starter/train.sh` runs `train.py` with `/opt/conda/bin/python` and exports `/app/submission/model`.
- `/app/starter/evaluate.py` reports held-out nDCG@5 of a checkpoint and the original model.
- `/app/starter/news_format.py` holds the fixed query/document formatting and the nDCG@5 metric.

Quick interface check (not a quality measurement):

`/app/starter/train.sh --max-steps 1 --batch-size 1 --group-size 2 --max-length 32 --max-queries 8 --output-dir /app/smoke`

Available inputs and the resource policy are in `/task/docs/available_resources.md`.
