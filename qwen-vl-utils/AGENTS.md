# `qwen-vl-utils/` guidance

This is the separately packaged `qwen_vl_utils` library (`src/qwen_vl_utils/`), with package metadata and lint settings in `pyproject.toml`. Its purpose is Qwen vision/video preprocessing, so it belongs on multimodal paths only.

Text-only inference and the GPU memory experiment intentionally do not import this package. Keep package changes compatible with its declared Python baseline (`>=3.8`) and run checks from this directory when changing library code.
