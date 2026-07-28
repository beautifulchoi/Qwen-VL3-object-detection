# `tools/` guidance

Use `infer.py` for the small text-only batch: `questions.txt` supplies one plain-text question per non-empty, non-comment line, and `inference_results.json` is its generated JSON array. The model is cached per run; build a `user` message whose content contains only a `text` item, then trim prompt tokens before decoding.

Detection runners are a separate vLLM-only boundary. `run_vlm_detection.py` and `run_reference_bbox_detection.py` may use processor multimodal payloads and `qwen_vl_utils`; text-only utilities and memory experiments must not.

Match the existing command-line convention for standalone runners: `argparse`, `Path` values, explicit defaults, and `parser.error` for invalid options. Validate with the Python 3.10 virtual environment:

```bash
.venv/bin/python -m py_compile tools/<script>.py
.venv/bin/python tools/<script>.py --help
```
