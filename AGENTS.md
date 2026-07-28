# Qwen3-VL repository guidance

This repository contains the upstream Qwen3-VL examples plus local detection work. Keep changes inside the requested subsystem: `tools/` holds runnable utilities, `evaluation/` contains benchmark-specific runners, `qwen-vl-finetune/` is an independent training example, and `qwen-vl-utils/` is a separately packaged utility library.

## Text-only inference

`tools/infer.py` is the text-only path. It reads non-comment lines from `tools/questions.txt`, loads `Qwen/Qwen3-VL-2B-Instruct` once through Transformers, turns each question into a text-only chat message, applies the processor template, generates and decodes the completion, then writes the ordered JSON array to `tools/inference_results.json`. Keep this path free of `vllm`, `qwen_vl_utils`, image, and video imports.

The vLLM boundary is the detection tooling (`tools/run_vlm_detection.py` and `tools/run_reference_bbox_detection.py`), which prepares multimodal requests and uses vLLM deliberately. Do not pull those dependencies or helpers into text-only code.

## Commands and runtime

Use the repository virtual environment, not the host `python`: the host is Python 3.9.5, while `.venv/bin/python` is Python 3.10.12 and has the validated Torch/Transformers stack.

```bash
.venv/bin/python -m unittest tests/test_infer.py
.venv/bin/python tools/infer.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/gpu_memory_experiment.py --gpu-budgets 8,6,4,3,2,1 --output docs/gpu_memory_results.json
```

Do not commit model caches or generated inference JSON. The requested calibration log at `docs/gpu_memory_results.json` is the explicit experiment artifact exception. Preserve unrelated working-tree changes, especially the user-owned deleted `GOAL.md` and `.omo/` files.
