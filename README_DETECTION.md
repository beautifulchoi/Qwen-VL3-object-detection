# Qwen3-VL Prompt-Driven Detection

This adds a minimal offline vLLM pipeline for compact prompts such as:

```text
detect {[person], [bicycle], [car]}
```

The runner asks Qwen3-VL for JSON `bbox_2d` grounding results, parses and validates the response, converts Qwen3-VL's 0-1000 relative coordinates to original-image pixels, renders boxes with labels, and writes raw responses, parsed predictions, and a run summary.

## Environment Used

```bash
apt-get update && apt-get install -y python3.10-venv
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install 'transformers>=4.57.0' accelerate qwen-vl-utils==0.0.14 'vllm>=0.11.0' Pillow
```

The final resolved stack in this environment is Torch `2.11.0+cu130`, vLLM `0.25.1`, Transformers `5.13.1`, qwen-vl-utils `0.0.14`, and Pillow `12.3.0`. vLLM selected its matching Torch/CUDA dependency set during resolution.

FlashAttention was not installed separately because the selected vLLM stack provides its own CUDA attention/runtime kernels. The runner sets `VLLM_USE_FLASHINFER_SAMPLER=0` by default because FlashInfer's sampler path misdetects the available Blackwell GPU in this environment; vLLM falls back to its native sampler.

## Download Sample Images

```bash
.venv/bin/python tools/download_coco_sample.py
.venv/bin/python tools/download_coco_sample.py
```

The second command verifies that existing readable images are reused without `--force`. The manifest is written to `data/coco_sample/manifest.json`; downloaded images are ignored by git.

## Run Detection

Smoke run:

```bash
.venv/bin/python tools/run_vlm_detection.py \
  --image-dir data/coco_sample/images \
  --prompt-file test_prompts.txt \
  --output-dir outputs \
  --limit 1 \
  --overwrite
```

Full sample run:

```bash
LD_LIBRARY_PATH=$PWD/.venv/lib/python3.10/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-} \
.venv/bin/python tools/run_vlm_detection.py \
  --image-dir data/coco_sample/images \
  --prompt-file test_prompts.txt \
  --output-dir outputs \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --overwrite \
  --max-model-len 4096 \
  --max-new-tokens 2048
```

The `LD_LIBRARY_PATH` prefix was used on this machine so vLLM cleanup paths can locate the CUDA 13 NVRTC library installed in the virtualenv.

Qwen3-VL 2B Instruct run with separate outputs:

```bash
LD_LIBRARY_PATH=$PWD/.venv/lib/python3.10/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-} \
.venv/bin/python tools/run_vlm_detection.py \
  --image-dir data/coco_sample/images \
  --prompt-file test_prompts.txt \
  --output-dir outputs_2b_instruct \
  --model Qwen/Qwen3-VL-2B-Instruct \
  --overwrite \
  --max-model-len 4096 \
  --max-new-tokens 2048
```

Lower-memory variant:

```bash
LD_LIBRARY_PATH=$PWD/.venv/lib/python3.10/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-} \
.venv/bin/python tools/run_vlm_detection.py \
  --image-dir data/coco_sample/images \
  --prompt-file test_prompts.txt \
  --output-dir outputs_2b_instruct_lowmem \
  --model Qwen/Qwen3-VL-2B-Instruct \
  --overwrite \
  --max-model-len 4096 \
  --max-new-tokens 2048 \
  --gpu-memory-utilization 0.55
```

`--gpu-memory-utilization` is passed directly to vLLM. The vLLM default is `0.92`, which reserves most free GPU memory for KV cache and execution workspace. Lower values reduce the reservation and maximum concurrency; if set too low, vLLM can fail during initialization because model weights, CUDA graphs, activations, and KV cache no longer fit together.

On this machine, `Qwen/Qwen3-VL-2B-Instruct` reported 81.86 GiB available KV cache at the default utilization and 46.72 GiB with `--gpu-memory-utilization 0.55`. The lower-memory smoke run completed successfully, but vLLM reported lower maximum concurrency.

Single image and prompt:

```bash
.venv/bin/python tools/run_vlm_detection.py \
  --image data/coco_sample/images/000000039769.jpg \
  --prompt "detect {[person], [car]}" \
  --output-dir outputs \
  --overwrite
```

Two-image reference-bbox run:

```bash
LD_LIBRARY_PATH=$PWD/.venv/lib/python3.10/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-} \
.venv/bin/python tools/run_reference_bbox_detection.py \
  --reference-image data/coco_sample/images/000000397133.jpg \
  --reference-box 387,71,501,347 \
  --target-image data/coco_sample/images/000000397133.jpg \
  --output-dir outputs_reference_bbox_2b \
  --model Qwen/Qwen3-VL-2B-Instruct \
  --max-model-len 4096 \
  --max-new-tokens 1024
```

This mode sends two images in one vLLM request. Image 1 is the boxed reference; image 2 is the target image. The prompt asks the model to infer the boxed object's fine-grained visual class or type, then localize target-image objects from that same class/type. It is not intended to track the exact same physical object identity. For example, a boxed retriever should make the model look for all retrievers or very similar retriever-type dogs, not every dog and not only the individual dog in the reference image. Reference-mode output labels are accepted as model-inferred class/type names and are not filtered against a fixed text prompt class list.

Outputs:

```text
outputs/raw_responses.jsonl              # prompt-driven mode
outputs/predictions.jsonl
outputs/run_summary.json
outputs/images/

outputs_reference_bbox_2b/raw_response.jsonl   # reference-bbox mode
outputs_reference_bbox_2b/prediction.json
outputs_reference_bbox_2b/run_summary.json
outputs_reference_bbox_2b/images/
```

## Verification

Parser tests:

```bash
.venv/bin/python -m unittest tests/test_detection_core.py
```

The prompt-driven runner validates that raw/prediction JSONL counts match, summary counts match the JSONL files, rendered images exist and are readable, predicted labels are requested labels, and pixel boxes are inside original image bounds. The reference-bbox runner validates and renders model-inferred class/type labels instead of filtering labels against a fixed requested class list.

Known limitations: this is qualitative grounding, not COCO mAP evaluation. Invalid model items are discarded with explicit warnings rather than repaired. No NMS is applied.
