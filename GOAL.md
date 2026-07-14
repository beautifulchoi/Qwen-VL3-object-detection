# GOAL.md

## Goal

Build a minimal, reproducible prompt-driven object detection pipeline using **Qwen3-VL** and **vLLM**.

Given an input image and a prompt in the following form:

```text
detect {[person], [bicycle], [car]}
```

the system must:

1. Extract the requested object classes from the prompt.
2. Ask Qwen3-VL to detect every visible instance of those classes.
3. Parse the model's class labels and bounding boxes.
4. Convert Qwen3-VL's relative bounding-box coordinates to pixel coordinates.
5. Draw the predicted boxes and labels on the original image.
6. Save the rendered image and structured prediction results in an output directory.

This is an inference and visualization task. Do not fine-tune the model unless it becomes strictly necessary, which is not expected for this goal.

## Execution Location

Place this file in an empty parent workspace and start the coding agent from that directory.

The agent should clone the repository into `Qwen3-VL/`, then copy this file to `Qwen3-VL/GOAL.md` so the executed specification is preserved with the implementation.

If the current working directory is already a valid clone of the official Qwen3-VL repository, do not clone it again. Continue in that repository after verifying its remote URL and current commit.

---

## Core Principles

- Prefer the smallest working implementation.
- Do not modify unrelated Qwen3-VL source files.
- Add only the files needed for this object detection pipeline.
- Use deterministic inference settings where possible.
- Do not silently ignore malformed model responses.
- Verify every major step before proceeding.
- Document any hardware or dependency limitation that prevents full execution.

---

## Assumptions

- The environment is Linux-based and has access to at least one NVIDIA GPU.
- CUDA, GPU memory, Python, and PyTorch versions are not known in advance.
- The implementation must inspect the actual environment before choosing package versions or model size.
- Use `Qwen/Qwen3-VL-4B-Instruct` as the default checkpoint when it fits in available GPU memory.
- Fall back to `Qwen/Qwen3-VL-2B-Instruct` if the 4B model cannot run reliably.
- Use a larger model only when the available hardware clearly supports it.
- Use vLLM offline inference unless online serving is materially simpler in the detected environment.
- FlashAttention is optional. Install it only when the hardware, CUDA, PyTorch, and compiler environment are compatible.

---

## Required Deliverables

Create the following minimal structure inside the cloned repository:

```text
Qwen3-VL/
├── GOAL.md
├── requirements_detection.txt
├── test_prompts.txt
├── tools/
│   ├── download_coco_sample.py
│   └── run_vlm_detection.py
├── data/
│   └── coco_sample/
│       ├── images/
│       └── manifest.json
└── outputs/
    ├── images/
    ├── predictions.jsonl
    ├── raw_responses.jsonl
    └── run_summary.json
```

Also add a short usage section to either:

```text
README_DETECTION.md
```

or the existing README, whichever causes fewer unrelated changes. Prefer a separate `README_DETECTION.md`.

Do not commit model weights, downloaded COCO images, caches, or generated output images unless explicitly requested. Add appropriate paths to `.gitignore` only when they are not already ignored.

---

## Phase 1: Clone and Inspect the Repository

### Task

Clone the official repository:

```bash
git clone https://github.com/QwenLM/Qwen3-VL.git
cd Qwen3-VL
```

Before installing or editing anything:

1. Read the repository README.
2. Inspect the official 2D grounding cookbook:
   ```text
   cookbooks/2d_grounding.ipynb
   ```
3. Inspect existing dependency and environment files.
4. Check whether similar inference or visualization utilities already exist.
5. Reuse official logic where practical instead of independently recreating it.

### Verification

Confirm:

- The Git repository is valid.
- The expected README and grounding cookbook exist.
- The current commit hash is recorded in `outputs/run_summary.json` or in the final report.

---

## Phase 2: Inspect the Runtime Environment

Before choosing installation commands, record:

```bash
python --version
nvidia-smi
nvcc --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

If PyTorch is not installed, install a build compatible with the detected CUDA environment.

Do not blindly replace an already working PyTorch installation.

Record at least:

- Operating system
- Python version
- GPU model and count
- GPU memory
- NVIDIA driver version
- CUDA version
- PyTorch version
- vLLM version
- Selected Qwen3-VL checkpoint

### Verification

Run a minimal CUDA tensor operation and confirm that the selected GPU is accessible from Python.

---

## Phase 3: Create an Isolated Environment and Install Dependencies

Prefer a local virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Install the minimum dependencies required by the current Qwen3-VL repository and this task.

The official Qwen3-VL documentation currently requires or recommends at least:

```text
transformers>=4.57.0
accelerate
qwen-vl-utils==0.0.14
vllm>=0.11.0
Pillow
```

Add only directly used packages to `requirements_detection.txt`.

Possible additional packages should be added only when required by the implementation, for example:

```text
requests
tqdm
```

### FlashAttention

Install FlashAttention only if all of the following are true:

- An NVIDIA CUDA GPU is available.
- The installed GPU architecture is supported.
- PyTorch uses a compatible CUDA build.
- A working compiler and CUDA toolkit are available.
- The selected inference path benefits from it.

Candidate installation command:

```bash
pip install -U flash-attn --no-build-isolation
```

A FlashAttention build failure must not block the entire task when standard attention or vLLM kernels work correctly. Record whether FlashAttention was installed, skipped, or failed.

### Verification

Run:

```bash
python -c "import transformers, vllm, qwen_vl_utils, PIL; print('imports-ok')"
```

Also print and record the installed versions.

---

## Phase 4: Download a Small COCO Sample

Create:

```text
tools/download_coco_sample.py
```

The script must download a small, deterministic sample of approximately 8 to 12 images from the official COCO 2017 validation image source.

Requirements:

- Do not download the entire COCO dataset unless selective downloading is impossible.
- Store images under:
  ```text
  data/coco_sample/images/
  ```
- Create:
  ```text
  data/coco_sample/manifest.json
  ```
- The manifest must contain, for each image:
  - local filename
  - source URL
  - COCO image ID when available
  - width and height after download
- Use a fixed list or fixed random seed so repeated runs use the same sample.
- Skip an already valid image unless `--force` is provided.
- Validate that each downloaded file can be opened as an image.
- Fail clearly if too few images were successfully downloaded.

The sample should contain a useful mixture of common COCO categories such as:

```text
person
bicycle
car
dog
cat
chair
dining table
backpack
```

Ground-truth annotations are not required for this initial qualitative goal. Do not add a full COCO evaluation pipeline unless explicitly requested.

### Verification

Run the downloader and confirm:

- At least 8 valid images exist.
- Every manifest entry points to an existing readable image.
- Image dimensions are recorded correctly.
- Re-running without `--force` does not unnecessarily download the same files again.

---

## Phase 5: Create the Test Prompt List

Create:

```text
test_prompts.txt
```

Use one prompt per non-empty line. Lines beginning with `#` are comments.

Include at least these examples:

```text
# Common traffic and human categories
detect {[person], [bicycle], [car]}

# Animals
detect {[dog], [cat]}

# Indoor objects
detect {[chair], [dining table], [backpack]}
```

The parser must support optional whitespace and case differences, while preserving the requested label text for output.

The canonical accepted syntax is:

```text
detect {[OBJECT_1], [OBJECT_2], [OBJECT_3]}
```

Malformed lines must produce a clear error containing the line number and original text.

### Verification

Add a small parser test or assertion covering:

- one class
- multiple classes
- extra whitespace
- malformed braces
- empty class list
- duplicate classes

Duplicate classes should be normalized without changing their first-occurrence order.

---

## Phase 6: Implement Prompt-Driven VLM Detection

Create:

```text
tools/run_vlm_detection.py
```

### Required CLI

Support at least:

```bash
python tools/run_vlm_detection.py \
  --image-dir data/coco_sample/images \
  --prompt-file test_prompts.txt \
  --output-dir outputs \
  --model Qwen/Qwen3-VL-4B-Instruct
```

Also support a single-image, single-prompt mode:

```bash
python tools/run_vlm_detection.py \
  --image path/to/image.jpg \
  --prompt "detect {[person], [car]}" \
  --output-dir outputs
```

Useful optional arguments:

```text
--tensor-parallel-size
--max-model-len
--max-new-tokens
--limit
--overwrite
--seed
```

Do not add options that are not used.

### Inference Backend

Prefer vLLM offline inference using:

- `vllm.LLM`
- `vllm.SamplingParams`
- `transformers.AutoProcessor`
- the Qwen vision preprocessing utility recommended by the repository

Use deterministic generation settings:

```text
temperature = 0
top_p = 1
seed = fixed
```

Use a conservative output token limit appropriate for JSON bounding-box output.

Load the model only once per run.

### Model Prompt

Convert the user's compact prompt into a strict grounding instruction similar to:

```text
Detect every visible instance of the following object classes:
["person", "bicycle", "car"]

Return only a valid JSON array.
Each element must have exactly this form:
{"bbox_2d": [x_min, y_min, x_max, y_max], "label": "<requested class>"}

Use Qwen3-VL relative coordinates in the range 0 to 1000.
Return only objects belonging to the requested classes.
Return [] when none of the requested objects are visible.
Do not include Markdown fences, explanations, counts, or additional keys.
```

Keep the prompt concise and follow the official Qwen3-VL 2D grounding cookbook where its expected format differs.

### Expected Model Output

The preferred parsed schema is:

```json
[
  {
    "bbox_2d": [120, 85, 680, 940],
    "label": "person"
  },
  {
    "bbox_2d": [400, 500, 810, 900],
    "label": "bicycle"
  }
]
```

Qwen3-VL grounding coordinates are relative coordinates. Convert them to original-image pixel coordinates:

```text
x_pixel = round(x_relative / 1000 * image_width)
y_pixel = round(y_relative / 1000 * image_height)
```

Follow the exact convention used by the checked-out official grounding cookbook if it uses a slightly different upper bound such as 999.

### Response Parsing

The parser must:

1. Save the unmodified model response.
2. Attempt strict JSON parsing first.
3. Remove Markdown code fences only when clearly present.
4. Extract the smallest valid top-level JSON array only as a limited fallback.
5. Validate every item.
6. Reject or record malformed items rather than inventing coordinates.
7. Preserve parse errors in the output logs.

For every detection:

- `label` must be a string.
- `label` must match one of the requested classes, using case-insensitive comparison.
- `bbox_2d` must contain exactly four finite numeric values.
- Coordinates must be clamped only after recording the original values.
- Enforce:
  ```text
  x_min < x_max
  y_min < y_max
  ```
- Discard invalid boxes with an explicit recorded reason.
- Do not apply NMS unless repeated-box behavior clearly requires it and the reason is documented.

### Batch Behavior

For the COCO sample test:

- Process every selected image with every non-comment prompt.
- Allow `--limit` to reduce the number of images for a smoke test.
- Continue to the next sample after a per-sample parse failure.
- Return a non-zero exit status only for run-level failures such as model loading failure, missing data, or zero successfully processed samples.

---

## Phase 7: Draw and Save Bounding Boxes

Use Pillow unless the existing repository already provides a simpler suitable utility.

For every image-prompt pair:

1. Open the original image without changing its aspect ratio.
2. Convert validated relative coordinates to pixel coordinates.
3. Draw a visible rectangle for every detection.
4. Draw the class name near the box.
5. Use deterministic class-specific colors.
6. Keep labels readable near image boundaries.
7. Save the rendered image under:
   ```text
   outputs/images/
   ```

Use filenames that identify both the source image and prompt, for example:

```text
000000039769__prompt_001.jpg
```

Do not overwrite existing outputs unless `--overwrite` is provided.

---

## Phase 8: Save Structured Results

### `outputs/raw_responses.jsonl`

Write one JSON object per image-prompt pair containing:

```json
{
  "image": "data/coco_sample/images/000000039769.jpg",
  "prompt_id": "prompt_001",
  "user_prompt": "detect {[person], [bicycle], [car]}",
  "model_prompt": "...",
  "model": "Qwen/Qwen3-VL-4B-Instruct",
  "raw_response": "..."
}
```

### `outputs/predictions.jsonl`

Write one JSON object per image-prompt pair containing:

```json
{
  "image": "data/coco_sample/images/000000039769.jpg",
  "prompt_id": "prompt_001",
  "requested_classes": ["person", "bicycle", "car"],
  "detections": [
    {
      "label": "person",
      "bbox_relative": [120, 85, 680, 940],
      "bbox_pixel": [77, 41, 435, 451]
    }
  ],
  "rendered_image": "outputs/images/000000039769__prompt_001.jpg",
  "parse_status": "ok",
  "warnings": []
}
```

### `outputs/run_summary.json`

Include:

- start and end timestamps
- repository commit hash
- model checkpoint
- runtime and dependency versions
- GPU information
- number of images
- number of prompts
- number of attempted image-prompt pairs
- successful parses
- failed parses
- total detections
- invalid boxes discarded
- output directory
- FlashAttention status

---

## Phase 9: Verify the Results

### Smoke Test

First run only one image and one prompt:

```bash
python tools/run_vlm_detection.py \
  --image-dir data/coco_sample/images \
  --prompt-file test_prompts.txt \
  --output-dir outputs \
  --limit 1
```

Verify:

- The model loads.
- One model response is produced.
- The response is saved.
- JSON parsing succeeds or the failure is clearly logged.
- A rendered image is created.
- The rendered image opens successfully.

### Full Sample Test

Then run the complete small COCO sample.

Verify automatically:

- Every expected input pair has a raw-response record.
- Every successful prediction record follows the required schema.
- All relative coordinates are valid.
- All pixel boxes lie within image boundaries.
- Every predicted label belongs to the requested class set.
- Every referenced rendered image exists and is readable.
- The summary counts match the JSONL files.

### Visual Inspection

Open and inspect several rendered outputs covering:

- at least one image with people
- at least one vehicle-related prompt
- at least one animal prompt
- at least one prompt containing a class absent from the image
- at least one image with multiple detected instances

Check for:

- correct class-to-box association
- gross coordinate scaling errors
- boxes shifted by resizing or padding
- invalid full-image boxes
- duplicated boxes
- unreadable labels
- outputs containing unrequested classes

Do not claim that the pipeline is correct based only on valid JSON. Bounding-box placement must be visually checked.

---

## Definition of Done

The goal is complete only when all of the following are true:

- [ ] The official Qwen3-VL repository has been cloned.
- [ ] The checked-out commit hash has been recorded.
- [ ] A working isolated Python environment has been created.
- [ ] Qwen3-VL dependencies and `vllm>=0.11.0` are installed.
- [ ] FlashAttention was installed when appropriate, or its omission was documented.
- [ ] The selected Qwen3-VL checkpoint loads successfully.
- [ ] A deterministic COCO sample of at least 8 images has been downloaded.
- [ ] `test_prompts.txt` contains valid detection prompts.
- [ ] The compact `detect {[...], [...]}` syntax is parsed correctly.
- [ ] Qwen3-VL returns class-specific bounding-box predictions.
- [ ] Relative coordinates are converted correctly to original-image pixels.
- [ ] Bounding boxes and labels are drawn on output images.
- [ ] Raw responses, parsed predictions, and a run summary are saved.
- [ ] At least one smoke test and one complete sample run have been executed.
- [ ] Output schemas and file existence have been automatically validated.
- [ ] Several output images have been visually inspected.
- [ ] Exact commands, model choice, and known limitations are documented in `README_DETECTION.md`.

---

## Non-Goals

Do not add any of the following unless explicitly requested:

- model fine-tuning
- COCO mAP evaluation
- distributed serving infrastructure
- web UI
- video detection
- segmentation masks
- tracking
- open-vocabulary benchmark comparison
- custom CUDA kernels
- large framework abstractions

---

## Final Report

At completion, provide a concise report containing:

1. Files added or modified.
2. Exact environment and installation commands used.
3. Selected model and why it was chosen.
4. Exact test commands executed.
5. Number of successful and failed samples.
6. Paths to representative rendered outputs.
7. Any grounding, parsing, dependency, or hardware limitations.
8. Any remaining issue that prevents the Definition of Done from being fully satisfied.

Do not report completion when model inference or visual result verification was not actually performed.

---

## Official References

- Qwen3-VL repository:
  `https://github.com/QwenLM/Qwen3-VL`

- Qwen3-VL 2D grounding cookbook:
  `https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/2d_grounding.ipynb`

- vLLM multimodal documentation:
  `https://docs.vllm.ai/en/stable/features/multimodal_inputs/`
