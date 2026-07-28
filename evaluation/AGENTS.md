# `evaluation/` guidance

Each benchmark subdirectory owns its runner, dataset helpers, and requirements; keep benchmark assumptions local rather than adding shared behavior at this level. Existing suites include MathVision, ODinW-13, RealWorldQA, VideoMME, and MMMU.

Do not route the lightweight `tools/infer.py` text batch through evaluation code. VideoMME and other multimodal evaluations have their own media-processing requirements.
