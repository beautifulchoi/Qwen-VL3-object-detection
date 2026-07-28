# `qwen-vl-finetune/` guidance

This directory is a standalone fine-tuning example. Its data-packing helpers prepare training conversations and assets; they are not dependencies of the inference utilities in `tools/`.

Keep training-data format changes scoped to this directory and follow its README commands. Do not add runtime inference, vLLM serving, or benchmark behavior here.
