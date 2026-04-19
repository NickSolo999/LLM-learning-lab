# LLM Learning Lab

A notebook-first lab for learning transformer foundations, Hugging Face workflows, and MLX workflows on Apple Silicon.

## Core idea

This lab now has **three notebook tracks** that share a **single Conda environment**:

1. **Foundations**
   - step-by-step educational notebooks
   - architecture, attention, hyperparameters, and later tokenization/training/inference concepts
2. **HF Transformers**
   - practical local model loading and generation with PyTorch + Transformers
3. **MLX**
   - practical Apple Silicon-native local inference with `mlx-lm`

There is also a **comparisons** area for side-by-side evaluation of the HF and MLX paths.

## Notebook layout

```text
notebooks/
  foundations/
  hf-transformers/
  mlx/
  comparisons/
```

## Shared materials

```text
shared/
  prompts/
  utils/
  plots/
```

## Environment

Use the single Conda environment at the lab root:

```bash
cd ~/Documents/Code/_Github_Repos/llm-learning-lab
conda env create -f environment.yml
conda activate llm-learning-lab
python -m ipykernel install --user --name llm-learning-lab --display-name "LLM Learning Lab"
jupyter lab
```

If you update `environment.yml` later:

```bash
conda env update -f environment.yml --prune
```

## Notebook roles

### Foundations
These are the conceptual, step-by-step notebooks. They should stay structured, commented, and simplified for quick learning.

### HF Transformers
These notebooks focus on:
- tokenizers
- chat templates
- local model loading
- generation controls
- prompt experiments
- MPS behavior

### MLX
These notebooks focus on:
- MLX model loading
- text generation with `mlx-lm`
- sampling experiments
- quantized local model behavior
- Apple Silicon-specific performance observations

### Comparisons
These notebooks focus on:
- same prompt, same settings, different backend
- latency and behavior comparisons
- interpretation of tradeoffs

## Current state

- The original educational notebooks now live under `notebooks/foundations/`.
- Starter notebook scaffolds have been added for HF, MLX, and comparisons.
- Older scaffold-style runtime folders have been removed so the notebook-first layout is now the main lab structure.

## Setup
cd ~/Documents/Code/_Github_Repos/llm-learning-lab
conda env create -f environment.yml
conda activate llm-learning-lab
python -m ipykernel install --user --name llm-learning-lab --display-name "LLM Learning Lab"