<div align="center">
  <img src="assets/molmo-3-lockup-pink.png" alt="Molmo Logo" width="800" style="margin-left:'auto' margin-right:'auto' display:'block'"/>
  <br>
  <br>
  <h1>Molmo 3: Visual grounding and 3D understanding in a fully open VLM</h1>
</div>
<p align="center">
  <a href="https://github.com/allenai/molmo3/blob/main/LICENSE">
    <img alt="GitHub License" src="https://img.shields.io/github/license/allenai/OLMo">
  </a>
  <a href="https://allenai.org/blog/molmo3">
    <img alt="Blog Post" src="https://img.shields.io/badge/Molmo3-blog-F0529C">
  </a>
  <a href="https://allenai.org/papers/molmo3">
    <img alt="Paper" src="https://img.shields.io/badge/Molmo3-paper-blue">
  </a>
  <a href="https://huggingface.co/collections/allenai/molmo3">
    <img alt="Model Checkpoints" src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Models-yellow">
  </a>
  <a href="https://playground.allenai.org/?model=molmo3-8b">
    <img alt="Demo" src="https://img.shields.io/badge/Ai2-Playground-green">
  </a>
</p>

This repository is for Ai2's Molmo 3 vision-language models. Molmo 3 adds
spatial and 3D understanding and grounding to Molmo 2's image, multi-image and video abilities:
pointing and segmentation through dedicated heads, depth and surface normals, camera field of view,
3D boxes, multi-view correspondence, and embodied and spatial reasoning.

See our [blog post](https://allenai.org/blog/molmo3) or [technical report](https://allenai.org/papers/molmo3)
for details. The models are on Hugging Face ([Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B),
[Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B)), and the code can also run the [Molmo 2](https://huggingface.co/collections/allenai/molmo2) checkpoints.

This codebase supports fine-tuning Molmo 3, contains the stage 1 and stage 2 checkpoints in our 
native format, and supports the Molmo 2 datasets and a number of academic datasets. 
When our full set of datasets is released we update the code to include our full training scripts.

## Table of Contents

- [Setup](#setup)
  - [Installation](#installation)
  - [Downloading Data](#downloading-data)
  - [Visualizing Data](#visualizing-data)
  - [Environment](#environment)
- [Fine-tuning](#fine-tuning)
  - [Checkpoints](#checkpoints)
  - [Fine-tuning a Checkpoint](#fine-tuning-a-checkpoint)
- [Evaluation](#evaluation)
  - [Running Evals](#running-evals)
- [Transformers and vLLM](#transformers-and-vllm)
- [Code](#code)
  - [Data Pipeline](#data-pipeline)
  - [Extending Molmo](#extending-molmo)
- [Citation](#citation)

# Setup

## Installation

We recommend Python 3.11. First install [PyTorch](https://pytorch.org) for your platform, then:

```bash
git clone https://github.com/allenai/molmo3.git
cd molmo3
pip install torchcodec
pip install -e ".[train]"
```

Install torchcodec on its own, since its dependencies can break when resolved together with the
others. It decodes video and needs FFmpeg installed. Use `".[all]"` instead of `".[train]"` to also
get the dev tools and the optional kernels (flash-attention 4, flash-linear-attention, torchao).

## Downloading Data

Molmo 3 uses a mix of Hugging Face datasets, stored in the Hugging Face cache (see
[here](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) for how to set it), and
other data stored under `MOLMO_DATA_DIR`. For example, to store everything in `/data/molmo`:

```bash
export MOLMO_DATA_DIR=/data/molmo
export HF_HOME=/data/molmo/huggingface
```

Each dataset class has a `download` method that fetches and prepares its data. Downloads can be
resumed if they are interrupted. `scripts/download_data.py` downloads the data for eval groups (the
groups in `launch_scripts/eval_molmo3.py` and `launch_scripts/eval_er.py`) or for datasets by name:

```bash
python3 scripts/download_data.py single_image,multi_image --n_procs 8
python3 scripts/download_data.py chart_qa,pixmo_cap
```

`all` downloads every eval group and `--list` shows the groups.

Some datasets need a manual download, usually because of their license, for example DocVQA,
InfoQA and ST-VQA from the [RRC site](https://rrc.cvc.uab.es) and some YouTube-sourced videos.
Their `download` methods raise an error that explains where to get the files.

## Visualizing Data

Once downloaded, datasets can be visualized with `scripts/dataset_visualize.py`:

```bash
python3 scripts/dataset_visualize.py chart_qa /path/to/viz/dir
```

This builds an HTML page showing what the data looks like after preprocessing.

## Environment

These environment variables are used:

- `MOLMO_DATA_DIR` and `HF_HOME`: where data is stored (see [Downloading Data](#downloading-data)).
- `HF_TOKEN`: needed for gated Hugging Face datasets (e.g. SA-Co Gold).
- `OPENAI_API_KEY`: needed by the evaluations that use a GPT judge.
- `OLMO_SHARED_FS=1`: set for multi-node jobs that save to a shared or remote file system.
- `HF_DATASETS_OFFLINE=1`: stops Hugging Face `datasets` from checking the Hub for updates once the
  data is downloaded.
- `OMP_NUM_THREADS=8`: a reasonable thread count for torch.


# Fine-tuning

## Checkpoints
Molmo 3 is trained in two stages. We release the model weights after each stage in this repo's
format. The stage 2 checkpoints are the released models; the Hugging Face versions of them are for
inference with `transformers` and vLLM (see [Transformers and vLLM](#transformers-and-vllm)).

| HF Model | Stage 1 Checkpoint | Stage 2 Checkpoint |
|---|---|---|
| [Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) | [Stage 1](https://storage.googleapis.com/oe-training-public/Molmo3-1226/Molmo3-4B-Stage1.tar) | [Stage 2](https://storage.googleapis.com/oe-training-public/Molmo3-1226/Molmo3-4B.tar) |
| [Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B) | [Stage 1](https://storage.googleapis.com/oe-training-public/Molmo3-1226/Molmo3-8B-Stage1.tar) | [Stage 2](https://storage.googleapis.com/oe-training-public/Molmo3-1226/Molmo3-8B.tar) |

Download and untar them to evaluate with this repo. They hold the fp32 weights without optimizer
state. For example:

```bash
wget https://storage.googleapis.com/oe-training-public/Molmo3-1226/Molmo3-4B.tar
tar -xf Molmo3-4B.tar
torchrun --nproc-per-node 8 launch_scripts/eval_molmo3.py Molmo3-4B/step57437 --tasks=chart_qa
```

## Fine-tuning a Checkpoint

`launch_scripts/finetune_molmo3.py` fine-tunes a checkpoint, as an example on RefCOCO, RefCOCO+,
RefCOCOg and gRefCOCO referring expression segmentation. Download the data and the stage 1
checkpoint, then:

```bash
python3 scripts/download_data.py refcoco_train,refcoco_all
torchrun --nproc-per-node 8 launch_scripts/finetune_molmo3.py Molmo3-4B-Stage1/step32322 \
  --save_folder=/path/to/refexp_ft
```

It trains for 3,000 steps at a global batch size of 128, at a learning rate of 2e-5 with a cosine
schedule. The training data leaves out images that are in the RefCOCO-family eval sets. When
training finishes, it evaluates on the val and test sets of RefCOCO, RefCOCO+, RefCOCOg and gRefCOCO
and saves the results in the checkpoint directory. Like the eval scripts, any `TrainConfig` field
can be set on the command line (e.g. `--max_duration=1000` or `--wandb=null`), and `--debug` runs a
small randomly initialized model to check the setup.

To fine-tune on your own data, change `get_train_data` (any dataset config, or a mixture through
`DataLoaderConfig`) and `FINAL_EVALS` at the top of the script. See
[Extending Molmo](#extending-molmo) for adding a dataset.

If you hit OOMs, try reducing device batch size (`--device_train_microbatch_size=2`) and/or 
adding activation checkpoint (`--model.llm.activation_checkpoint=whole_layer`). 

# Evaluation

## Running Evals

`launch_scripts/eval.py` evaluates a checkpoint on a single task:

```bash
torchrun --nproc-per-node 8 launch_scripts/eval.py /path/to/checkpoint --task=chart_qa
```

The `--loss` flag computes the loss instead of generating.

`launch_scripts/eval_molmo3.py` runs groups of evals and saves the metrics and predictions in the
checkpoint directory. Later runs re-use metrics that are already saved.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_TIMEOUT_MINUTES=20 \
  torchrun --nproc-per-node 8 launch_scripts/eval_molmo3.py /path/to/checkpoint \
  --tasks=single_image,multi_image
```

`--tasks` takes a comma-separated list of groups or task names (e.g. `chart_qa` or
`mvbench:test`). The groups are in `TASK_GROUPS` in `launch_scripts/eval_molmo3.py`, including
`single_image`, `multi_image`, `short_video`, `long_video`, `video_pointing`, `video_tracking`,
`refcoco`, `safety` and `omni3d`. Images are evaluated with up to
24 crops by default (`--max_crops`). The embodied-reasoning benchmarks are run with
`launch_scripts/eval_er.py`.

For Omni3D, our reported numbers are `omni3d50_inv/AP3D`: AP3D over each subset's Omni3D-50
categories with boxes ranked by inverse depth. After the six subsets of the `omni3d` group, the
pooled Overall AP is saved as `omni3d_overall`.

Tips:

- `NCCL_TIMEOUT_MINUTES=20` (or higher) helps on long video benchmarks, where processes can finish
  at very different times.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces the chance of running out of memory.
- `--fsdp` shards the model, for large models or high-resolution inputs, but it is very slow so we
recommend avoiding it unless absolutely needed.
- Use `--nnodes` and `--node_rank` with torchrun to evaluate across nodes.

# Transformers and vLLM

The released models have native implementation in `transformers` 5.26 or newer. This repo pins an older
`transformers`, so use a separate environment for them. See the
[Molmo3-4B model card](https://huggingface.co/allenai/Molmo3-4B) for examples covering pointing,
segmentation, depth, surface normals, 3D boxes, video and multi-image input. A minimal example:

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.image_utils import load_image

model_id = "allenai/Molmo3-4B"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": [
    {"type": "image", "image": load_image("https://picsum.photos/id/237/536/354")},
    {"type": "text", "text": "Describe this image."},
]}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
).to(model.device)
output = model.generate(**inputs, max_new_tokens=200)
print(processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

For fast serving, including the pointing and segmentation heads, use the
[molmo3-vllm](https://github.com/allenai/molmo3-vllm) plugin.

# Code

There are four main pieces:

- **Models** extend `ModelBase` (`olmo/models/model.py`) and implement `forward` and `generate`.
  Model configs extend `BaseModelConfig` and also build the preprocessor and collator the data
  pipeline uses. Molmo 3 is in `olmo/models/molmo3`. `olmo/models/molmo`, `olmo/models/molmo2` and
  `olmo/models/molmo_point` load the Molmo 2 and MolmoPoint checkpoints for inference.
- **Data** comes from dataset classes in `olmo/data`, which extend `olmo.data.dataset.Dataset`.
  `DataLoaderConfig` and `IterableDatasetMixture` handle mixing, batching and packing.
- **Evaluation**: evaluators extend `PredictionsEvaluator` and compute metrics from the model's
  predictions and the example metadata. `ModelEvaluator` runs them for the eval scripts.
- **Trainer**: The trainer `Trainer` runs the training loop and does checkpointing and
  in-loop evaluations.

## Data Pipeline

Data loading has four stages:

1. **Dataset**: an example is fetched from a `Dataset` as a dictionary. Examples are kept fairly
   raw so models can preprocess them their own way. For example, pointing examples hold the points
   and a label rather than the text the model is trained on. A `style` field says what kind of
   example it is, and a `metadata` field holds anything evaluation needs.
2. **Formatting**: the model's formatter turns the example into messages, alternating user and
   assistant, plus any images or video. `DataFormatter` does this, including converting points to
   text, applying prompt templates and formatting multiple-choice questions.
3. **Message Preprocessing**: the model's preprocessor tokenizes the messages and visual input into tensors. Images
   are split into crops, with a `token_pooling` array mapping patches to the model's image tokens.
   Models with pointing and segmentation do additional pre-processing and add additional output
   fields to supervise those heads.
4. **Collation**: the model's collator batches the tensors, padding them as needed.

**Message trees**: one image or video can carry several annotations through a `message_lists`
field. Each is formatted separately and flattened into one sequence, with `subsegment_ids` in the
attention mask so the annotations cannot attend to each other.

**Packing**: after preprocessing, short examples can be packed into one sequence to reduce padding,
configured with `PackingConfig`. Packed examples are also separated by `subsegment_ids`, and the
packer's state is saved in checkpoints so runs resume exactly.

## Extending Molmo

Datasets, models and evaluators are added by subclassing their configs. New subclasses must be
imported before loading a config that uses them.

- **Datasets** subclass `BaseDatasetConfig`. Keep datasets deterministic: put randomness in `get`
  using the `rng` it is passed, so runs are reproducible and resume correctly. Keep loading fast,
  and give configs that are not comparable different names, since names are used to save results.
- **Evaluators** subclass `PredictionsEvaluator`. They run on each device separately, so their
  results must be aggregated across devices; there are helper methods for this.
- **Models** subclass `BaseModelConfig`, which builds both the model and its preprocessor.

# Citation

```bibtex
@misc{molmo3,
  title={{Molmo3: Unifying Visual Grounding and 3D Understanding in a Fully Open Vision-Language Model}},
  author={Kim, Chris Dongjoo and Lee, Sangho and Clark, Christopher and Yun, Heeseung and Son, Jaehyeon and Choi, Suhwan and Jung, Yeonseok and Anderson, Taira and Huang, Weikai and Khosla, Savya and Yang, Yue and Shao, Vincent and Cho, Jaemin and Lee, Sangkyu and Tripathi, Rohun and Ren, Jason and Park, Jae Sung and Han, Winson and Kira, Zsolt and Kim, Gunhee and Krishna, Ranjay and Smith, Noah A.},
  howpublished={Technical report, Allen Institute for AI},
  url={https://allenai.org/papers/molmo3},
  year={2026}
}
```

This code is licensed under Apache 2.0. Some training datasets are for academic and non-commercial
research use only; check each dataset's source before use.
