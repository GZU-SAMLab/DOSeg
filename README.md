# DOSeg: Domain-Knowledge-Guided Orthogonal Subspace Learning for Camouflaged Pest Instance Segmentation

## Abstract
Timely perception of crop pests in complex field environments is a prerequisite for early prevention and targeted intervention.
Accurate pest instance segmentation delineates pest individuals and pest-occupied areas at the pixel level, providing spatial evidence for incipient infestation detection and targeted control.
However, severe camouflage interference arises from the high similarity between pests and host backgrounds in color, texture, and contour, while subtle morphological differences among related species further intensify fine-grained inter-class confusion.
To address these challenges, we propose DOSeg, a domain-knowledge-guided orthogonal subspace learning framework for camouflaged pest instance segmentation.
Specifically, dual-granularity semantic priors are constructed from fine-grained textual descriptions, preserving target-specific details while introducing category-level exclusion anchors.
To alleviate feature entanglement caused by shared cross-class attributes, an Orthogonal Subspace Purification module is designed to explicitly suppress interference directions from non-target classes.
Finally, semantic-guided mask generation decomposes prediction into semantic anchoring and mask assembly.
Semantic activation maps suppress background responses in advance and improve the robustness of class-aware instance masks without compromising inference efficiency.
In addition, we release PestCamouflage, the first public multimodal segmentation dataset for camouflaged pests, with instance-level pixel masks and fine-grained textual annotations.
Experiments show that DOSeg achieves 76.9\% mAP@50--95, outperforms the compared visual and multimodal baselines, and maintains low inference latency.

## Environment

## Installation

`conda` virtual environment is recommended. 
```bash
conda create -n doseg python=3.10 -y
conda activate doseg

# If you clone this repo, please use this
pip install -r requirements.txt
# Or you can also directly install the repo by this
pip install git+https://github.com/GZU-SAMLab/DOSeg.git#subdirectory=third_party/CLIP
pip install git+https://github.com/GZU-SAMLab/DOSeg.git#subdirectory=third_party/ml-mobileclip
pip install git+https://github.com/GZU-SAMLab/DOSeg.git

wget https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_blt.pt
```

## Dataset

Expected layout under `datasets/PestCamouflage-seg/` (relative to repo root):

```text
datasets/PestCamouflage-seg/
├── PestCamouflage_seg.yaml              # YOLO data config (paths, nc, names)
├── pestcamouflage_segm.json             # full COCO-style JSON (images, captions, annotations)
├── pestcamouflage_segm_train.json       # train split (for embedding generation)
├── pestcamouflage_segm_val.json         # val split
├── pestcamouflage_segm_train.pt         # image-level text embeddings (train)
├── pestcamouflage_segm_val.pt           # image-level text embeddings (val)
├── pestcamouflage_segm_train_class_embedding.pt  # class-level text embeddings
├── images/
│   ├── train/                           # training images
│   └── val/                             # validation images
└── labels/
    ├── train/                           # YOLO segmentation labels (*.txt)
    └── val/
```

Training reads split paths via `PestCamouflage_seg.yaml`.

Dataset link: [PestCamouflage](http://doseg.samlab.cn/method.html)

> Note: The dataset will be publicly released after paper acceptance.

## Pretrained Weights

Weights [links](http://doseg.samlab.cn/method.html):

## Training

Main training entry:

- `train_doseg.py`

Single GPU:

```bash
python doseg.py
```

## Validation

```bash
python val_doseg.py
```

## Text Embedding Preprocessing

We pre-compute the text embeddings for the training set, saved as pestcamouflage_segm_train.pt, using the MobileCLIP text encoder. Simultaneously, we derive the class-level prototypes, saved as pestcamouflage_segm_train_class_embedding.pt.

```bash
python tools/pestcamouflage_generate_text_embedding/generate_embeddings.py \
  --json_file datasets/PestCamouflage-seg/pestcamouflage_segm_train.json \
  --output_dir datasets/PestCamouflage-seg \
  --mode both
```
