# LD-VQN: Linguistically Driven Vehicle Query Network for Vehicle Re-Identification

[![Paper](https://img.shields.io/badge/Neurocomputing-2027-blue)](https://doi.org/10.1016/j.neucom.2026.135646)
[![Train in Colab](https://img.shields.io/badge/Colab-Train-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/AdmAnders/LD-VQN-Reid/blob/main/notebooks/LD-VQN_Train.ipynb)
[![Test in Colab](https://img.shields.io/badge/Colab-Test-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/AdmAnders/LD-VQN-Reid/blob/main/notebooks/LD-VQN_Test.ipynb)
[![PyTorch](https://img.shields.io/badge/PyTorch-Colab-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green)](LICENSE)

Official PyTorch implementation of

> **A large-scale multimodal benchmark and linguistically driven network for vehicle re-identification**<br>
> Hidayet Ergin, Ali Seydi Keçeli<br>
> *Neurocomputing*, vol. 713, 135646, 2027. DOI: [10.1016/j.neucom.2026.135646](https://doi.org/10.1016/j.neucom.2026.135646)

LD-VQN is a cross-modal architecture for fine-grained vehicle re-identification that conditions the visual
representation on a natural-language description of the vehicle. Together with the model, the paper introduces
**T2I-VeRi-776, T2I-VehicleID and T2I-VeRi-Wild**: textual descriptions for every image of the three standard
vehicle re-ID benchmarks.

<div align="center">
  <img src="assets/LD-VQN_Architecture.png" alt="LD-VQN architecture" width="92%">
  <p><em>Overall architecture of LD-VQN.</em></p>
</div>

## Highlights

- **Multimodal benchmark:** T2I-VeRi-776, T2I-VehicleID and T2I-VeRi-Wild add dense descriptions of overall shape and
  instance-level details (decals, grille geometry, roof items, ...) to the three benchmarks.
- **Multi-Level Adapter (MLA):** fuses intermediate CLIP ViT-L/14 layers (5, 11, 17, 23), so early texture cues are
  kept next to high-level semantics.
- **Dynamic Text-Conditioned Routing (D-TCR):** the caption predicts the adjacency between latent component nodes;
  the nodes attend to image regions and route the visual evidence back to the text tokens.
- **Orthogonal disentanglement loss:** keeps the latent nodes mutually orthogonal and prevents attention collapse.
- **Ready-to-run on Google Colab:** one notebook for training and one for testing, preset to an A100 GPU.

## Contents

1. [Quick start (Google Colab)](#quick-start-google-colab)
2. [Data preparation](#data-preparation)
3. [Google Drive layout](#google-drive-layout)
4. [Testing](#testing)
5. [Training](#training)
6. [Visualization](#visualization)
7. [Repository structure](#repository-structure)
8. [Reproducibility notes](#reproducibility-notes)
9. [Citation](#citation)
10. [License](#license) · [Contact](#contact)

---

## Quick start (Google Colab)

The code is designed to run on **Google Colab**. There are two notebooks; each link opens a fresh Colab session with an
**A100 GPU / High-RAM** runtime preselected.

| Notebook | What it does | Open |
|---|---|---|
| [`LD-VQN_Train.ipynb`](notebooks/LD-VQN_Train.ipynb) | Trains LD-VQN with the paper's recipe; checkpoints on Drive, resumes automatically | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdmAnders/LD-VQN-Reid/blob/main/notebooks/LD-VQN_Train.ipynb) |
| [`LD-VQN_Test.ipynb`](notebooks/LD-VQN_Test.ipynb) | Evaluates the pretrained weights (or your own), draws attention maps and t-SNE | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdmAnders/LD-VQN-Reid/blob/main/notebooks/LD-VQN_Test.ipynb) |

1. Put the dataset archive, the T2I captions and (for testing) the weights on your Google Drive as shown in
   [Google Drive layout](#google-drive-layout).
2. Open a notebook, set `DATASET = "veri776"`, `"vehicleid"` or `"veriwild"` in the *Settings* cell.
3. *Runtime → Run all.*

Each notebook clones this repository, installs the pinned packages (`requirements.txt`), mounts Drive, extracts the
images to the Colab disk, checks the setup (`tools/check_setup.py`) and then runs `tools/train.py` or `tools/test.py`.

> An A100 requires a Colab Pro / Pro+ or pay-as-you-go plan. If Colab assigns another GPU, choose
> *Runtime → Change runtime type → A100 GPU*.

## Data preparation

Three things are needed. **None of them is stored in this repository.**

| Item | How to get it |
|---|---|
| **Vehicle images** | Request the original datasets from their owners: [VeRi-776](https://vehiclereid.github.io/VeRi/) (by e-mail to the dataset authors), [PKU VehicleID](https://www.pkuml.org/resources/pku-vehicleid.html), [VERI-Wild](https://github.com/PKU-IMRE/VERI-Wild). |
| **T2I captions** (T2I-VeRi-776, T2I-VehicleID, T2I-VeRi-Wild) | By e-mail request to the authors ([Contact](#contact)). Format: [`datasets/README.md`](datasets/README.md). |
| **Pretrained LD-VQN weights** | By e-mail request to the authors ([Contact](#contact)). Details: [`weights/README.md`](weights/README.md). |

> **This repository does not contain or redistribute any vehicle images.** VeRi-776, VehicleID and VERI-Wild belong to
> their original authors and are released for non-commercial research under their own terms. Please cite the original
> papers when you use them.

More detail: [`docs/DATA_PREPARATION.md`](docs/DATA_PREPARATION.md).

## Google Drive layout

Both notebooks use the folder `MyDrive/LD-VQN`. Put the files there with these names; nothing else has to be changed.

```text
MyDrive/LD-VQN/
├── datasets/                              # original archives, as received from the dataset owners
│   ├── VeRi.zip                           #   image_train/ image_query/ image_test/
│   ├── VehicleID_V1.0.zip                 #   image/ train_test_split/
│   └── VeRi-Wild.zip                      #   images/ train_test_split/
├── captions/                              # T2I captions (from the authors)
│   ├── veri776/
│   │   ├── image_train.jsonl
│   │   ├── image_query.jsonl
│   │   └── image_test.jsonl
│   ├── vehicleid/
│   │   ├── train_list_captions.txt
│   │   ├── test_list_800_captions.txt
│   │   ├── test_list_1600_captions.txt
│   │   └── test_list_2400_captions.txt
│   └── veriwild/
│       ├── train_list.txt
│       ├── test_3000_query.txt    test_3000_gallery.txt
│       ├── test_5000_query.txt    test_5000_gallery.txt
│       └── test_10000_query.txt   test_10000_gallery.txt
├── weights/                               # pretrained weights (from the authors), needed for testing only
│   ├── ldvqn_veri776.pth
│   ├── ldvqn_vehicleid.pth
│   └── ldvqn_veriwild.pth
├── outputs/<dataset>/                     # written by the training notebook
└── results/                               # written by the test notebook
```

- The folder structure inside an archive does not matter: `image_train/`, `image/`, `images/` and
  `train_test_split/` are found automatically. Other archive names: change `ARCHIVES` in the *Settings* cell.
- The caption file names are defined in the `CAPTIONS` section of [`configs/<dataset>.yml`](configs).
- Another weights file (e.g. your own `best_model.pth`): change `WEIGHTS` in the *Settings* cell of the test notebook.

## Testing

Open [**LD-VQN_Test**](https://colab.research.google.com/github/AdmAnders/LD-VQN-Reid/blob/main/notebooks/LD-VQN_Test.ipynb),
set `DATASET` and run all cells. The notebook reports **mAP and Rank-1/5/10 with and without k-reciprocal re-ranking**
for every test set and saves them to `MyDrive/LD-VQN/results/results_<dataset>_<weights>.json`.

| Dataset | Test sets | Protocol | Re-ranking (k1, k2, λ) |
|---|---|---|---|
| T2I-VeRi-776 | query / test | `image_query` vs. `image_test` | 20, 6, 0.3 |
| T2I-VehicleID | 800 / 1600 / 2400 | every (image, caption) row of the list is a query against all rows | 20, 6, 0.3 |
| T2I-VeRi-Wild | 3000 / 5000 / 10000 | official query / gallery lists | 30, 10, 0.3 |

The same command outside the notebook:

```bash
python tools/test.py --dataset veri776 --data_dir /content/data/veri776 \
    --caption_dir /content/drive/MyDrive/LD-VQN/captions/veri776 \
    --weights /content/drive/MyDrive/LD-VQN/weights/ldvqn_veri776.pth \
    --out_dir /content/drive/MyDrive/LD-VQN/results
```

More detail (protocol, memory, run times): [`docs/EVALUATION.md`](docs/EVALUATION.md).

## Training

Open [**LD-VQN_Train**](https://colab.research.google.com/github/AdmAnders/LD-VQN-Reid/blob/main/notebooks/LD-VQN_Train.ipynb),
set `DATASET` and run the cells: setup check → optional 20-iteration pipeline test → full training.

- Checkpoints go to `MyDrive/LD-VQN/outputs/<dataset>/` after every epoch. If the Colab session ends, open the notebook
  again and run all cells: training **resumes** from `last_checkpoint.pth` (model, optimizer, scheduler, XBM memory, RNG).
- Every 5 epochs the model is evaluated on the test set and the best one is saved as `best_model.pth`, which the test
  notebook accepts as `WEIGHTS`.
- CE, triplet, Circle and orthogonal losses and the feature norm are logged separately for every epoch
  (`train_log.jsonl`), so a growing loss can be traced to its term.
- Training stops before the first iteration if the training split shares an image or an identity with any test set.

Recipes ([`configs/`](configs)):

| | VeRi-776 | VehicleID | VeRi-Wild |
|---|---|---|---|
| Latent component nodes | 16 | 16 | 4 |
| Batch × accumulation | 32 (8 ids × 4) × 4 | 64 (16 ids × 4) × 4 | 64 (16 ids × 4) × 4 |
| Epochs | 120 | 120 | 120 |
| Fine-tuned DeBERTa layers | all | 9–11 | 9–11 |
| Losses | CE + XBM triplet + orth. | CE + XBM triplet + orth. | CE + Circle + XBM triplet + orth. |
| Triplet / XBM features | raw | L2-normalised | L2-normalised |
| LR schedule | cosine | cosine | OneCycle |

Shared: CLIP ViT-L/14 @ 336 px (layers 18–23 fine-tuned), DeBERTa-v3-base, MLA on CLIP layers 5/11/17/23,
4 D-TCR blocks, GeM + BNNeck, AdamW (1e-6 backbones / 1e-4 new layers), label smoothing 0.1, triplet margin 0.3,
XBM memory 5000, orthogonal loss weight 0.1, fp32. Any value can be overridden with `--opts key=value`.

More detail (outputs, options, smaller GPUs): [`docs/TRAINING.md`](docs/TRAINING.md).

## Visualization

The last cell of the test notebook draws, for the chosen dataset,

- the **D-TCR attention** of the latent component nodes over a query image, conditioned on its caption (paper, Fig. 9),
- a **t-SNE** of the embeddings of 10 random test identities (paper, Fig. 11).

```bash
python tools/visualize_attention.py --dataset veri776 --weights <weights.pth> \
    --image <image.jpg> --caption "A yellow hatchback viewed from the rear." --output attention.png
python tools/tsne_visualization.py --dataset veri776 --data_dir <data> --caption_dir <captions> \
    --weights <weights.pth> --num_ids 10 --output tsne.png
```

## Repository structure

```text
LD-VQN-Reid/
├── notebooks/
│   ├── LD-VQN_Train.ipynb          # Colab: training (A100)
│   └── LD-VQN_Test.ipynb           # Colab: evaluation + visualization (A100)
├── configs/
│   ├── base.yml                    # settings shared by all datasets
│   ├── veri776.yml                 # VeRi-776 recipe
│   ├── vehicleid.yml               # VehicleID recipe
│   └── veriwild.yml                # VeRi-Wild recipe
├── ldvqn/                          # the LD-VQN package
│   ├── config.py                   # YAML loading, --opts overrides
│   ├── models/
│   │   ├── ld_vqn.py               # LD-VQN: CLIP + DeBERTa + MLA + D-TCR + GeM/BNNeck
│   │   ├── mla.py                  # Multi-Level Adapter
│   │   ├── d_tcr.py                # Dynamic Text-Conditioned Routing block
│   │   ├── pooling.py              # GeM pooling
│   │   └── checkpoint.py           # loading released / trained weights
│   ├── losses/
│   │   ├── xbm_triplet.py          # batch-hard triplet with cross-batch memory
│   │   ├── circle.py               # Circle loss (VeRi-Wild)
│   │   └── orthogonal.py           # orthogonal disentanglement loss
│   ├── data/
│   │   ├── locate.py               # finds the image folders in an extracted archive
│   │   ├── captions.py             # caption files -> records (filename, caption, identity)
│   │   ├── dataset.py              # image + caption dataset
│   │   ├── sampler.py              # P x K identity sampler
│   │   └── transforms.py           # augmentations
│   └── evaluation/
│       ├── features.py             # feature extraction
│       ├── metrics.py              # mAP / CMC
│       └── reranking.py            # k-reciprocal re-ranking
├── tools/
│   ├── train.py                    # training (called by LD-VQN_Train)
│   ├── test.py                     # evaluation (called by LD-VQN_Test)
│   ├── check_setup.py              # checks images, captions and weights
│   ├── visualize_attention.py      # D-TCR attention maps
│   └── tsne_visualization.py       # t-SNE of the embeddings
├── datasets/README.md              # caption file names and format
├── weights/README.md               # pretrained weights
├── docs/                           # DATA_PREPARATION.md, TRAINING.md, EVALUATION.md
├── assets/LD-VQN_Architecture.png
├── requirements.txt                # pinned packages installed on Colab
├── CHANGELOG.md
├── CITATION.cff
└── LICENSE
```

## Reproducibility notes

- **Captions are used at test time.** Every query and gallery image is encoded together with its own caption.
- **Disjoint splits.** Training and test identities must not overlap. `tools/train.py` and `tools/check_setup.py`
  verify this for every test set and refuse to train on a split that contains test images or vehicles.
- **Evaluation protocol.** Features are L2-normalised; only the entry with the *same file name* as the query is removed
  from its ranking. This is the protocol used for all numbers in the paper.
- **Model selection.** As in the paper, the model is evaluated on the test set every 5 epochs and the checkpoint with the
  highest mAP is kept.
- **Re-ranking memory.** k-reciprocal re-ranking is skipped automatically when query + gallery exceeds 45 000 images
  (VeRi-Wild test-5000 / 10000), where it would not fit into Colab RAM.
- **Precision and batch size.** The paper used fp32 and the batch sizes above. `--amp bf16` or a smaller batch fit on
  smaller GPUs, but results can then differ from the paper.
- **Pinned versions.** `requirements.txt` pins transformers, tokenizers, sentencepiece and protobuf; PyTorch is the one
  pre-installed on Colab. Checkpoints written with transformers 4.x and 5.x load alike.
- **Seeding.** Runs are seeded (`--seed`, default 42). GPU kernels are not fully deterministic, so a retrained model
  matches the paper within normal run-to-run variance rather than bit for bit.

## Citation

If you use this code, the T2I captions or the pretrained weights, please cite:

```bibtex
@article{ERGIN2027135646,
  title   = {A large-scale multimodal benchmark and linguistically driven network for vehicle re-identification},
  author  = {Hidayet Ergin and Ali Seydi Keçeli},
  journal = {Neurocomputing},
  volume  = {713},
  pages   = {135646},
  year    = {2027},
  issn    = {0925-2312},
  doi     = {10.1016/j.neucom.2026.135646},
  url     = {https://www.sciencedirect.com/science/article/pii/S0925231226030444}
}
```

Please also cite the original VeRi-776, VehicleID and VERI-Wild papers when you use their images.

## License

- **Code:** MIT ([LICENSE](LICENSE)).
- **T2I captions and pretrained weights:** provided by the authors on request for non-commercial research use.
- **Vehicle images:** not included; governed by the licenses of the original datasets.

## Contact

Hidayet Ergin – <hidayetergin@hacettepe.edu.tr> (captions, pretrained weights, questions about the paper)
