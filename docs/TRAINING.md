# Training

Training runs in **`notebooks/LD-VQN_Train.ipynb`** on a Colab A100 (High-RAM) runtime
([open in Colab](https://colab.research.google.com/github/AdmAnders/LD-VQN-Reid/blob/main/notebooks/LD-VQN_Train.ipynb)).
The notebook calls `tools/train.py`, which can also be run from any Colab cell:

```bash
python tools/train.py --dataset veri776 \
    --data_dir /content/data/veri776 \
    --caption_dir /content/drive/MyDrive/LD-VQN/captions/veri776 \
    --out_dir /content/drive/MyDrive/LD-VQN/outputs/veri776
```

## Recipes

The recipes are the ones behind the reported models and are stored in `configs/`:

| | `configs/veri776.yml` | `configs/vehicleid.yml` | `configs/veriwild.yml` |
|---|---|---|---|
| Latent component nodes | 16 | 8 | 4 |
| MLA CLIP layers | 5, 11, 17, 23 | 5, 11, 17, 23, 24 | 5, 11, 17, 23 |
| D-TCR block | v1 | v2 (ReLU, residual FFN with a 4th LayerNorm, orthogonality on the caption-grounded nodes) | v1 |
| Batch | 32 images (8 ids × 4) | 32 images (8 ids × 4) | 64 images (16 ids × 4) |
| Gradient accumulation | 4 (effective 128) | 8 (effective 256) | 4 (effective 256) |
| Epochs | 120 | 120 | 120 |
| Fine-tuned DeBERTa layers | all | 9–11 | 9–11 |
| Losses | CE + XBM triplet + orthogonal | CE + XBM triplet + orthogonal | CE + Circle + 0.5 × XBM triplet + orthogonal |
| Triplet / XBM features | raw GeM features | raw GeM features | L2-normalised |
| Orthogonal loss | ‖NNᵀ − I‖_F on the learned nodes | ‖NNᵀ − I‖²_F on the grounded nodes, batch mean, fp32 | ‖NNᵀ − I‖_F on the learned nodes |
| Precision | fp32 | bf16 autocast (evaluation in fp32) | fp32 |
| Evaluation | every 5 epochs, query/test | every 5 epochs, test-800, all-vs-all | every 5 epochs, test-3000 |
| Final model | best mAP (`best_model.pth`) | last epoch (`model_final.pth`) | best mAP (`best_model.pth`) |
| LR schedule | cosine (per epoch) | cosine (per epoch) | OneCycle (per optimizer step), max lr 3e-6 / 1e-4 |
| Augmentation | resize 350 + random crop, flip | resize 350 + random crop, flip | resize 380 + random crop, flip, colour jitter, affine, random erasing |
| Re-ranking (k1, k2, λ) | 20, 6, 0.3 | 20, 6, 0.3 | 30, 10, 0.3 |

Shared settings (`configs/base.yml`): CLIP ViT-L/14 @ 336 px with layers 18–23 and the final LayerNorm fine-tuned,
DeBERTa-v3-base (128 tokens), Multi-Level Adapter (CLIP layers per recipe), 4 D-TCR blocks with 8 heads,
GeM pooling + BNNeck, AdamW (lr 1e-6 for the backbones, 1e-4 for the new layers, weight decay 1e-4),
gradient clipping 1.0, label smoothing 0.1, triplet margin 0.3, XBM memory 5000 (used from epoch 7),
orthogonal loss weight 0.1. TF32 is disabled for training and evaluation.

## Outputs

`--out_dir` (on Drive in the notebook) receives

| File | Content |
|---|---|
| `config.json` | the full configuration of the run |
| `last_checkpoint.pth` | model, optimizer, scheduler, XBM memory and RNG state, written after every epoch (VehicleID: also every 100 optimizer updates, with the position inside the epoch) |
| `model_final.pth` | weights after the last epoch |
| `best_model.pth` | weights with the best mAP so far (with re-ranking); VeRi-776 and VeRi-Wild only |
| `eval_log.jsonl` | mAP / Rank-1/5/10 with and without re-ranking at every evaluation |
| `train_log.jsonl` | mean CE, triplet, Circle (VeRi-Wild), orthogonal and total loss, mean feature norm, learning rate and XBM state of every epoch |
| `train.log` | console output (notebook only) |

## Resuming

Colab sessions are limited in time. When a session ends, open the notebook again and run all cells:
`tools/train.py` finds `last_checkpoint.pth` in `--out_dir` and continues where it stopped: from the next epoch,
or (VehicleID, `checkpoint_every_updates: 100`) from the exact batch inside the epoch. The batches of every epoch are
drawn from `seed + epoch`, and the loader has its own random generator, so a resumed run sees the same batches as an
uninterrupted one (bit-identical with `--num_workers 0`).
Resuming requires the same settings: if `last_checkpoint.pth` was written with another number of epochs,
batch size, accumulation, precision or triplet-feature normalisation, `tools/train.py` stops and asks for a new
`--out_dir`.

## Monitoring

The progress bar shows the running mean of every loss term of the current epoch, and one line per epoch is printed
and written to `train_log.jsonl`:

```
[epoch 7] mean losses | total 6.2135 | ce 5.4012 | tri 0.5873 | orth 2.2502 | feat_norm 1.42 | XBM on
```

If the total loss grows, this shows which term causes it. Training stops with a message if a loss becomes NaN or
infinite.

## Train / test separation

Before training, `tools/train.py` checks every test set of the dataset against the training split and stops if
they share an image or an identity. Use the official split lists of VeRi-776, VehicleID and VERI-Wild; a training list
that contains test vehicles makes every test number meaningless. `tools/check_setup.py --train` runs the same check.

## Model selection

The model is evaluated on the test set every 5 epochs (VeRi-776: query/test, VehicleID: test-800,
VeRi-Wild: test-3000). For VeRi-776 and VeRi-Wild the checkpoint with the highest mAP is kept as `best_model.pth`
(`select_best: true`). For VehicleID nothing is selected (`select_best: false`): the evaluations are only logged and
the reported model is the one after the last epoch, `model_final.pth`.

## Options

| Option | Effect |
|---|---|
| `--epochs`, `--batch_size`, `--accum` | override the recipe |
| `--opts key=value ...` | override any key of the YAML files, e.g. `--opts eval_every=10 xbm_size=8000` |
| `--config path.yml` | use another config file (same format as `configs/*.yml`) |
| `--amp bf16` / `--amp off` | override the precision of the recipe (VehicleID: bf16, others: fp32) |
| `--max_iters N` | truncate every epoch to N iterations (pipeline test only) |
| `--seed` | random seed (default 42) |

Changing the batch size changes triplet mining and BatchNorm statistics, and bf16 changes the numerics, so results
can differ from the paper.
