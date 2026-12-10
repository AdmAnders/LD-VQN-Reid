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
