# Pretrained weights

The pretrained LD-VQN weights are **not stored in this repository**. They are provided by the authors on request
for non-commercial research use: e-mail **hidayetergin@hacettepe.edu.tr** with your name, affiliation and intended use.

| File | Dataset | Latent nodes | Test sets |
|---|---|---|---|
| `ldvqn_veri776.pth`   | T2I-VeRi-776  | 16 | query / test |
| `ldvqn_vehicleid.pth` | T2I-VehicleID | 8 (D-TCR v2, CLIP levels 5/11/17/23/24) | 800 / 1600 / 2400 |
| `ldvqn_veriwild.pth`  | T2I-VeRi-Wild | 4  | 3000 / 5000 / 10000 |

## Where to put them

For the Colab notebooks, copy the files to your Google Drive:

```
MyDrive/LD-VQN/weights/ldvqn_veri776.pth
MyDrive/LD-VQN/weights/ldvqn_vehicleid.pth
MyDrive/LD-VQN/weights/ldvqn_veriwild.pth
```

The test notebook reads `MyDrive/LD-VQN/weights/ldvqn_<dataset>.pth`; if you rename a file, change `WEIGHTS`
in its *Settings* cell.

## Format

Each file is a PyTorch `state_dict` of `ldvqn.models.LDVQN`. `tools/test.py` reads the number of classes,
latent component nodes, D-TCR blocks and D-TCR version from the file. The CLIP layers of the Multi-Level Adapter are
taken from `config.json` next to the weights when it exists (written by `tools/train.py`), otherwise from the recipe;
weights trained with other layers need `--opts "clip_layers=[...]"`. It accepts

- the released weights,
- `model_final.pth`, `best_model.pth` and `last_checkpoint.pth` written by `tools/train.py`,
- checkpoints saved with transformers 4.x (`vision_encoder.vision_model.*` keys) or 5.x (`vision_encoder.*`).
