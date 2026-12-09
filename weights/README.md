# Pretrained weights

The pretrained LD-VQN weights are **not stored in this repository**. They are provided by the authors on request
for non-commercial research use: e-mail **hidayetergin@hacettepe.edu.tr** with your name, affiliation and intended use.

| File | Dataset | Latent nodes | Test sets |
|---|---|---|---|
| `ldvqn_veri776.pth`   | T2I-VeRi-776  | 16 | query / test |
| `ldvqn_vehicleid.pth` | T2I-VehicleID | 16 | 800 / 1600 / 2400 |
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
latent component nodes and D-TCR blocks from the file, and accepts

- the released weights,
- `best_model.pth` and `last_checkpoint.pth` written by `tools/train.py`,
- checkpoints saved with transformers 4.x (`vision_encoder.vision_model.*` keys) or 5.x (`vision_encoder.*`).
