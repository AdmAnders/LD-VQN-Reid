# T2I caption files

The T2I-VeRi-776, T2I-VehicleID and T2I-VeRi-Wild captions are **not stored in this repository**. They are
provided by the authors on request for non-commercial research use: e-mail **hidayetergin@hacettepe.edu.tr**.
Vehicle images are not distributed either; request them from the owners of the original datasets
(see the main [README](../README.md#data-preparation)).

## Where to put them

Copy the files you receive to your Google Drive, one folder per dataset, **with these names**:

| Folder on Drive | Files |
|---|---|
| `MyDrive/LD-VQN/captions/veri776/`   | `image_train.jsonl`, `image_query.jsonl`, `image_test.jsonl` |
| `MyDrive/LD-VQN/captions/vehicleid/` | `train_list_captions.txt`, `test_list_800_captions.txt`, `test_list_1600_captions.txt`, `test_list_2400_captions.txt` |
| `MyDrive/LD-VQN/captions/veriwild/`  | `train_list.txt`, `test_{3000,5000,10000}_query.txt`, `test_{3000,5000,10000}_gallery.txt` |

The names are defined in the `CAPTIONS` section of `configs/<dataset>.yml`.

## Format

Every file (`.jsonl` or `.txt`) is JSON lines, one line per image:

```json
{"filename": "0002_c003_00084280_0.jpg", "id": "0002", "caption": "A yellow hatchback viewed from the rear. ..."}
```

| Field | Required | Notes |
|---|---|---|
| `filename` | yes | image file name |
| `caption`  | yes | natural-language description (a missing caption falls back to `"A vehicle."`) |
| `id`       | no  | vehicle identity. VeRi-776: taken from the file name. VehicleID / VeRi-Wild: looked up in the original `train_test_split/*.txt` lists of the dataset when the field is missing |

Other fields are ignored. `python tools/check_setup.py` reports the number of images and identities found for
every split, and how many image files are missing.
