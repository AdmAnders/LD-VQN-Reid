# Data preparation

Three things are needed; none of them is stored in this repository.

## 1. Vehicle images (original datasets)

> This repository does **not** contain or redistribute vehicle images. VeRi-776, VehicleID and VERI-Wild belong to
> their authors and are released for non-commercial research under their own terms. Request them from the owners
> and cite the original papers.

| Dataset | Where to request it | Archive expected on Drive |
|---|---|---|
| VeRi-776 | <https://vehiclereid.github.io/VeRi/> (by e-mail to the dataset authors) | `MyDrive/LD-VQN/datasets/VeRi.zip` |
| PKU VehicleID | <https://www.pkuml.org/resources/pku-vehicleid.html> | `MyDrive/LD-VQN/datasets/VehicleID_V1.0.zip` |
| VERI-Wild | <https://github.com/PKU-IMRE/VERI-Wild> | `MyDrive/LD-VQN/datasets/VeRi-Wild.zip` |

Keep the archives as you received them (`.zip`, `.tar` or `.tar.gz`). The notebooks extract them to the Colab disk
once per session; the code then finds the folders by name, at any depth:

```
VeRi-776:   image_train/  image_query/  image_test/
VehicleID:  image/  and  train_test_split/ (train_list.txt, test_list_800.txt, ...)
VeRi-Wild:  images/ (flat or <vehicle_id>/<image>.jpg)  and  train_test_split/ (train_list.txt, test_3000_query.txt, ...)
```

Use the **official** `train_test_split` lists of VehicleID and VERI-Wild: their training and test identities are
disjoint. `tools/check_setup.py --train` and `tools/train.py` stop if the training split shares an image or an
identity with a test set.

If your archive has another name, or you have an already extracted folder on Drive, change `ARCHIVES` in the
*Settings* cell of the notebook (reading images directly from Drive works but is slow).

## 2. T2I captions

Provided by the authors on request. File names and format: [`datasets/README.md`](../datasets/README.md).

## 3. Pretrained weights (testing only)

Provided by the authors on request. File names and format: [`weights/README.md`](../weights/README.md).

## Check

The notebooks run `tools/check_setup.py` before the long steps. It prints, for every split, the number of images and
identities found and the number of missing image files, and stops with a clear message if something is not where it
is expected.
