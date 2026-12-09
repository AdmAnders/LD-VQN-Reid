# Changelog

## 1.1.0
- Training stops if the training split shares an image or an identity with any test set
  (`tools/train.py`, `tools/check_setup.py --train`).
- VehicleID recipe: triplet loss and XBM memory on L2-normalised features (`normalize_metric_feat: true`).
- CE, triplet, Circle and orthogonal losses and the mean feature norm are logged per epoch (`train_log.jsonl`);
  training stops on a non-finite loss.
- Resuming refuses a checkpoint written with other epochs / batch size / accumulation / precision / feature
  normalisation.
- Documentation: VehicleID protocol named explicitly ("pair veri_all").

## 1.0.0
- Colab-only release: separate training and test notebooks (A100), YAML recipes, `ldvqn` package,
  setup check, attention and t-SNE visualisation.
