# Evaluation

Evaluation runs in **`notebooks/LD-VQN_Test.ipynb`**
([open in Colab](https://colab.research.google.com/github/AdmAnders/LD-VQN-Reid/blob/main/notebooks/LD-VQN_Test.ipynb)),
which calls `tools/test.py`:

```bash
python tools/test.py --dataset vehicleid \
    --data_dir /content/data/vehicleid \
    --caption_dir /content/drive/MyDrive/LD-VQN/captions/vehicleid \
    --weights /content/drive/MyDrive/LD-VQN/weights/ldvqn_vehicleid.pth \
    --out_dir /content/drive/MyDrive/LD-VQN/results
```

`--sizes 800` (VehicleID) or `--sizes 3000 5000` (VeRi-Wild) restricts the test sets. Results are printed and saved to
`results_<dataset>_<weights>.json`.

## Protocol

The protocol is the one used for all numbers in the paper:

- **Captions are used at test time.** Every query and gallery image is encoded together with its own caption.
- Features are the L2-normalised BNNeck outputs; the distance is the squared Euclidean distance.
- **VeRi-776:** `image_query` against `image_test`.
- **VehicleID (test-800 / 1600 / 2400):** every (image, caption) row of the test list is a query against all rows
  ("pair veri_all"); images with two captions appear twice, and all rows of the query image are removed from its
  ranking. Re-ranking builds **one k-reciprocal graph with one node per row** (sparse, so test-2400 fits in Colab RAM),
  on distances (2 − 2·cos)² normalised by their row maximum. mAP and Rank-k are averaged over the queries that have at
  least one true match left. Features are extracted in fp32 with TF32 off.
- **VeRi-Wild (test-3000 / 5000 / 10000):** the official `test_<size>_query` / `test_<size>_gallery` lists.
- In all cases only the entry with the **same file name** as the query is removed from its ranking.
- mAP and CMC Rank-1/5/10 are reported **with and without k-reciprocal re-ranking**
  (k1/k2/λ = 20/6/0.3 for VeRi-776 and VehicleID, 30/10/0.3 for VeRi-Wild).

## Memory

k-reciprocal re-ranking builds dense (query + gallery)² matrices. It is skipped automatically when
query + gallery exceeds 45 000 images (VeRi-Wild test-5000 and test-10000); the numbers without re-ranking are still
reported. `--max_rerank` changes the limit if your machine has more RAM.

Approximate encoding times on an A100: VeRi-776 10 min, VehicleID 45 min, VeRi-Wild 2.5 h (all three test sets).

## Visualization

The last cell of the test notebook draws

- `tools/visualize_attention.py`: where the latent component nodes of a D-TCR block look in the image, given the
  caption (paper, Fig. 9). `--image` / `--caption` take any image and text; `--layer` and `--component` select the
  block and a single node.
- `tools/tsne_visualization.py`: t-SNE of the embeddings of `--num_ids` random test identities (paper, Fig. 11).
