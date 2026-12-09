"""Image + caption dataset (images are read from disk, captions tokenised with DeBERTa)."""

from PIL import Image
from torch.utils.data import Dataset


class ImageCaptionDataset(Dataset):
    def __init__(self, rows, transform, tokenizer, max_len, img_size, pid2label=None):
        self.rows, self.transform, self.tokenizer = rows, transform, tokenizer
        self.max_len, self.img_size, self.pid2label = max_len, img_size, pid2label

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        d = self.rows[i]
        try:
            img = Image.open(d["path"]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (self.img_size, self.img_size))
        t = self.tokenizer(d.get("caption", "A vehicle."), padding="max_length", truncation=True,
                           max_length=self.max_len, return_tensors="pt")
        pid = self.pid2label[d["id"]] if self.pid2label is not None else d["id"]
        return self.transform(img), t["input_ids"].squeeze(0), t["attention_mask"].squeeze(0), pid, d["filename"]
