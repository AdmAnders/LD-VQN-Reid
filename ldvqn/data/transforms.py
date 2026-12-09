"""Image transforms (basic: VeRi-776 / VehicleID, strong: VeRi-Wild)."""

from torchvision import transforms

# ---------------------------------------------------------------- transforms / dataset / sampler
MEAN, STD = [0.481, 0.457, 0.408], [0.268, 0.261, 0.275]   # CLIP normalisation


def build_transforms(cfg):
    size = (cfg["img_size"], cfg["img_size"])
    normalize = transforms.Normalize(MEAN, STD)
    if cfg["augment"] == "strong":       # VeRi-Wild recipe
        train = transforms.Compose([
            transforms.Resize((380, 380)), transforms.RandomCrop(size), transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            transforms.ToTensor(), normalize,
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.4), ratio=(0.3, 3.3), value=0)])
    else:
        train = transforms.Compose([transforms.Resize((350, 350)), transforms.RandomCrop(size),
                                    transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])
    test = transforms.Compose([transforms.Resize(size), transforms.ToTensor(), normalize])
    return train, test
