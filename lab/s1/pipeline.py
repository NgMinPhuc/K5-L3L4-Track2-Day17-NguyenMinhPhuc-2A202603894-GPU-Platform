"""Section 1 · amp_fp16 + channels_last."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64
BATCH_SIZE = 128
INFER_BATCH = 128
NUM_WORKERS = 2
MEAN = (0.491, 0.482, 0.447)
STD = (0.247, 0.243, 0.262)

torch.backends.cudnn.benchmark = True


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()  # uint8 NCHW
        self.y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def _prep_batch(x: torch.Tensor, dtype=torch.float16) -> torch.Tensor:
    if x.dtype == torch.uint8:
        x = x.to(dtype=dtype).div_(255.0)
    else:
        x = x.to(dtype=dtype)
    if x.shape[-1] != IMAGE_SIZE or x.shape[-2] != IMAGE_SIZE:
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return ((x - mean) / std).to(memory_format=torch.channels_last)


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(
        ParcelImages("train"), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True,
    )


def infer_loader():
    return torch.utils.data.DataLoader(
        ParcelImages("test"), batch_size=INFER_BATCH, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True,
    )


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.to(device=device, memory_format=torch.channels_last)
    model.train()
    scaler = torch.amp.GradScaler("cuda")
    losses = []
    for step, (x, y) in enumerate(loader):
        x = _prep_batch(x.to(device, non_blocking=True), dtype=torch.float16)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())
    return [float(l.item()) for l in losses]


def prepare_for_inference(model, device):
    return model.to(device=device, memory_format=torch.channels_last).eval()


@torch.no_grad()
def infer_step(model, x):
    x = _prep_batch(x, dtype=torch.float16)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        return model(x).float()
