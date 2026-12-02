"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

_MEAN_T = None
_STD_T = None


def _norm_tensors(device, dtype=torch.float32):
    global _MEAN_T, _STD_T
    if _MEAN_T is None or _MEAN_T.device != device or _MEAN_T.dtype != dtype:
        _MEAN_T = torch.tensor(MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
        _STD_T = torch.tensor(STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    return _MEAN_T, _STD_T


def _preprocess_on_device(x: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    x = x.to(dtype=dtype).div_(255.0)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    mean, std = _norm_tensors(x.device, dtype)
    return x.sub_(mean).div_(std)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        # Keep compact uint8 NCHW in RAM; resize & normalize on GPU instead of per-item PIL on CPU
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(d[f"y_{split}"]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

    def __getitems__(self, indices):
        idx = torch.as_tensor(indices, dtype=torch.long)
        return self.x[idx], self.y[idx]


def _collate_batch(batch):
    if isinstance(batch, tuple) and len(batch) == 2:
        return batch
    xs, ys = zip(*batch)
    return torch.stack(xs, 0), torch.stack(ys, 0)


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    pin = torch.cuda.is_available()
    return torch.utils.data.DataLoader(
        ParcelImages("train"), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=pin, collate_fn=_collate_batch,
    )


def infer_loader():
    pin = torch.cuda.is_available()
    return torch.utils.data.DataLoader(
        ParcelImages("test"), batch_size=INFER_BATCH, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin, collate_fn=_collate_batch,
    )


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    losses = []
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    non_blocking = use_amp
    for step, (x, y) in enumerate(loader):
        x = _preprocess_on_device(x.to(device, non_blocking=non_blocking))
        y = y.to(device, non_blocking=non_blocking)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {np.mean(losses[-100:]):.3f}")
    return losses


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    if device.type == "cuda":
        model = model.half()
    return model


@torch.no_grad()
def infer_step(model, x):
    dtype = torch.float16 if x.device.type == "cuda" else torch.float32
    return model(_preprocess_on_device(x, dtype=dtype))
