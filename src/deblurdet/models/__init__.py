from __future__ import annotations

from .nafnet import NAFNet
from .unet import SmallUNet

DEFAULT_WIDTH = {"nafnet": 16, "unet": 32}


def make_cfg(arch: str, width: int | None = None) -> dict:
    width = width or DEFAULT_WIDTH[arch]
    if arch == "nafnet":
        return dict(arch="nafnet", width=width, middle_blk_num=2,
                    enc_blk_nums=[1, 1, 2, 4], dec_blk_nums=[1, 1, 1, 1])
    if arch == "unet":
        return dict(arch="unet", width=width, depth=3)
    raise ValueError(f"unknown arch {arch}")


def build_model(cfg: dict):
    cfg = dict(cfg)
    arch = cfg.pop("arch")
    if arch == "nafnet":
        return NAFNet(width=cfg["width"], middle_blk_num=cfg["middle_blk_num"],
                      enc_blk_nums=tuple(cfg["enc_blk_nums"]), dec_blk_nums=tuple(cfg["dec_blk_nums"]))
    if arch == "unet":
        return SmallUNet(width=cfg["width"], depth=cfg["depth"])
    raise ValueError(f"unknown arch {arch}")


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
