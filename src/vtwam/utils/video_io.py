import os
from typing import Iterable

import imageio
import numpy as np
from PIL import Image

from .fs import ensure_dir


def _pad_for_ffmpeg_h264(frame: np.ndarray, macro_block: int = 16) -> np.ndarray:
    h, w = frame.shape[:2]
    rem_h, rem_w = h % macro_block, w % macro_block
    pad_h = (macro_block - rem_h) if rem_h else 0
    pad_w = (macro_block - rem_w) if rem_w else 0
    if pad_h == 0 and pad_w == 0:
        return frame
    return np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


def save_mp4(frames: Iterable[Image.Image], path: str, fps: int = 8):
    ensure_dir(os.path.dirname(path) or ".")
    writer = imageio.get_writer(
        path,
        fps=max(fps, 1),
        codec="libx264",
        format="FFMPEG",
        pixelformat="yuv420p",
    )
    try:
        for frame in frames:
            arr = np.array(frame.convert("RGB"))
            writer.append_data(_pad_for_ffmpeg_h264(arr))
    finally:
        writer.close()
