import contextlib
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image
from torch import nn

from forensix.image.io import ImageInput, load_image
from forensix.types import Prediction

_AMP_DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def _amp_context(device: torch.device, precision: str):
    dtype = _AMP_DTYPES.get(precision)
    if dtype is None:
        return contextlib.nullcontext()
    if device.type == "cpu" and dtype == torch.float16:
        return contextlib.nullcontext()  # fp16 autocast isn't broadly accelerated on CPU
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


class ImageDetector:
    """Base class for single-image deepfake / AI-generated image detectors.

    ``transform`` maps an RGB PIL image to a ``(C, H, W)`` tensor with the
    model's upstream evaluation preprocessing. Subclasses implement
    ``_fake_probs`` for a batch of transformed images.
    """

    def __init__(
        self,
        name: str,
        network: nn.Module,
        transform: Callable[[Image.Image], torch.Tensor],
        device: str | torch.device = "cpu",
        threshold: float = 0.5,
        precision: str = "fp32",
    ):
        if precision not in _AMP_DTYPES:
            raise ValueError(f"precision must be one of {tuple(_AMP_DTYPES)}, not {precision!r}")
        self.name = name
        self.transform = transform
        self.threshold = threshold
        self.precision = precision
        self.device = torch.device(device)
        self.network = network.to(self.device).eval()

    def _fake_probs(self, batch: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def predict(self, image: ImageInput) -> Prediction:
        """Score one image: a file path, a PIL image or an RGB uint8 array."""
        return self.predict_batch([image])[0]

    def _prepare_batch(self, images: Sequence[ImageInput]) -> torch.Tensor:
        if self.device.type == "cuda":
            from forensix.batch import _fusable
            from forensix.kernels import center_crop_u8, to_normalized_chw

            if (fused := _fusable(self.transform)) is not None:
                crop_size, mean, std = fused
                crops = [
                    center_crop_u8(
                        im if isinstance(im, np.ndarray) else np.asarray(load_image(im)),
                        crop_size,
                    )
                    for im in images
                ]
                u8 = torch.from_numpy(np.stack(crops)).to(self.device, non_blocking=True)
                return to_normalized_chw(u8, mean, std)
        return torch.stack([self.transform(load_image(im)) for im in images]).to(self.device)

    @torch.inference_mode()
    def predict_batch(
        self, images: Sequence[ImageInput], batch_size: int = 16
    ) -> list[Prediction]:
        probs = []
        with _amp_context(self.device, self.precision):
            for i in range(0, len(images), batch_size):
                batch = self._prepare_batch(images[i : i + batch_size])
                probs += self._fake_probs(batch).float().cpu().tolist()
        return [
            Prediction(model=self.name, fake_prob=float(p), threshold=self.threshold)
            for p in probs
        ]
