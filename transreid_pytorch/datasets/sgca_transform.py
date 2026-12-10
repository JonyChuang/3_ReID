import torch
import torchvision.transforms as T
from PIL import Image


class AlignedStructureTransform:
    """Keep the baseline RGB augmentation and pack aligned raw RGB plus support."""
    def __init__(self, baseline):
        self.resize, *geometry, self.normalize, self.erase = baseline.transforms
        self.geometry = T.Compose(geometry)

    def __call__(self, image):
        resized = self.resize(image)
        packed = Image.merge('RGBA', (*resized.split(), Image.new('L', resized.size, 255)))
        sample = self.geometry(packed)
        rgb = sample[:3].contiguous()
        normalized = self.normalize(rgb)
        augmented = self.erase(normalized.clone())
        retained = (normalized == augmented).all(dim=0, keepdim=True)
        valid = (sample[3:4] > 0.5) & retained
        # Structural extraction also masks the raw pixels before any spatial convolution.
        return torch.cat((augmented, rgb, valid.to(rgb.dtype)), dim=0)
