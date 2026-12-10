"""Visualize a fixed sample using the baseline CLS attention and SGCA patch responses."""

import argparse
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torchvision import transforms as T

from config import cfg
from model import make_model
from model.sgca_diagnostics import adapters


@torch.inference_mode()
def visualize(model, image, output):
    model.eval()
    backbone = model.base
    encoder = backbone.sgca_encoder
    if encoder.prior is None:
        raise ValueError('Visualization with a CIConv-W map requires KV_SOURCE=structure.')
    grid = encoder.grid
    rgb = (image[:, :3].float() * encoder.std + encoder.mean).clamp(0, 1)
    prior = encoder.structure_map(image)[0, 0].cpu()
    attention = {}

    def record(layer, _module, _inputs, scores):
        attention[layer] = scores[0, :, 0, 1:].float().mean(0).reshape(grid).cpu()

    layers = adapters(model)
    handles = [block.attn.attn_drop.register_forward_hook(partial(record, index))
               for index, block in enumerate(backbone.blocks, 1)]
    try:
        for adapter in layers.values():
            adapter.capture = True
        model(image)
    finally:
        for handle in handles:
            handle.remove()
        for adapter in layers.values():
            adapter.capture = False
    fig, axes = plt.subplots(len(backbone.blocks) + 1, 4, figsize=(8, 2 * (len(backbone.blocks) + 1)))
    axes[0, 0].imshow(rgb[0].permute(1, 2, 0).cpu())
    axes[0, 0].set_title('RGB')
    axes[0, 1].imshow(prior, cmap='gray', vmin=-0.5, vmax=1.8)
    axes[0, 1].set_title('Tuned CIConv-W')
    for index, row in enumerate(axes[1:], 1):
        if index in layers:
            stats = layers[index].stats
            before, after, residual = (stats[key][0].reshape(grid) for key in ('before', 'after', 'residual'))
            ceiling = max(before.max().item(), after.max().item(), 1e-8)
            limits = (ceiling, ceiling, max(residual.max().item(), 1e-8))
            for ax, key, values, vmax in zip(row, ('before', 'after', 'residual'),
                                            (before, after, residual), limits):
                ax.imshow(values, cmap='magma', interpolation='nearest', vmin=0, vmax=vmax)
                ax.set_title(f'Block {index} {key}')
        row[-1].imshow(attention[index], cmap='viridis', interpolation='nearest')
        row[-1].set_title(f'Block {index} CLS attention')
    for ax in axes.flat:
        ax.axis('off')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--weight', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('opts', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    settings = cfg.clone()
    settings.merge_from_file(args.config)
    settings.merge_from_list(args.opts)
    settings.MODEL.PRETRAIN_CHOICE = 'none'
    state = torch.load(args.weight, map_location='cpu', weights_only=True)
    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, 'module.')
    model = make_model(settings, state['classifier.weight'].shape[0], 0, 0).to(args.device)
    model.load_state_dict(state, strict=True)
    transform = T.Compose([T.Resize(settings.INPUT.SIZE_TEST), T.ToTensor(),
                           T.Normalize(settings.INPUT.PIXEL_MEAN, settings.INPUT.PIXEL_STD)])
    with Image.open(args.image) as source:
        image = transform(source.convert('RGB')).unsqueeze(0).to(args.device)
    visualize(model, image, args.output)


if __name__ == '__main__':
    main()
