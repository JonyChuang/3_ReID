"""Run bounded correctness checks with the real splits and the SSL checkpoint."""

import argparse
import gc
import json
from pathlib import Path
import random
import time

from PIL import Image
import torch
from torchvision import transforms as T

from config import cfg
from datasets import make_dataloader
from loss import make_loss
from model import make_model
from model.sgca import SGCAAdapter
from model.sgca_diagnostics import adapters, gradient_norm
from solver import make_optimizer
from utils.metrics import R1_mAP_eval


def options(dataset, size=None):
    settings = cfg.clone()
    settings.merge_from_file(f'configs/sgca/{dataset}.yml')
    if size:
        settings.INPUT.SIZE_TRAIN = settings.INPUT.SIZE_TEST = list(size)
    settings.SOLVER.IMS_PER_BATCH = 4
    settings.DATALOADER.NUM_INSTANCE = 2
    settings.DATALOADER.NUM_WORKERS = 0
    settings.INPUT.RE_PROB = 1.0
    return settings


def count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def alignment(loader, encoder, device):
    transform = loader.dataset.transform
    before = T.Compose([transform.resize, *transform.geometry.transforms, transform.normalize, transform.erase])
    with Image.open(loader.dataset.dataset[0][0]) as sample:
        sample = sample.convert('RGB')
    for calls in (before, transform):
        torch.manual_seed(123)
        random.seed(123)
        result = calls(sample)
        if calls is before:
            baseline = result
    torch.testing.assert_close(result[:3], baseline, rtol=0, atol=0)
    image = result.unsqueeze(0).to(device)
    assert (image[:, 3:6].amin() >= 0 and image[:, 3:6].amax() <= 1)
    valid = image[:, 6:7].bool()
    assert valid.any() and (~valid).any()
    altered = image.clone()
    altered[:, 3:6] = altered[:, 3:6].masked_fill(~valid, 1)
    torch.testing.assert_close(encoder.structure_map(altered), encoder.structure_map(image), rtol=0, atol=0)


@torch.inference_mode()
def evaluate_subset(model, loader, num_query, device):
    entries = loader.dataset.dataset
    query = entries[0]
    offset = next(i for i in range(num_query, len(entries))
                  if entries[i][1] == query[1] and entries[i][2] != query[2])
    negatives = [i for i in range(num_query, len(entries)) if entries[i][1] != query[1]][:11]
    batch = [loader.dataset[i] for i in [0, offset, *negatives]]
    images = torch.stack([row[0] for row in batch]).to(device)
    features = model(images)
    assert features.shape == (len(batch), 768) and torch.isfinite(features).all()
    torch.testing.assert_close(model(images[:1]), features[:1], atol=4e-5, rtol=4e-5)
    evaluator = R1_mAP_eval(1, max_rank=10, feat_norm=True, reranking=False)
    evaluator.reset()
    evaluator.update((features, [row[1] for row in batch], [row[2] for row in batch]))
    cmc, mean_ap, *_ = evaluator.compute()
    assert len(cmc) >= 10 and 0 <= mean_ap <= 1
    return images[:1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('night600', 'nightreid'))
    parser.add_argument('--size', nargs=2, type=int, metavar=('H', 'W'), default=(128, 64))
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--full-backbone', action='store_true', help='Also update all backbone parameters')
    parser.add_argument('--visual', type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    settings = options(args.dataset, args.size)
    train, _, test, nq, classes, cameras, views = make_dataloader(settings)
    expected = (14462, 2180, 14351, 300) if args.dataset == 'night600' else (15514, 1394, 26111, 500)
    split = (len(train.dataset), nq, len(test.dataset) - nq, classes)
    assert split == expected, (split, expected)
    raw = test.dataset[0][0].unsqueeze(0).to(device)
    counts, parity = {}, {}
    for variant in ('E0', 'E1', 'E2'):
        conf = settings.clone()
        conf.SGCA.ENABLED = variant != 'E0'
        conf.SGCA.KV_SOURCE = 'rgb' if variant == 'E1' else 'structure'
        torch.manual_seed(1234)
        model = make_model(conf, classes, cameras, views).to(device).eval()
        counts[variant] = count(model)
        with torch.inference_mode():
            feature = model(raw)
            if variant == 'E0':
                original = feature.clone()
            else:
                parity[variant] = float((feature - original).abs().max())
                torch.testing.assert_close(feature, original, rtol=0, atol=0)
        if variant != 'E2':
            del model
            gc.collect()
    assert counts['E1'] == counts['E2'] and counts['E0'] < counts['E2']
    layers = adapters(model)
    assert list(layers) == list(range(1, 13))
    assert all(not adapter.out_proj.weight.count_nonzero() and not adapter.out_proj.bias.count_nonzero()
               for adapter in layers.values())
    encoder = model.base.sgca_encoder
    assert not tuple(encoder.prior.parameters())
    initial_encoder = encoder.structure_embed.weight.detach().clone()
    alignment(train, encoder, device)
    image, pid, camera, view = [x.to(device) for x in next(iter(train))]
    assert pid.unique().numel() == 2 and image.shape[1] == 7
    train_full = args.full_backbone or device.type == 'cuda'
    stem = model.base.patch_embed.conv[0].weight
    initial_stem = stem.detach().clone() if train_full else None
    if not train_full:
        model.base.requires_grad_(False)
        model.base.norm.requires_grad_(True)
        encoder.requires_grad_(True)
        for adapter in layers.values():
            adapter.requires_grad_(True)
    for adapter in layers.values():
        adapter.collect = True
    loss_fn, center = make_loss(settings, classes)
    loss_fn.collect_parts = True
    optimizer, _ = make_optimizer(settings, model, center)
    model.train()
    losses = []
    grad = {}
    start = time.monotonic()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        logits, feat = model(image, pid, cam_label=camera, view_label=view)
        loss = loss_fn(logits, feat, pid, camera)
        assert torch.isfinite(loss)
        loss.backward()
        losses.append([value.item() for value in (loss, *loss_fn.parts)])
        assert all(adapter.stats['attention_shape'] == (4, 4, 32, 32) for adapter in layers.values())
        output_grad = [gradient_norm(adapter.out_proj).item() for adapter in layers.values()]
        internal_grad = [[gradient_norm(adapter.q_proj).item(), gradient_norm(adapter.kv_proj).item()]
                         for adapter in layers.values()]
        encoder_grad = gradient_norm(encoder).item()
        assert min(output_grad) > 0
        if step == 0:
            assert not any(value for pair in internal_grad for value in pair) and encoder_grad == 0
        else:
            assert min(value for pair in internal_grad for value in pair) > 0 and encoder_grad > 0
            grad = {'min_output': min(output_grad), 'min_q': min(pair[0] for pair in internal_grad),
                    'min_kv': min(pair[1] for pair in internal_grad), 'encoder': encoder_grad}
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
    seconds = time.monotonic() - start
    assert not torch.equal(encoder.structure_embed.weight, initial_encoder)
    if train_full:
        assert stem.grad is not None and not torch.equal(stem, initial_stem)
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    sample = evaluate_subset(model, test, nq, device)
    with torch.inference_mode():
        tokens = encoder(image, model.base.patch_embed(image[:, :3]))
    assert tokens.shape == (len(image), encoder.grid[0] * encoder.grid[1], 128)
    spatial = settings.SGCA.clone()
    spatial.ATTENTION_TYPE = 'spatial'
    unit = SGCAAdapter(768, 128, spatial).to(device)
    unit.collect = True
    sample_patches = torch.randn(1, 15, 768, device=device)
    sample_structure = torch.randn(1, 15, 128, device=device)
    torch.testing.assert_close(unit(sample_patches, sample_structure, (5, 3)), sample_patches, rtol=0, atol=0)
    assert unit.stats['attention_shape'] == (1, 4, 15, 15)
    if args.visual:
        from tools.visualize_sgca import visualize
        visualize(model, sample, args.visual)
    print(json.dumps({'dataset': args.dataset, 'split': split, 'device': str(device),
                      'grid': encoder.grid, 'parameters': counts, 'extra': counts['E2'] - counts['E0'],
                      'zero_init_max_errors': parity, 'step_losses_total_id_triplet': losses,
                      'step2_gradients': grad, 'updates': len(losses), 'train_seconds': seconds,
                      'full_backbone_update': train_full,
                      'subset_retrieval': 'pass'}), flush=True)


if __name__ == '__main__':
    main()
