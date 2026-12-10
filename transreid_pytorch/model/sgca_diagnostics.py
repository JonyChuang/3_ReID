import torch


def adapters(model):
    backbone = getattr(model, 'module', model).base
    return {index: block.sgca for index, block in enumerate(backbone.blocks, 1) if hasattr(block, 'sgca')}


@torch.no_grad()
def gradient_norm(module, scale=1.0):
    norms = [parameter.grad.detach().float().norm() for parameter in module.parameters()
             if parameter.grad is not None]
    return torch.stack(norms).norm() / scale if norms else next(module.parameters()).new_zeros(())


@torch.no_grad()
def snapshot(model, scale=1.0):
    backbone = getattr(model, 'module', model).base
    rows = {}
    for index, adapter in adapters(model).items():
        measures = torch.stack((adapter.stats['ratio'], adapter.stats['entropy'],
                                adapter.out_proj.weight.float().norm(), gradient_norm(adapter, scale))).tolist()
        rows[index] = dict(zip(('residual_ratio', 'attention_entropy', 'output_weight_norm', 'grad_norm'), measures))
    return {'layers': rows, 'encoder_grad_norm': gradient_norm(backbone.sgca_encoder, scale).item()}
