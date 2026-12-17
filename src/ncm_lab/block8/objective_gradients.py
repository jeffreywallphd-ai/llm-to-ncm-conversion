"""Tiled full-parameter gradient measurements; no optimizer or parameter writes."""

import math
from statistics import mean, median

import torch
from torch.nn import functional as F


def copy_gradients(model):
    return {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}


def gradient_geometry(model, reference=None, tile_elements=1048576):
    if type(tile_elements) is not int or not 1 <= tile_elements <= 1048576:
        raise ValueError('bounded positive gradient tile required')
    groups = {key: dict(squared_norm=0., reference_squared_norm=0., dot=0.,
        parameters=0, elements=0, gradient_elements=0, reference_elements=0)
        for key in ('all', 'backbone', 'hierarchy')}
    declared = dict(model.named_parameters())
    if reference is not None and not set(reference) <= set(declared):
        raise ValueError('gradient reference parameter names differ')
    for name, p in declared.items():
        grad = p.grad
        base = reference.get(name) if reference is not None else None
        if base is not None and (base.shape != p.shape or base.device != p.device or base.dtype != p.dtype):
            raise ValueError('gradient reference geometry differs')
        norm = base_norm = dot = 0.
        g = grad.detach().reshape(-1) if grad is not None else None
        b = base.reshape(-1) if base is not None else None
        for start in range(0, p.numel(), tile_elements):
            x = g[start:start+tile_elements].float() if g is not None else None
            y = b[start:start+tile_elements].float() if b is not None else None
            if x is not None:
                norm += float(x.square().sum(dtype=torch.float64))
            if y is not None:
                base_norm += float(y.square().sum(dtype=torch.float64))
            if x is not None and y is not None:
                dot += float((x*y).sum(dtype=torch.float64))
        if not all(math.isfinite(v) for v in (norm, base_norm, dot)):
            raise ValueError('nonfinite component gradient')
        for group in ('all', 'backbone' if name.startswith('backbone.') else 'hierarchy'):
            row = groups[group]
            row['parameters'] += 1
            row['elements'] += p.numel()
            row['gradient_elements'] += p.numel() if g is not None else 0
            row['reference_elements'] += p.numel() if b is not None else 0
            row['squared_norm'] += norm
            row['reference_squared_norm'] += base_norm
            row['dot'] += dot
    for row in groups.values():
        row['norm'] = math.sqrt(row['squared_norm'])
        row['reference_norm'] = math.sqrt(row['reference_squared_norm'])
        denominator = row['norm']*row['reference_norm']
        row['cosine_to_native'] = max(-1., min(1., row['dot']/denominator)) if denominator else None
    return groups


@torch.no_grad()
def slot_observations(model, states, answer, eos_ids):
    """Labels and true lengths are consumed after the prompt-only forward."""
    if states.shape[:2] != (1, 8) or not 1 <= len(answer) <= 8:
        raise ValueError('physical8 and true label length required')
    truth = torch.tensor(answer, device=states.device)
    logits = F.linear(states[0, :len(answer)].detach(), model.backbone.lm_head.weight.detach()).float()
    if not bool(logits.isfinite().all()):
        raise ValueError('finite full-vocabulary diagnostic logits required')
    ce = F.cross_entropy(logits, truth, reduction='none')
    predictions = logits.argmax(-1).tolist()
    return [dict(slot=i+1, token_ce=float(loss), correct=prediction==label,
                 prediction=prediction, label=label, is_eos=label in eos_ids)
            for i, (loss, prediction, label) in enumerate(zip(ce, predictions, answer, strict=True))]


def summarize_batches(batches):
    """Describe dependent probe observations; no hypothesis test or case CI."""
    result={}
    for cohort in sorted({b['position_observations'][0]['view']['cohort'] for b in batches}):
        selected=[b for b in batches if b['position_observations'][0]['view']['cohort']==cohort]
        views=[v for b in selected for v in b['position_observations']]
        components={}
        for component in ('text_ce','latent_loss','ar_ce','objective'):
            groups={}
            for group in ('all','backbone','hierarchy'):
                values=[b['components'][component]['geometry'][group] for b in selected]
                norms=[v['norm'] for v in values]
                cosines=[v['cosine_to_native'] for v in values if v['cosine_to_native'] is not None]
                ratios=[b['components'][component]['objective_weight']*v['norm']/
                    b['components']['text_ce']['geometry'][group]['norm']
                    for b,v in zip(selected,values,strict=True)
                    if b['components']['text_ce']['geometry'][group]['norm']>0]
                groups[group]=dict(norm_mean=mean(norms),norm_median=median(norms),
                    cosine_mean=mean(cosines) if cosines else None,
                    cosine_median=median(cosines) if cosines else None,
                    negative_cosine_batches=sum(c<0 for c in cosines),defined_cosine_batches=len(cosines),
                    weighted_norm_ratio_to_native_median=median(ratios) if ratios else None)
            components[component]=dict(batch_loss_mean=mean(b['components'][component]['loss'] for b in selected),
                groups=groups)
        profiles={}
        for backend in ('default_training','math_evaluation'):
            profiles[backend]={}
            for subset in ('all_valid','full_non_eos_views'):
                eligible=views if subset=='all_valid' else [v for v in views if len(v[backend])==8 and not any(
                    s['is_eos'] for s in v[backend])]
                slots=[]
                for index in range(8):
                    values=[v[backend][index] for v in eligible if len(v[backend])>index]
                    slots.append(dict(slot=index+1,observations=len(values),
                        ce_mean=mean(s['token_ce'] for s in values) if values else None,
                        accuracy=mean(int(s['correct']) for s in values) if values else None,
                        eos_labels=sum(s['is_eos'] for s in values)))
                profiles[backend][subset]=dict(views=len(eligible),slots=slots)
        pairs=[(a,b) for v in views for a,b in zip(v['default_training'],v['math_evaluation'],strict=True)]
        result[cohort]=dict(batches=len(selected),views=len(views),
            logical_groups=len({v['view']['group_id'] for v in views}),components=components,positions=profiles,
            backend_top1_disagreements=sum(a['prediction']!=b['prediction'] for a,b in pairs),
            backend_compared_positions=len(pairs),
            backend_ce_absolute_difference_mean=mean(abs(a['token_ce']-b['token_ce']) for a,b in pairs),
            scope='Dependent first/terminal views of selected existing groups; exploratory, no seed or quality inference')
    return result
