"""Family-stratified problem-paired analysis of four frozen decoding modes."""

from collections import defaultdict
import math
import random
import statistics

from ncm_lab.block8.commitment_data import COHORTS
from ncm_lab.block8.commitment_inference import MODES
from ncm_lab.block8.panel_statistics import mcnemar, percentile

CONTRASTS = (('native8', 'adapted_ar'), ('native8', 'native1'), ('adapted_ar', 'original_ar'))


def paired(pairs, resamples, seed, charge):
    """Resample problems within family; never count paired wording as new problems."""
    if (not 1 <= len(pairs) <= 256 or type(resamples) is not int or not 1 <= resamples <= 5000
            or len({p['group_id'] for p in pairs}) != len(pairs)
            or any(type(p[k]) is not bool for p in pairs for k in ('left', 'right'))):
        raise ValueError('bounded complete distinct logical-group pairs required')
    strata = defaultdict(list)
    for p in pairs:
        strata[p['family']].append(int(p['left']) - int(p['right']))
    strata = dict(sorted(strata.items()))
    rng = random.Random(seed)
    charge(steps=resamples)
    draws = [sum(rng.choice(values) for values in strata.values() for _ in values) / len(pairs)
             for _ in range(resamples)]
    differences = [int(p['left']) - int(p['right']) for p in pairs]
    interval = [percentile(draws, .025), percentile(draws, .975)]
    method = '95% family-stratified logical-group paired percentile bootstrap'
    if len(set(differences)) == 1:
        # A constant empirical distribution has a misleading point interval.
        # Bound unseen pair outcomes by a family union bound, including the
        # possibility of opposite discordance, rather than claiming certainty.
        mass = sum(len(values) / len(pairs) * (1 - (.05 / len(strata)) ** (1 / len(values)))
                   for values in strata.values())
        d = differences[0]
        interval = [max(-1., d - (d + 1) * mass), min(1., d + (1 - d) * mass)]
        method += '; constant differences use conservative family binomial bounds'
    gains = sum(p['left'] and not p['right'] for p in pairs)
    losses = sum(p['right'] and not p['left'] for p in pairs)
    return dict(logical_groups=len(pairs), left_correct=sum(p['left'] for p in pairs),
        right_correct=sum(p['right'] for p in pairs), gains=gains, losses=losses,
        difference=sum(differences) / len(pairs), interval95=interval, interval_method=method,
        resamples=resamples, seed=seed, nominal_mcnemar_p=mcnemar(gains, losses),
        family_groups={k: len(v) for k, v in strata.items()},
        case_interval_excludes_training_seed_uncertainty=True)


def summary(rows):
    code = [r for r in rows if r['domain'] == 'code']
    return dict(conversations=len(rows), logical_groups=len({r['group_id'] for r in rows}),
        complete_correct=sum(r['complete_correct'] for r in rows),
        task_correct=sum(r['task_correct'] for r in rows),
        eos=sum(r['generation']['eos_genuine'] for r in rows),
        exact_reference=sum(r['exact_reference'] for r in rows),
        code_cases=len(code), functional_code_pass=sum(r['code'].get('passed') is True for r in code),
        code_complete_correct=sum(r['complete_correct'] for r in code),
        code_unadmitted=sum(not r['code'].get('executed') for r in code),
        output_tokens=sum(len(r['generation']['token_ids']) for r in rows),
        generation_backbone_calls=sum(r['generation']['backbone_calls'] for r in rows),
        families={f: dict(cases=sum(r['family'] == f for r in rows),
            complete_correct=sum(r['complete_correct'] for r in rows if r['family'] == f))
            for f in sorted({r['family'] for r in rows})})


def slots(rows, field, matched_only=False):
    """Average within conversation first; report valid token counts separately."""
    result = []
    for slot in range(8):
        means, accuracies, valid = [], [], 0
        for row in rows:
            views = [v for v in row.get(field, []) if v['valid_positions'] > slot
                and (not matched_only or v.get('prefix_matches_reference', True))]
            if views:
                ce = [v['token_ce'][slot] for v in views]
                if any(not math.isfinite(v) for v in ce):
                    raise ValueError('finite reference-position observations required')
                means.append(statistics.mean(ce))
                accuracies.append(statistics.mean(int(v['correct'][slot]) for v in views))
                valid += len(views)
        result.append(dict(slot=slot + 1, conversations=len(means), valid_position_observations=valid,
            mean_conversation_nll=statistics.mean(means) if means else None,
            mean_conversation_accuracy=statistics.mean(accuracies) if accuracies else None))
    return result


def analyze(corpus, outputs, policy, charge=lambda **kw: None):
    rows = corpus['records']
    if (not 1 <= len(rows) <= 768 or set(outputs) != set(MODES)
            or any(set(values) != {r['id'] for r in rows} for values in outputs.values())):
        raise ValueError('all four complete frozen diagnostic panels required')
    for mode, values in outputs.items():
        for source in rows:
            value = values[source['id']]
            if (any(value[k] != source[k] for k in ('id', 'group_id', 'family', 'cohort', 'domain'))
                    or value['mode'] != mode or type(value['complete_correct']) is not bool):
                raise ValueError('paired diagnostic identity/strict outcome changed')
    summaries = {mode: {cohort: summary([outputs[mode][r['id']] for r in rows if r['cohort'] == cohort])
        for cohort in COHORTS} for mode in MODES}
    contrasts = {}
    index = 0
    for left, right in CONTRASTS:
        for cohort in COHORTS:
            chosen = [r for r in rows if r['cohort'] == cohort]
            pairs = [dict(group_id=r['group_id'], family=r['family'],
                left=outputs[left][r['id']]['complete_correct'],
                right=outputs[right][r['id']]['complete_correct']) for r in chosen]
            key = '/'.join((cohort, left + '-minus-' + right))
            contrasts[key] = dict(left=left, right=right, cohort=cohort,
                primary=cohort == 'fresh_long_canonical' and (left, right) == CONTRASTS[0],
                **paired(pairs, policy.bootstrap_resamples, policy.seed + index, charge))
            index += 1
    variants = defaultdict(dict)
    for row in rows:
        if row['cohort'] in COHORTS[1:3]:
            variants[row['group_id']][row['cohort']] = row
    for mode in MODES:
        pairs = []
        for group, variant in sorted(variants.items()):
            if set(variant) != set(COHORTS[1:3]):
                raise ValueError('complete matched wording variants required')
            canonical, alternative = variant[COHORTS[1]], variant[COHORTS[2]]
            pairs.append(dict(group_id=group, family=canonical['family'],
                left=outputs[mode][alternative['id']]['complete_correct'],
                right=outputs[mode][canonical['id']]['complete_correct']))
        contrasts['wording/' + mode] = dict(mode=mode, left='new_template', right='canonical', primary=False,
            **paired(pairs, policy.bootstrap_resamples, policy.seed + index, charge))
        index += 1
    if index != 16:
        raise ValueError('exactly16 registered paired contrasts required')
    positions = {}
    for mode in MODES:
        positions[mode] = {}
        for cohort in COHORTS:
            selected = [outputs[mode][r['id']] for r in rows if r['cohort'] == cohort]
            positions[mode][cohort] = dict(gold_prefix=slots(selected, 'oracle_views'),
                generated_prefix=slots(selected, 'proposal_views'),
                generated_matching_prefix_only=slots(selected, 'proposal_views', True))
    return dict(schema='block8_commitment_diagnostic_analysis_v1',
        conversations=len(rows), logical_groups=len({r['group_id'] for r in rows}),
        summaries=summaries, contrasts=contrasts, position_observations=positions,
        bootstrap_work=16 * policy.bootstrap_resamples, automatic_winner=None,
        limitations=['Paired wording variants are dependent observations of the same problems.',
            'Case intervals are descriptive and do not measure training-seed uncertainty.',
            'Held-in scores measure training fit; fresh cases remain synthetic shared-family tasks.',
            'Causal gold-prefix scoring has within-block gold-token information absent from native prediction.',
            'Generated-prefix reference NLL after divergence is a lexical mismatch probe, not correctness.',
            'Native1 changes both prefix refresh frequency and proposal computation.',
            'No broad quality, mechanism isolation, novelty or quality-matched speed claim.'])
