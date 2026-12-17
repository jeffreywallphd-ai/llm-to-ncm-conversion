"""Grouped held-in/fresh cases for frozen native-versus-causal diagnosis."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
import re

from ncm_lab.block8.curriculum_data import FAMILIES, task
from ncm_lab.block8.transfer_data import LONG_FAMILIES, exclusion_key, long_task
from ncm_lab.data.tokenization import prompt_tokens
from ncm_lab.runtime.io import canonical_hash

SCHEMA = 'block8_commitment_diagnostic_corpus_v1'
COHORTS = ('held_in_long', 'fresh_long_canonical', 'fresh_long_new_template', 'fresh_short')
INVENTORY_SCHEMAS = {
    SCHEMA, 'block8_parameter_coverage_corpus_v1', 'block8_complete_answer_algorithmic_tasks_v1',
    'block8_long_complete_answer_gate_v1_corpus', 'block8_transfer_cohort_v1',
    'block8_mechanism_cohort_v1',
    'block8_coverage_scaling_corpus_v1',
    'block8_latent_weight_confirmation_v1',
}


def problem_key(row):
    """Conservative parameter identity, independent of the declared wording variant."""
    value = dict(row, prompt=row.get('canonical_prompt', row['prompt']))
    if value['family'] == 'sort16':
        return canonical_hash(['sort16', sorted(map(int, re.findall(r'-?\d+', value['prompt'])))])
    return exclusion_key(value)


def inventory_rows(value):
    if value.get('schema') not in INVENTORY_SCHEMAS:
        raise ValueError('unknown algorithmic inventory schema')
    source = value.get('records', value.get('cases', []))
    if not isinstance(source, list) or len(source) > 10000:
        raise ValueError('bounded inventory rows required')
    result = []
    for item in source:
        if not isinstance(item, dict):
            raise ValueError('inventory records must be objects')
        row = item.get('record', item)
        if isinstance(row, dict) and row.get('family') in (*FAMILIES, *LONG_FAMILIES):
            if not isinstance(row.get('prompt'), str) or not row.get('group_id'):
                raise ValueError('algorithmic inventory lacks prompt/group identity')
            result.append(row)
    return result


def alternative_prompt(raw):
    """One fixed authored wording per family; parameters and answer contract stay fixed."""
    family = raw['family']
    numbers = re.findall(r'-?\d+', raw['prompt'])
    if family == 'sort16':
        return ('Arrange the following integers from least to greatest. Give only the comma-separated '
                'result, with no spaces or explanation: ' + ','.join(numbers))
    if family == 'copy32':
        return ('Reproduce the following integer sequence in its original order. Output only the numbers '
                'and commas, with no spaces: ' + raw['answer'])
    if family == 'json16':
        return ('Make a compact JSON object containing only the key "values". Its array must preserve '
                'the order of these integers. Use no spaces or explanation: ' + ','.join(numbers))
    if family == 'fields8':
        return ('Reproduce these assignments in exactly the given order, separated by semicolons. '
                'Output only the assignments, with no spaces: ' + raw['answer'])
    prefix = 'Write a standalone Python function solve(x) that '
    suffix = '. Return only one closed Python code block, no examples or explanation.'
    if family not in LONG_FAMILIES or not raw['prompt'].startswith(prefix) or not raw['prompt'].endswith(suffix):
        raise ValueError('known authored long-task wording required')
    operation = raw['prompt'][len(prefix):-len(suffix)]
    return ('Provide one closed Python code block defining the standalone function solve(x). '
            'For integer x, this function ' + operation + '. Include no demonstrations or explanation.')


def encode(raw, tokenizer, eos, policy, fixture):
    if fixture:
        prompt = [1, 4]
        answer = [8] * (10 if raw['family'] in LONG_FAMILIES else 1) + [eos]
    else:
        prompt = prompt_tokens(tokenizer, raw['prompt'])
        answer = tokenizer.encode(raw['answer'], add_special_tokens=False) + [eos]
    if (not prompt or len(prompt) > policy.max_prompt_tokens or not 1 <= len(answer) <= 128
            or eos in answer[:-1]):
        raise ValueError('complete diagnostic prompt/reference exceeds frozen token/EOS bounds')
    return prompt, answer


def held_record(row):
    result = deepcopy(row)
    result.pop('gate', None)
    result.update(id='held-' + row['id'], source_id=row['id'], source_record_sha256=canonical_hash(row),
        split='held_in', cohort='held_in_long', variant='held_in', canonical_prompt=row['prompt'])
    return result


def fresh_record(raw, index, cohort, tokenizer, eos, policy, fixture):
    canonical = raw['prompt']
    key = problem_key(raw)
    variant = 'new_template' if cohort == 'fresh_long_new_template' else 'canonical'
    value = dict(raw)
    if variant == 'new_template':
        value['prompt'] = alternative_prompt(raw)
    prompt, answer = encode(value, tokenizer, eos, policy, fixture)
    return dict(id=f'diagnostic-{raw["family"]}-{index}-{variant}',
        split='fresh_short' if cohort == 'fresh_short' else 'fresh_long', cohort=cohort,
        variant=variant, group_id='diagnostic:' + key, exclusion_key=key,
        canonical_prompt=canonical, candidate_index=index, prompt_ids=prompt, answer_ids=answer,
        origin='new_algorithmic_parameters', **value)


def candidates(previous, policy, charge=lambda **k: None):
    """Select the first eligible parameters, deterministically and within24 bounded cells."""
    excluded = {problem_key(row) for row in previous}
    old_groups = {row['group_id'] for row in previous}
    seen = set(excluded)
    selected_raw, attempts = [], 0
    for kind, families, count in (('long', LONG_FAMILIES, policy.fresh_long_per_family),
                                   ('short', FAMILIES, policy.fresh_short_per_family)):
        for family in families:
            selected = 0
            for index in range(4096):
                attempts += 1
                charge(steps=1)
                raw = (long_task(family, index, policy.seed) if kind == 'long' else
                       dict(family=family, **task(family, index, policy.seed, dev=True)))
                key = problem_key(raw)
                if key in seen or 'algorithmic:' + raw['semantic_key'] in old_groups:
                    continue
                selected_raw.append((kind, index, raw))
                seen.add(key)
                selected += 1
                if selected == count:
                    break
            else:
                raise ValueError('finite diagnostic candidate allowance exhausted: ' + family)
    return selected_raw, attempts


def prepare_corpus(tokenizer, eos, held, previous, policy, fixture, charge=lambda **k: None,
                   emit=lambda *a, **k: None):
    emit('authoring_fresh_parameters')
    selected_raw, attempts = candidates(previous, policy, charge)
    records = [held_record(row) for row in held]
    for kind, index, raw in selected_raw:
        cohorts = ('fresh_long_canonical', 'fresh_long_new_template') if kind == 'long' else ('fresh_short',)
        for cohort in cohorts:
            row = fresh_record(raw, index, cohort, tokenizer, eos, policy, fixture)
            charge(source=len(row['prompt_ids']), answer=len(row['answer_ids']), steps=1)
            records.append(row)
    for row in records[:len(held)]:
        charge(source=len(row['prompt_ids']), answer=len(row['answer_ids']), steps=1)
    records.sort(key=lambda row: (COHORTS.index(row['cohort']), row['family'], row['id']))
    value = dict(schema=SCHEMA, records=records, fixture=fixture, seed=policy.seed, eos_ids=[eos],
        template_sha256=canonical_hash(tokenizer.chat_template),
        excluded_prior_keys=sorted({problem_key(row) for row in previous}),
        counts=dict(Counter(row['cohort'] for row in records)),
        logical_groups=len({row['group_id'] for row in records}), candidate_attempts=attempts,
        scope='Held-in and fresh inventoried algorithmic problems with paired wording. No pretraining-overlap exclusion or broad-quality claim.')
    validate_corpus(value, held, previous, policy, fixture, tokenizer, charge)
    if len(json.dumps(value).encode()) > 64 * 1024**2:
        raise ValueError('finite prepared diagnostic artifact allowance exhausted')
    emit('tokenization_completed', counts=value['counts'], logical_groups=value['logical_groups'])
    return value


def validate_corpus(value, held, previous, policy, fixture, tokenizer, charge=lambda **k: None):
    rows = value['records']
    expected_counts = dict(held_in_long=8 * policy.held_per_family,
        fresh_long_canonical=8 * policy.fresh_long_per_family,
        fresh_long_new_template=8 * policy.fresh_long_per_family,
        fresh_short=16 * policy.fresh_short_per_family)
    excluded = {problem_key(row) for row in previous}
    selected_raw, attempts = candidates(previous, policy, charge)
    expected_fresh = {}
    for kind, index, raw in selected_raw:
        for cohort in (COHORTS[1:3] if kind == 'long' else (COHORTS[3],)):
            row = fresh_record(raw, index, cohort, tokenizer, value['eos_ids'][0], policy, fixture)
            expected_fresh[row['id']] = row
    if (value['schema'] != SCHEMA or value['fixture'] is not fixture or value['seed'] != policy.seed
            or value['excluded_prior_keys'] != sorted(excluded) or not 1 <= len(rows) <= 768
            or dict(Counter(row['cohort'] for row in rows)) != expected_counts
            or value['counts'] != expected_counts or len({row['id'] for row in rows}) != len(rows)
            or type(value['candidate_attempts']) is not int or value['candidate_attempts'] != attempts
            or {row['id']: row for row in rows if row['cohort'] != COHORTS[0]} != expected_fresh
            or value['template_sha256'] != canonical_hash(tokenizer.chat_template)):
        raise ValueError('diagnostic count/template/fixture/exclusion contract changed')
    held_expected = {row['id']: row for row in map(held_record, held)}
    if {row['id']: row for row in rows if row['cohort'] == 'held_in_long'} != held_expected:
        raise ValueError('held-in reference expanded draw-bank records changed')
    if Counter(row['family'] for row in held) != {family: policy.held_per_family for family in LONG_FAMILIES}:
        raise ValueError('balanced exact held-in draw-bank roster required')
    groups = defaultdict(list)
    new_keys = {}
    for row in rows:
        if (not re.fullmatch(r'[a-zA-Z0-9_-]+', row['id']) or not row['prompt_ids']
                or len(row['prompt_ids']) > policy.max_prompt_tokens or not 1 <= len(row['answer_ids']) <= 128
                or row['answer_ids'][-1] not in value['eos_ids']
                or any(token in value['eos_ids'] for token in row['answer_ids'][:-1])
                or any(type(token) is not int or token < 0 for token in row['prompt_ids'] + row['answer_ids'])):
            raise ValueError('actual bounded tokens and genuine terminal EOS required')
        groups[row['group_id']].append(row)
        if row['cohort'] == 'held_in_long':
            continue
        families = FAMILIES if row['cohort'] == 'fresh_short' else LONG_FAMILIES
        if row['family'] not in families or type(row['candidate_index']) is not int or not 0 <= row['candidate_index'] < 4096:
            raise ValueError('bounded authored diagnostic identity required')
        expected = expected_fresh[row['id']]
        if row != expected or row['exclusion_key'] in excluded:
            raise ValueError('authored prompt/gold/tokens/semantic exclusion changed')
        key = row['exclusion_key']
        if key in new_keys and new_keys[key] != row['group_id']:
            raise ValueError('duplicate logical problem identity')
        new_keys[key] = row['group_id']
    for grouped in groups.values():
        if len({row['split'] for row in grouped}) != 1:
            raise ValueError('whole logical conversation groups must stay in one split')
        if grouped[0]['split'] == 'fresh_long':
            if (len(grouped) != 2 or {r['cohort'] for r in grouped} != set(COHORTS[1:3])
                    or any(grouped[0][field] != grouped[1][field] for field in
                           ('answer', 'answer_ids', 'tests', 'family', 'exclusion_key', 'canonical_prompt'))):
                raise ValueError('exactly two matched wording variants per fresh long group required')
        elif len(grouped) != 1:
            raise ValueError('only declared fresh-long wording pairs may repeat a group')
    expected_groups = 8 * (policy.held_per_family + policy.fresh_long_per_family) + 16 * policy.fresh_short_per_family
    if len(groups) != expected_groups or value['logical_groups'] != expected_groups:
        raise ValueError('logical-group denominator changed')
    for cohort, families, count in ((COHORTS[0], LONG_FAMILIES, policy.held_per_family),
            (COHORTS[1], LONG_FAMILIES, policy.fresh_long_per_family),
            (COHORTS[2], LONG_FAMILIES, policy.fresh_long_per_family),
            (COHORTS[3], FAMILIES, policy.fresh_short_per_family)):
        if Counter(row['family'] for row in rows if row['cohort'] == cohort) != {f: count for f in families}:
            raise ValueError('balanced frozen diagnostic family roster required')
