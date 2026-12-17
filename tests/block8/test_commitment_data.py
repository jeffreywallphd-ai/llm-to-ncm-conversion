"""Software contracts for grouped, genuinely fresh diagnostic inputs."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace

import pytest

from ncm_lab.block8 import commitment_data as data
from ncm_lab.block8.commitment_preparation import Policy
from ncm_lab.block8.transfer_data import LONG_FAMILIES, long_task
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.io import canonical_hash


def tiny_policy(**changes):
    return replace(Policy(), held_per_family=1, fresh_long_per_family=1,
        fresh_short_per_family=1, generation_cap=16, bootstrap_resamples=32, **changes)


def held_rows(per_family=1):
    result = []
    for family in LONG_FAMILIES:
        for index in range(per_family):
            raw = long_task(family, index, 20261206)
            result.append(dict(id=f'coverage-{family}-{index}', split='expanded',
                group_id='algorithmic:' + raw['semantic_key'], candidate_index=index,
                prompt_ids=[1, 4], answer_ids=[8] * 10 + [2], **raw))
    return result


def corpus(policy=None, previous=None):
    policy = policy or tiny_policy()
    held = held_rows(policy.held_per_family)
    old = held if previous is None else previous
    return data.prepare_corpus(fixture_tokenizer(), 2, held, old, policy, True), held, old, policy


def validate(value, held, previous, policy):
    return data.validate_corpus(value, held, previous, policy, True, fixture_tokenizer())


def test_full_registered_counts_grouping_exact_held_and_exposure():
    charges = []
    held = held_rows(16)
    value = data.prepare_corpus(fixture_tokenizer(), 2, held, held, Policy(), True,
        lambda **kw: charges.append(kw))
    assert len(value['records']) == 768 and value['logical_groups'] == 512
    assert value['counts'] == dict(held_in_long=128, fresh_long_canonical=256,
        fresh_long_new_template=256, fresh_short=128)
    assert value['candidate_attempts'] >= 384
    assert sum(c.get('source', 0) for c in charges) == 2 * 768
    assert sum(c.get('steps', 0) for c in charges) == 2 * value['candidate_attempts'] + 768
    grouped = defaultdict(list)
    for row in value['records']:
        grouped[row['group_id']].append(row)
        assert row['answer_ids'][-1] == 2 and 2 not in row['answer_ids'][:-1]
        assert row['prompt_ids'] == [1, 4]
    for rows in grouped.values():
        assert len({r['split'] for r in rows}) == 1
        if rows[0]['split'] == 'fresh_long':
            assert len(rows) == 2 and rows[0]['prompt'] != rows[1]['prompt']
            assert rows[0]['answer'] == rows[1]['answer'] and rows[0]['tests'] == rows[1]['tests']
            assert rows[0]['canonical_prompt'] == rows[1]['canonical_prompt']
            assert data.problem_key(rows[0]) == data.problem_key(rows[1])
    assert {r['source_id'] for r in value['records'] if r['cohort'] == 'held_in_long'} == {r['id'] for r in held}


def test_known_problem_exclusion_and_deterministic_first_eligible_candidate():
    raw = long_task('sort16', 0, Policy().seed)
    old = dict(id='old', group_id='old-conversation', **raw)
    value, held, previous, policy = corpus(previous=[old])
    rows = [r for r in value['records'] if r['family'] == 'sort16' and r['split'] == 'fresh_long']
    assert {r['candidate_index'] for r in rows} == {1}
    assert all(data.problem_key(r) != data.problem_key(old) for r in rows)
    validate(value, held, previous, policy)
    damaged = deepcopy(value)
    new = data.fresh_record(long_task('sort16', 2, policy.seed), 2,
        'fresh_long_canonical', fixture_tokenizer(), 2, policy, True)
    damaged['records'][damaged['records'].index(next(r for r in damaged['records'] if r['id'] == rows[0]['id']))] = new
    with pytest.raises(ValueError, match='contract changed'):
        validate(damaged, held, previous, policy)


def test_sorting_parameter_identity_ignores_input_permutation():
    a = dict(family='sort16', prompt='Sort: 11,22,33')
    b = dict(family='sort16', prompt='Sort: 33,11,22')
    assert data.problem_key(a) == data.problem_key(b)
    assert data.problem_key(dict(a, family='copy32')) != data.problem_key(dict(b, family='copy32'))


@pytest.mark.parametrize('change', [
    'gold', 'prompt', 'prompt_token', 'answer_token', 'internal_eos', 'missing_eos',
    'variant_group', 'variant_split', 'held_source', 'held_roster', 'case_duplicate',
    'candidate_attempts', 'excluded', 'template', 'count', 'group_count', 'fixture', 'seed',
])
def test_tamper_guards(change):
    value, held, old, policy = corpus()
    target = next(r for r in value['records'] if r['cohort'] == 'fresh_long_new_template')
    held_target = next(r for r in value['records'] if r['cohort'] == 'held_in_long')
    if change == 'gold':
        target['answer'] += ' wrong'
    elif change == 'prompt':
        target['prompt'] += ' ignored instruction'
    elif change == 'prompt_token':
        target['prompt_ids'][0] = 7
    elif change == 'answer_token':
        target['answer_ids'][0] = 7
    elif change == 'internal_eos':
        target['answer_ids'][0] = 2
    elif change == 'missing_eos':
        held_target['answer_ids'][-1] = 8
    elif change == 'variant_group':
        target['group_id'] += '-other'
    elif change == 'variant_split':
        target['split'] = 'new_split'
    elif change == 'held_source':
        held_target['source_record_sha256'] = 'f' * 64
    elif change == 'held_roster':
        held_target['source_id'] += '-changed'
    elif change == 'case_duplicate':
        target['id'] = value['records'][0]['id']
    elif change == 'candidate_attempts':
        value['candidate_attempts'] += 1
    elif change == 'excluded':
        value['excluded_prior_keys'] = []
    elif change == 'template':
        value['template_sha256'] = 'f' * 64
    elif change == 'count':
        value['counts']['fresh_short'] += 1
    elif change == 'group_count':
        value['logical_groups'] += 1
    elif change == 'fixture':
        value['fixture'] = False
    elif change == 'seed':
        value['seed'] += 1
    with pytest.raises(ValueError):
        validate(value, held, old, policy)


def test_inventory_records_include_nested_algorithmic_rows_and_skip_natural_cases():
    row = held_rows()[0]
    assert data.inventory_rows(dict(schema='block8_mechanism_cohort_v1', cases=[
        dict(record=row), dict(record=dict(group_id='natural'))])) == [row]
    for value in (dict(schema='unknown', records=[row]),
                  dict(schema=data.SCHEMA, records=[None]),
                  dict(schema=data.SCHEMA, records=[dict(row, group_id='')])):
        with pytest.raises(ValueError):
            data.inventory_rows(value)


def test_exhausted_candidates_stop_with_no_silent_replacement(monkeypatch):
    held = held_rows()
    monkeypatch.setattr(data, 'problem_key', lambda row: 'already-seen')
    charges = []
    with pytest.raises(ValueError, match='candidate allowance exhausted'):
        data.prepare_corpus(fixture_tokenizer(), 2, held, held, tiny_policy(), True,
            lambda **kw: charges.append(kw))
    assert len(charges) == 4096 and sum(c['steps'] for c in charges) == 4096


def test_policy_bounds_and_boolean_rejection():
    assert canonical_hash(Policy().__dict__) and Counter(held_rows()[0]['answer_ids'])[2] == 1
    for kw in (dict(held_per_family=17), dict(fresh_long_per_family=33),
            dict(fresh_short_per_family=9), dict(generation_cap=127),
            dict(seed=True), dict(max_attempts=3), dict(max_stall_seconds=14401)):
        with pytest.raises(ValueError):
            replace(Policy(), **kw)
