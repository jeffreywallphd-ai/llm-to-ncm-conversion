"""Software-only controls for nested coverage and matched complete block exposure."""

from copy import deepcopy
from dataclasses import replace

import pytest

from ncm_lab.block8 import coverage_scaling_data as data
from ncm_lab.block8.commitment_data import inventory_rows, problem_key
from ncm_lab.block8.coverage_scaling_policy import Policy
from ncm_lab.block8.curriculum_data import FAMILIES, task
from ncm_lab.block8.transfer_data import LONG_FAMILIES, long_task
from ncm_lab.inference.export import fixture_tokenizer


def sources():
    short, retained = [], []
    for family in FAMILIES:
        raw = dict(family=family, **task(family, 0, 20261209, dev=False))
        short.append(dict(id='old-short-'+family, split='shared', group_id='old:'+raw['semantic_key'],
            prompt_ids=[1,4], answer_ids=[8,2], **raw))
    for family in LONG_FAMILIES:
        raw = long_task(family, 0, 20261209)
        retained.append(dict(id='old-long-'+family, split='expanded', group_id='old:'+raw['semantic_key'],
            prompt_ids=[1,4], answer_ids=[8]*10+[2], **raw))
    return short, retained


def prepared():
    short, retained = sources()
    policy = Policy(steps=16, replay_per_family=1, train_per_family=4,
        dev_per_family=1, confirm_per_family=1, retention_per_family=1,
        evaluation_interval=8, checkpoint_interval=4, shard_bytes=4096)
    previous = short+retained
    corpus = data.prepare_corpus(fixture_tokenizer(),2,short,retained,previous,policy,fixture=True)
    return corpus,short,retained,previous,policy


def test_nested_groups_true_tails_and_full_position_exposure():
    corpus,short,retained,previous,policy = prepared()
    assert corpus['counts'] == dict(shared=16,long_train=32,dev=8,confirm=8,retention=16)
    assert len({r['group_id'] for r in corpus['records']}) == 80
    assert set(corpus['arm_record_ids']['replay']) < set(corpus['arm_record_ids']['expanded'])
    assert len(corpus['arm_record_ids']['replay']) == 8
    assert len(corpus['arm_record_ids']['expanded']) == 32
    assert len(inventory_rows(corpus)) == 80
    assert corpus == data.prepare_corpus(fixture_tokenizer(),2,short,retained,previous,policy,fixture=True)
    draws = data.paired_draws(corpus,policy)
    assert draws == data.paired_draws(corpus,policy)
    audit = data.audit_draws(corpus,draws,policy)
    assert audit['expanded_minimum_position_visits'] == 1
    assert audit['expanded_unique_positions'] == 32*11
    assert audit['replay_unique_positions'] == 8*11
    assert audit['native_views'] == 128
    by_id = {r['id']:r for r in corpus['records']}
    assert audit['native_source_positions']==sum(len(by_id[d['id']]['prompt_ids'])+d['start']+8 for batch in draws['expanded'] for d in batch)
    assert audit['causal_source_positions']==sum(len(by_id[d['id']]['prompt_ids'])+d['start']+d['length']-1 for batch in draws['expanded'] for d in batch)
    for left,right in zip(draws['replay'],draws['expanded'],strict=True):
        assert left[:4] == right[:4]
        assert [d['length'] for d in left] == [d['length'] for d in right]
        for d in right[4:]:
            truth = by_id[d['id']]['answer_ids'][d['start']:d['start']+d['length']]
            assert len(truth) == d['length']
            assert (truth[-1] == 2) == (d['start'] == 8)
    with pytest.raises(ValueError,match='fixed horizon'):
        data.paired_draws(corpus,replace(policy,steps=15))


def test_preserves_prompt_lengths_as_well_as_true_answer_lengths():
    _,short,retained,previous,policy=prepared()
    retained[0]['prompt_ids']=[1,4,4]
    corpus=data.prepare_corpus(fixture_tokenizer(),2,short,retained,previous,policy,fixture=True)
    family=retained[0]['family']
    assert all(len(r['prompt_ids'])==3 for r in corpus['records'] if r['split']=='long_train' and r['family']==family)
    draws=data.paired_draws(corpus,policy)
    assert data.audit_draws(corpus,draws,policy)['native_source_positions']>0


@pytest.mark.parametrize('kind',['gold','borrowed','overlap','membership','length','eos','float_token'])
def test_corpus_tampering_and_group_leakage_rejected(kind):
    corpus,short,retained,previous,policy = prepared()
    damaged = deepcopy(corpus)
    new = next(r for r in damaged['records'] if r['origin']=='new_scaling_parameters')
    if kind == 'gold':
        new['answer'] = 'changed gold'
    elif kind == 'borrowed':
        damaged['records'][0]['answer_ids'] = [9,2]
    elif kind == 'overlap':
        new['prompt'] = retained[0]['prompt']
        new['group_id'] = retained[0]['group_id']
    elif kind == 'membership':
        damaged['arm_record_ids']['replay'].append(new['id'])
    elif kind == 'length':
        new['answer_ids'] = [8]*18+[2]
    elif kind == 'float_token':
        new['answer_ids'][0] = 8.0
    else:
        new['answer_ids'][0] = 2
    with pytest.raises(ValueError):
        data.validate_corpus(damaged,short,retained,previous,policy,True)


def test_excludes_prior_values_independently_of_wording():
    corpus,short,retained,previous,policy = prepared()
    extra = next(r for r in corpus['records'] if r['origin']=='new_scaling_parameters' and r['family']=='sort16')
    alternative = dict(extra,canonical_prompt=extra['prompt'],prompt='Different wording',group_id='old-alternative')
    assert problem_key(extra) == problem_key(alternative)
    next_corpus = data.prepare_corpus(fixture_tokenizer(),2,short,retained,previous+[alternative],policy,fixture=True)
    assert all(problem_key(r) != problem_key(extra) for r in next_corpus['records'] if r['origin']=='new_scaling_parameters')


@pytest.mark.parametrize('kind',['future','hash','tail','pair','coverage'])
def test_schedule_membership_masks_pairing_and_coverage_rejected(kind):
    corpus,_,_,_,policy = prepared()
    draws = data.paired_draws(corpus,policy)
    damaged = deepcopy(draws)
    d = damaged['expanded'][0][4]
    by_id = {r['id']:r for r in corpus['records']}
    if kind == 'future':
        row = next(r for r in corpus['records'] if r['split']=='confirm')
        from ncm_lab.runtime.io import canonical_hash
        d.update(id=row['id'],record_sha256=canonical_hash(row))
    elif kind == 'hash':
        d['record_sha256'] = '0'*64
    elif kind == 'tail':
        d['length'] = 8 if d['length']==3 else 3
    elif kind == 'pair':
        d['start'] = 8 if d['start']==0 else 0
        d['length'] = min(8,len(by_id[d['id']]['answer_ids'])-d['start'])
    else:
        damaged['expanded'][-1][4:] = deepcopy(damaged['expanded'][0][4:])
        damaged['replay'][-1][4:] = deepcopy(damaged['replay'][0][4:])
    with pytest.raises(ValueError):
        data.audit_draws(corpus,damaged,policy)


def test_real_policy_and_optimizer_preserve_prior_objective():
    policy = Policy()
    options = policy.optimization()
    assert (options.steps,options.accumulation,options.auxiliary_weight,options.ar_weight)==(1000,8,.1,.1)
    assert (options.learning_rate,options.new_learning_rate)==(2e-6,2e-5)
    for changes in [dict(steps=1001),dict(train_per_family=65),dict(train_per_family=32),
            dict(replay_per_family=True),dict(max_attempts=3),dict(generation_cap=127)]:
        with pytest.raises(ValueError):
            replace(policy,**changes)
