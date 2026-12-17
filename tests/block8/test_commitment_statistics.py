"""Software-only paired statistics and strict structural diagnostics."""

from copy import deepcopy

import pytest

from ncm_lab.block8.commitment_data import prepare_corpus
from ncm_lab.block8.commitment_preparation import Policy
from ncm_lab.block8 import commitment_statistics as stats
from ncm_lab.block8.commitment_evaluation import content_details
from ncm_lab.block8.transfer_data import LONG_FAMILIES, long_task
from ncm_lab.inference.export import fixture_tokenizer


def fixture_panels():
    policy = Policy(held_per_family=1, fresh_long_per_family=1, fresh_short_per_family=1,
        generation_cap=16, bootstrap_resamples=32)
    held = []
    for family in LONG_FAMILIES:
        raw = long_task(family, 0, 20261206)
        held.append(dict(id='held-' + family, split='expanded', prompt_ids=[1, 4], answer_ids=[8] * 10 + [2],
            group_id='algorithmic:' + raw['semantic_key'], **raw))
    corpus = prepare_corpus(fixture_tokenizer(), 2, held, held, policy, True)
    outputs = {}
    for mode_index, mode in enumerate(stats.MODES):
        outputs[mode] = {}
        for index, row in enumerate(corpus['records']):
            correct = bool((index + mode_index) % 3)
            outputs[mode][row['id']] = dict(**{k: row[k] for k in ('id', 'family', 'cohort', 'group_id', 'domain')},
                mode=mode, complete_correct=correct, task_correct=correct, exact_reference=correct,
                generation=dict(eos_genuine=True, token_ids=[2], backbone_calls=3),
                code=dict(passed=correct, executed=True) if row['domain'] == 'code' else None,
                oracle_views=[], proposal_views=[])
    return corpus, outputs, policy


def test_all16_contrasts_preserve_problem_groups_and_budget_bootstrap():
    corpus, outputs, policy = fixture_panels()
    charged = []
    first = stats.analyze(corpus, outputs, policy, lambda **v: charged.append(v))
    assert first == stats.analyze(corpus, outputs, policy)
    assert len(first['contrasts']) == 16 and first['bootstrap_work'] == 16 * 32
    assert sum(v['steps'] for v in charged) == 16 * 32
    assert first['conversations'] == 40 and first['logical_groups'] == 32
    assert sum(v.get('primary', False) for v in first['contrasts'].values()) == 1
    for mode in stats.MODES:
        assert first['contrasts']['wording/' + mode]['logical_groups'] == 8
        assert first['summaries'][mode]['fresh_long_canonical']['logical_groups'] == 8
        assert first['summaries'][mode]['fresh_long_new_template']['logical_groups'] == 8
    assert first['automatic_winner'] is None


def test_pair_direction_and_constant_difference_intervals_are_not_false_certainty():
    pairs = [dict(group_id=str(i), family='f', left=True, right=False) for i in range(8)]
    measured = stats.paired(pairs, 32, 1, lambda **v: None)
    assert measured['difference'] == 1 and measured['gains'] == 8 and measured['losses'] == 0
    assert measured['interval95'][0] < 1 and measured['interval95'][1] == 1
    for p in pairs:
        p['right'] = True
    measured = stats.paired(pairs, 32, 1, lambda **v: None)
    assert measured['difference'] == 0 and measured['interval95'][0] < 0 < measured['interval95'][1]
    pairs[1]['group_id'] = pairs[0]['group_id']
    with pytest.raises(ValueError, match='logical-group'):
        stats.paired(pairs, 32, 1, lambda **v: None)


def test_missing_misaligned_or_nonboolean_outcome_is_rejected():
    corpus, outputs, policy = fixture_panels()
    for damage in ('missing', 'group', 'boolean'):
        altered = deepcopy(outputs)
        key = next(iter(altered['native8']))
        if damage == 'missing':
            altered['native8'].pop(key)
        elif damage == 'group':
            altered['native8'][key]['group_id'] = 'different'
        else:
            altered['native8'][key]['complete_correct'] = 1
        with pytest.raises(ValueError):
            stats.analyze(corpus, altered, policy)


def test_true_slot_lengths_and_conversation_weighting():
    def view(ce):
        return dict(valid_positions=len(ce), token_ce=ce, correct=[True] * len(ce))
    result = stats.slots([dict(oracle_views=[view([0]), view([10])]),
        dict(oracle_views=[view([20])])], 'oracle_views')
    assert result[0]['mean_conversation_nll'] == 12.5
    assert result[0]['conversations'] == 2 and result[0]['valid_position_observations'] == 3
    assert result[1]['conversations'] == 0 and result[1]['mean_conversation_nll'] is None
    reference_mismatch = view([99]) | dict(prefix_matches_reference=False)
    result = stats.slots([dict(proposal_views=[view([1]), reference_mismatch])], 'proposal_views', True)
    assert result[0]['mean_conversation_nll'] == 1


def test_format_content_and_sorting_measures_do_not_replace_strict_answer():
    row = dict(family='json16', domain='instruction', answer='{"values":[1,2]}')
    value = content_details('{"values": [1, 2]}', row)
    assert value['json_values_equal'] and not value['no_internal_whitespace']
    assert not content_details('{"values":[true,2]}', row)['json_values_equal']
    row = dict(family='sort16', domain='instruction', answer='1,2,3')
    value = content_details('1,2,2', row)
    assert value['ascending'] and value['correct_length'] and not value['preserved_multiset']
    value = content_details('3,2,1', row)
    assert value['preserved_multiset'] and not value['ascending']
    assert not content_details('nonsense', row)['integer_sequence_parseable']
    row = dict(family='code_branch', domain='code', answer='```python\ndef solve(x):\n return x\n```')
    assert content_details(row['answer'], row)['python_syntax']
    assert not content_details('```python\ndef solve(x):\n return x x\n```', row)['python_syntax']
