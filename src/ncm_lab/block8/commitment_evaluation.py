"""One-resident-model execution, strict outcomes and per-case diagnostic recovery."""

import ast
from collections import Counter
import gc
from pathlib import Path
import re

import torch

from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8 import commitment_inference as probes
from ncm_lab.block8 import commitment_numerics as numerics
from ncm_lab.block8.coverage_evaluation import suppression
from ncm_lab.block8.curriculum_training import model_fingerprint, score_answer
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.transfer_evaluation import ar_generate, ar_reference, oracle_native, memory_check
from ncm_lab.runtime.io import canonical_hash, read
from ncm_lab.teacher.model import load_original, load_tokenizer


def contract(plan, kind, identity):
    return canonical_hash([plan['identity'], plan['checkpoint'], plan['preparation'], kind, identity])


def read_item(path, expected):
    wrapper = runtime.small_json(path)
    if wrapper['contract'] != expected or wrapper['sha256'] != canonical_hash(wrapper['row']):
        raise ValueError('immutable diagnostic case/contract changed')
    return wrapper['row']


def save_item(run, path, expected, row):
    run.save(path, dict(contract=expected, row=row, sha256=canonical_hash(row)))


def case_path(root, mode, row):
    return Path(root) / 'cases' / 'diagnostic' / mode / (row['id'] + '.json')


def checked_case(root, plan, mode, row):
    path = case_path(root, mode, row)
    value = read_item(path, contract(plan, mode, row))
    generated = value['generation']
    tokens = generated['token_ids']
    genuine_eos = bool(tokens) and tokens[-1] in plan['eos_ids']
    if (any(value[k] != row[k] for k in ('id', 'group_id', 'cohort', 'family', 'domain'))
            or value['mode'] != mode
            or value['complete_correct'] != (value['task_correct'] and value['generation']['eos_genuine'])
            or value['generation']['eos_genuine'] != (value['generation']['stop_reason'] == 'eos')
            or generated['eos_genuine'] != genuine_eos
            or any(t in plan['eos_ids'] for t in tokens[:-1])
            or generated['censored'] == genuine_eos or not tokens
            or any(type(t) is not int or t < 0 for t in tokens)
            or type(value['complete_correct']) is not bool
            or len(value['generation']['token_ids']) > plan['policy']['generation_cap']):
        raise ValueError('diagnostic case identity/strict completion changed')
    if mode.startswith('native'):
        if (value['physical_canvas'] != 8 or value['hierarchy_updates'] != 32 * generated['blocks']
                or generated['backbone_calls'] != 1 + 2 * generated['blocks']):
            raise ValueError('cached native geometry/traversal accounting changed')
    elif value['hierarchy_updates'] != 0 or generated['backbone_calls'] != len(tokens):
        raise ValueError('causal control geometry/traversal accounting changed')
    if mode == 'native8' and value.get('oracle_implies_exact_rollout') is not True:
        raise ValueError('preserved exact-oracle/native rollout discrepancy requires investigation')
    if plan.get('numerics'):
        identity = read_item(Path(root) / 'model-identities' / (
            'original.json' if mode == 'original_ar' else 'adapted.json'),
            contract(plan, 'model-identity', mode == 'original_ar'))
        if (value.get('numerical_policy') != plan['numerics']
                or value['weights_sha256'] != identity['execution_weights_sha256']):
            raise ValueError('diagnostic case numerical policy/weights changed')
    return value


def content_details(text, row):
    """Descriptive structure only; strict requested-answer scoring stays unchanged."""
    import json
    result = dict(exact_numeral_sequence=re.findall(r'-?\d+', text) == re.findall(r'-?\d+', row['answer']))
    if row['domain'] == 'code':
        blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text, re.S)
        try:
            if len(blocks) != 1:
                raise SyntaxError('one closed code block required')
            ast.parse(blocks[0])
            syntax = True
        except (SyntaxError, ValueError, RecursionError):
            syntax = False
        result.update(python_syntax=syntax, one_closed_code_block=bool(re.fullmatch(
            r'\s*```(?:python|py)\s*\n(?:(?!```).)*```\s*', text, re.S)))
    if row['family'] in ('json', 'json16'):
        try:
            actual, gold = json.loads(text), json.loads(row['answer'])
            # JSON type and value both matter; True must not compare equal to1.
            def same(a, b):
                if type(a) is not type(b):
                    return False
                if isinstance(a, dict):
                    return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
                if isinstance(a, list):
                    return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
                return a == b
            result['json_values_equal'] = same(actual, gold)
            result['json_parseable'] = True
        except (json.JSONDecodeError, ValueError, RecursionError):
            result.update(json_values_equal=False, json_parseable=False)
        result['no_internal_whitespace'] = not any(c.isspace() for c in text.strip())
    if row['family'] in ('sort', 'sort16', 'copy32'):
        try:
            parts = text.strip().split(',')
            if not all(re.fullmatch(r'-?\d+', p.strip()) for p in parts):
                raise ValueError('integer sequence required')
            actual = [int(p) for p in parts]
            gold = [int(p) for p in row['answer'].split(',')]
            result.update(integer_sequence_parseable=True, correct_length=len(actual) == len(gold),
                preserved_multiset=Counter(actual) == Counter(gold),
                ascending=actual == sorted(actual), integer_values_in_reference_order=actual == gold)
        except ValueError:
            result.update(integer_sequence_parseable=False, correct_length=False,
                preserved_multiset=False, ascending=False, integer_values_in_reference_order=False)
    return result


def asset_allowance(plan, settings, adapted):
    """Conservative logical reads, including shard verification and decoding."""
    if adapted:
        path = runtime.checked(plan['checkpoint'])
        export = read(path)
        weights_path = runtime.checked(export['weights'])
        weights = read(weights_path)
        total = path.stat().st_size + weights_path.stat().st_size
        total += sum(v['bytes'] for v in weights['files'].values())
        total += sum((path.parent / 'tokenizer' / name).stat().st_size for name in export['tokenizer_files'])
    elif settings['model'].get('fixture'):
        total = 0
    else:
        from ncm_lab.runtime.io import root
        from ncm_lab.teacher.model import cached_path
        directory = cached_path(settings['model'])
        assets = read(root() / 'configs/data/assets.lock.json')['assets']
        total = sum((directory / a['filename']).stat().st_size for a in assets if a['role'] == 'target')
    return 2 * total + 16 * 1024**2


def load_model(run, plan, adapted):
    settings = read(runtime.checked(plan['inputs']['settings']))
    memory_check(plan, device=settings['device'])
    run.reserve('asset_read_bytes', asset_allowance(plan, settings, adapted))
    run.event('loading_adapted_model' if adapted else 'loading_original_ar')
    # Parameter version counters remain available for integrity checks.
    with torch.inference_mode(False):
        if adapted:
            model, tokenizer = warm_model(dict(checkpoint=plan['checkpoint'], dataset=plan['original_dataset']), settings)
            model.requires_grad_(False).eval()
        else:
            model = load_original(settings['model'], settings['device'], getattr(torch, settings['dtype']), frozen=True)
            tokenizer = load_tokenizer(settings['model'])
    memory_check(plan, model)
    fingerprint = model_fingerprint(model, run.meter.check)
    if adapted and fingerprint != plan['expected_fingerprint']:
        raise ValueError('adapted weights differ from the fixed reference endpoint')
    source_fingerprint = fingerprint
    if plan.get('numerics'):
        numerics.cast(model, plan['numerics'])
        memory_check(plan, model)
        fingerprint = model_fingerprint(model, run.meter.check)
        identity = dict(source_weights_sha256=source_fingerprint,
            execution_weights_sha256=fingerprint, numerical_policy=plan['numerics'],
            parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()))
        identity_path = run.root / 'model-identities' / ('adapted.json' if adapted else 'original.json')
        expected = contract(plan, 'model-identity', not adapted)
        if identity_path.exists():
            if read_item(identity_path, expected) != identity:
                raise ValueError('frozen diagnostic source/execution model identity changed')
        else:
            save_item(run, identity_path, expected, identity)
        settings = dict(settings, dtype='float32')
    stamp = parameter_stamp(model)
    run.event('loaded_frozen_model', adapted=adapted, weights_sha256=fingerprint,
        source_weights_sha256=source_fingerprint,
        parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()))
    return model, tokenizer, settings, stamp, fingerprint


def frozen_check(model, stamp):
    if parameter_stamp(model) != stamp or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('diagnostic modified frozen model parameters')


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parity_path(root, mode, prefix):
    return Path(root) / 'parity' / mode / (prefix['id'] + '.json')


def parity_guard(run, plan, model, rows, modes):
    by_id = {r['id']: r for r in rows}
    for mode in modes:
        for prefix in plan['parity']['prefixes']:
            path = parity_path(run.root, mode, prefix)
            expected = contract(plan, 'parity/' + mode, prefix)
            if path.exists():
                value = read_item(path, expected)
            else:
                row = by_id[prefix['case_id']]
                earlier = row['answer_ids'][:prefix['start']]
                run.event('checking_parity_prefix', mode=mode, case_id=row['id'], start=prefix['start'])
                try:
                    with probes.backbone_calls(model, lambda n: run.reserve('backbone_calls', n)) as observed:
                        if mode == 'native':
                            value = probes.native_parity(model, row['prompt_ids'], earlier, run.charge)
                        else:
                            causal = model.backbone if mode == 'adapted_ar' else model
                            value = probes.causal_parity(causal, row['prompt_ids'], earlier, run.charge)
                except ValueError as exc:
                    save_item(run, path, expected, dict(passed=False, case_id=row['id'],
                        start=prefix['start'], mode=mode, error=f'{type(exc).__name__}: {exc}'))
                    raise
                value.update(case_id=row['id'], start=prefix['start'], mode=mode,
                    actual_backbone_calls=observed['calls'])
                save_item(run, path, expected, value)
            if value['passed'] is not True:
                raise ValueError('preserved cache/position parity failure: ' + str(path))
            run.event('parity_prefix', mode=mode, completed=plan['parity']['prefixes'].index(prefix) + 1,
                total=len(plan['parity']['prefixes']))


def all_parities_pass(root, plan):
    for mode in ('native', 'adapted_ar', 'original_ar'):
        for prefix in plan['parity']['prefixes']:
            path = parity_path(root, mode, prefix)
            if not path.exists() or read_item(path, contract(plan, 'parity/' + mode, prefix))['passed'] is not True:
                return False
    return True


def evaluate_modes(run, plan, policy, rows, model, tokenizer, settings, stamp, fingerprint, modes):
    suppressed = suppression(model, tokenizer, plan['eos_ids'])
    for mode in modes:
        for index, row in enumerate(rows, 1):
            path = case_path(run.root, mode, row)
            if path.exists():
                checked_case(run.root, plan, mode, row)
                continue
            with probes.backbone_calls(model, lambda n: run.reserve('backbone_calls', n)) as observed:
                if mode.startswith('native'):
                    generated, views, mismatch = probes.traced_native(model, row['prompt_ids'], row['answer_ids'],
                        policy.generation_cap, plan['eos_ids'], suppressed, settings['data']['max_context_tokens'],
                        run.charge, width=8 if mode == 'native8' else 1)
                else:
                    causal = model.backbone if mode == 'adapted_ar' else model
                    generated = ar_generate(causal, row['prompt_ids'], policy.generation_cap, plan['eos_ids'],
                        suppressed, settings['data']['max_context_tokens'], run.charge)
                    generated['generation_policy'] = mode + '_frozen_causal_greedy_control_v1'
                    views, mismatch = [], probes.deviation(generated['token_ids'], row['answer_ids'], 1)
            if observed['calls'] != generated['backbone_calls']:
                raise ValueError('reported generation traversals disagree with actual decoder calls')
            text = tokenizer.decode(generated['token_ids'], skip_special_tokens=True)
            score = score_answer(text, row, plan['sandbox'], run.charge)
            with probes.backbone_calls(model, lambda n: run.reserve('backbone_calls', n)) as oracle_calls:
                if mode == 'native8':
                    oracle = oracle_native(model, row['prompt_ids'], row['answer_ids'], suppressed, run.charge)
                elif mode == 'native1':
                    oracle = checked_case(run.root, plan, 'native8', row)['oracle_views']
                else:
                    oracle = ar_reference(model.backbone if mode == 'adapted_ar' else model,
                        row['prompt_ids'], row['answer_ids'], suppressed, run.charge)
            value = dict(**{k: row[k] for k in ('id', 'group_id', 'family', 'cohort', 'domain', 'split')},
                mode=mode, weights_sha256=fingerprint, generation=generated, text=text, **score,
                complete_correct=score['task_correct'] and generated['eos_genuine'],
                exact_reference=generated['token_ids'] == row['answer_ids'],
                proposal_views=views, oracle_views=oracle, reference_deviation=mismatch,
                actual_generation_backbone_calls=observed['calls'], actual_oracle_backbone_calls=oracle_calls['calls'],
                content=content_details(text, row), physical_canvas=8 if mode.startswith('native') else None,
                hierarchy_updates=32 * generated['blocks'] if mode.startswith('native') else 0,
                future_labels_inside_native_forward=False, verification_or_repair=False)
            if plan.get('numerics'):
                value['numerical_policy'] = plan['numerics']
            if mode == 'native8':
                exact_oracle = all(all(v['correct']) for v in oracle)
                value['oracle_all_blocks_exact'] = exact_oracle
                value['oracle_implies_exact_rollout'] = not exact_oracle or value['exact_reference']
            frozen_check(model, stamp)
            memory_check(plan, model)
            save_item(run, path, contract(plan, mode, row), value)
            if value.get('oracle_implies_exact_rollout') is False:
                raise ValueError('exact oracle blocks disagree with matching greedy native rollout; preserved case')
            run.event('evaluation_case', mode=mode, cohort=row['cohort'], completed=index, total=len(rows))


@torch.inference_mode()
def execute(run, plan, policy, corpus):
    with numerics.policy(plan.get('numerics')):
        return execute_matched(run, plan, policy, corpus)


def execute_matched(run, plan, policy, corpus):
    rows = corpus['records']
    for mode in plan['parity']['modes']:
        for prefix in plan['parity']['prefixes']:
            path = parity_path(run.root, mode, prefix)
            if path.exists() and read_item(path, contract(plan, 'parity/' + mode, prefix))['passed'] is not True:
                raise ValueError('preserved parity failure requires investigation: ' + str(path))
    # All geometry gates precede any complete study rollout, with one full model
    # resident at a time. Restarted jobs reuse only matching committed artifacts.
    needs_adapted_gate = any(not parity_path(run.root, mode, prefix).exists()
        for mode in ('native', 'adapted_ar') for prefix in plan['parity']['prefixes'])
    if needs_adapted_gate:
        model, tokenizer, settings, stamp, fingerprint = load_model(run, plan, True)
        try:
            parity_guard(run, plan, model, rows, ('native', 'adapted_ar'))
            frozen_check(model, stamp)
        finally:
            del model, tokenizer
            release()
    needs_original = (any(not parity_path(run.root, 'original_ar', p).exists() for p in plan['parity']['prefixes'])
        or any(not case_path(run.root, 'original_ar', row).exists() for row in rows))
    if needs_original:
        model, tokenizer, settings, stamp, fingerprint = load_model(run, plan, False)
        try:
            parity_guard(run, plan, model, rows, ('original_ar',))
            if not all_parities_pass(run.root, plan):
                raise ValueError('all registered cache/position gates must pass before full rollouts')
            evaluate_modes(run, plan, policy, rows, model, tokenizer, settings, stamp, fingerprint, ('original_ar',))
            frozen_check(model, stamp)
        finally:
            del model, tokenizer
            release()
    if not all_parities_pass(run.root, plan):
        raise ValueError('all registered cache/position gates required')
    if any(not case_path(run.root, mode, row).exists() for mode in ('native8', 'native1', 'adapted_ar') for row in rows):
        model, tokenizer, settings, stamp, fingerprint = load_model(run, plan, True)
        try:
            evaluate_modes(run, plan, policy, rows, model, tokenizer, settings, stamp, fingerprint,
                ('native8', 'native1', 'adapted_ar'))
            frozen_check(model, stamp)
        finally:
            del model, tokenizer
            release()
    outputs = {mode: {r['id']: checked_case(run.root, plan, mode, r) for r in rows} for mode in probes.MODES}
    return outputs
