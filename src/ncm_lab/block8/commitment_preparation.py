"""Finite, restartable data preparation for the frozen four-mode commitment study.

This module never constructs a language model. Authored Python references are
checked exclusively in the pinned isolated scorer, just like model answers.
"""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import shutil
import traceback

from ncm_lab.block8 import coverage_seed_study as seeds
from ncm_lab.block8 import coverage_study as coverage
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment_data import inventory_rows, prepare_corpus, validate_corpus
from ncm_lab.block8.probe_quality import sandbox_identity, isolated_function_check
from ncm_lab.block8.transfer_data import LONG_FAMILIES
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash, read, reference, write_json

SCHEMA = 'block8_commitment_preparation_v1'
INVENTORY_BYTES = 16 * 1024**2
INVENTORY_COUNT = 64
REFERENCE_CHECKPOINT = '533ecf4cd3481a097319794cd6e73779fa569c9004cdfcbc524ddf834e8c26f8'


@dataclass(frozen=True)
class Policy:
    held_per_family: int = 16
    fresh_long_per_family: int = 32
    fresh_short_per_family: int = 8
    max_prompt_tokens: int = 512
    generation_cap: int = 128
    bootstrap_resamples: int = 5000
    seed: int = 20261209
    max_attempts: int = 2
    max_stall_seconds: int = 14400

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in asdict(self).values()):
            raise ValueError('positive finite diagnostic policy required')
        caps = dict(held_per_family=16, fresh_long_per_family=32, fresh_short_per_family=8,
            max_prompt_tokens=512, generation_cap=128, bootstrap_resamples=5000,
            max_attempts=2, max_stall_seconds=14400)
        if self.generation_cap % 8 or any(getattr(self, k) > v for k, v in caps.items()):
            raise ValueError('diagnostic policy exceeds reviewed bounds')


def limits():
    """Preparation is a separate two-attempt phase; model caps are not borrowed."""
    return dict(per_attempt_calls=200000, per_model_calls=400000, aggregate_calls=400000,
        per_attempt_source_positions=1000000, per_model_source_positions=2000000,
        aggregate_source_positions=2000000, per_attempt_answer_canvas=1000000,
        per_model_answer_canvas=2000000, aggregate_answer_canvas=2000000,
        per_attempt_storage=64 * 1024**2, per_model_storage=128 * 1024**2,
        aggregate_storage=128 * 1024**2, per_attempt_writes=256 * 1024**2,
        per_model_writes=512 * 1024**2, aggregate_writes=512 * 1024**2,
        max_worker_log_bytes=16 * 1024**2)


def bounded_reference(path):
    path = Path(path).resolve()
    if path.stat().st_size > INVENTORY_BYTES:
        raise BudgetStop('finite diagnostic inventory manifest bytes exhausted')
    return reference(path)


def discover_inventories(parent, prior, fixture):
    """Bounded two-level inventory, including unsuccessful earlier study corpora."""
    paths = {Path(ref['manifest']).resolve() for ref in [*prior['previous_corpora'], prior['corpus']]}
    roots = [parent.parents[1]]
    if not fixture:
        roots.append(Path(prior['asset_root']) / 'runs')
    for root in set(roots):
        for pattern in ('block8_*/*/corpus.json', 'block8_*/*/cohort.json',
                        'block8_*/*/preparation/corpus.json'):
            for path in root.glob(pattern):
                paths.add(path.resolve())
                if len(paths) > INVENTORY_COUNT:
                    raise BudgetStop('finite diagnostic inventory count exhausted')
    if not 1 <= len(paths) <= INVENTORY_COUNT:
        raise BudgetStop('bounded diagnostic inventory required')
    if sum(p.stat().st_size for p in paths) > 1024**3:
        raise BudgetStop('finite diagnostic inventory input bytes exhausted')
    return [bounded_reference(p) for p in sorted(paths)]


def selected_inputs(parent, selection, policy):
    path, prior, old_policy, fixture = seeds.parent_inputs(parent)
    endpoint = coverage.result(path.parent, 'expanded', prior)
    final = read(runtime.checked(endpoint['evaluations'][-1]))
    if endpoint['completed_steps'] != old_policy.steps:
        raise ValueError('fixed completed expanded endpoint required')
    if not fixture:
        if policy != Policy() or selection is None or endpoint['export']['sha256'] != REFERENCE_CHECKPOINT:
            raise ValueError('real diagnostic requires the selected reference endpoint and full policy')
        selected = runtime.small_json(selection)
        basis = read(runtime.checked(selected['basis']))
        runtime.checked(basis['summary'])
        if (selected['schema'] != 'block8_commitment_diagnostic_selection_v1'
                or basis['schema'] != 'block8_seed_completed_program_audit_v1'
                or basis['derived']['repeatability_gate'] is not True
                or read(runtime.checked(basis['status']))['status'] != 'completed'
                or read(runtime.checked(basis['plan']))['parent'] != reference(path)
                or selected['checkpoint'] != endpoint['export']
                or selected['original_control_settings'] != prior['inputs']['settings']
                or selected['data_seed'] != policy.seed or selected['conversations'] != 768
                or selected['logical_problem_groups'] != 512):
            raise ValueError('completed replication selection/lineage changed')
        runtime.checked(selected['protocol_at_selection'])
    data = read(runtime.checked(prior['corpus']))
    by_id = {row['id']: row for row in data['records']}
    held_ids = {d['id'] for batch in prior['draws']['expanded'] for d in batch if d['pool'] == 'long'}
    held = [by_id[key] for key in sorted(held_ids)]
    if (Counter(row['family'] for row in held) != {f: policy.held_per_family for f in LONG_FAMILIES}
            or any(row['split'] != 'expanded' for row in held)):
        raise ValueError('exact balanced reference expanded long draw bank required')
    # The source corpus is hashed in the draw schedule as well as by manifest.
    if any(d['record_sha256'] != canonical_hash(by_id[d['id']])
           for batch in prior['draws']['expanded'] for d in batch):
        raise ValueError('held-in draw-bank source records changed')
    inputs = dict(parent=reference(path), parent_completion=reference(path.parent / 'results-compare.json'),
        settings=prior['inputs']['settings'], checkpoint=endpoint['export'],
        final_evaluation=endpoint['evaluations'][-1],
        selection=bounded_reference(selection) if selection else None,
        expected_fingerprint=final['weights_sha256'], original_dataset=prior['original_dataset'],
        eos_ids=prior['eos_ids'], asset_root=prior['asset_root'], fixture=fixture,
        policy=asdict(policy), limits=limits(), inventory_limits=dict(manifests=INVENTORY_COUNT,
            bytes_per_manifest=INVENTORY_BYTES, bytes_per_attempt=1024**3, aggregate_bytes=2 * 1024**3),
        sandbox=sandbox_identity(), held_record_sha256=canonical_hash(held), model_calls=0,
        reserve_free_bytes=1 if fixture else 50000000000,
        clock_policy='Four-hour inactivity, elapsed observations, no absolute-hour cutoff')
    return inputs, held


class PreparationRun(runtime.PanelRun):
    def start(self):
        self.path.mkdir(parents=True)
        self.meters.append(runtime.KernelMeter(runtime.phase_budget(self.plan), self.path,
            self.root / 'ledgers' / 'all'))
        self.meters.append(runtime.KernelMeter(runtime.phase_budget(self.plan, True), self.path,
            self.root / 'ledgers' / self.name))
        self.writers = runtime.writers(self.root, self.name, self.plan, self.id)
        self.storage(0)
        for writer in self.writers:
            runtime.logical_write(writer, runtime.RECEIPT_BYTES + 65536)
        self.receipt_reserved = True
        self.save(self.path / 'resolved_config.json', dict(inputs=reference(self.root / 'preparation-inputs.json'),
            source=implementation_hash(), attempt=self.id, budgets=[asdict(m.budget) for m in self.meters]))

    def storage(self, additional):
        super().storage(additional)
        if shutil.disk_usage(self.root).free < self.plan['reserve_free_bytes'] + additional:
            raise BudgetStop('diagnostic preparation free-disk reserve exhausted')

    def inventory_read(self, ref):
        path = Path(ref['manifest'])
        size = path.stat().st_size
        # Conservative two-pass allowance covers initial inventory hashing and
        # payload decoding; retries retain the same upper bound even without discovery.
        charge_bytes = 2 * size
        caps = self.plan['inventory_limits']
        if size > caps['bytes_per_manifest']:
            raise BudgetStop('finite inventory manifest byte allowance exhausted')
        ledger = self.root / 'ledgers' / 'inventory-reads.json'
        with runtime.kernel_lock(ledger.with_suffix('.lock')):
            value = read(ledger) if ledger.exists() else dict(caps=caps, attempts={}, total=0)
            own = value['attempts'].get(self.id, 0)
            if (value['caps'] != caps or own + charge_bytes > caps['bytes_per_attempt']
                    or value['total'] + charge_bytes > caps['aggregate_bytes']):
                raise BudgetStop('finite inventory phase read allowance exhausted')
            value['attempts'][self.id] = own + charge_bytes
            value['total'] += charge_bytes
            # Charge before reading: a hash/parse failure never refunds its attempted bytes.
            self.save(ledger, value, replace=True)
        data = path.read_bytes()
        if len(data) != size or sha256(data).hexdigest() != ref['sha256']:
            raise ValueError('frozen diagnostic inventory changed')
        self.charge(steps=1)
        return json.loads(data)


def reference_qa(run, corpus, tokenizer, fixture):
    from ncm_lab.data.tokenization import prompt_tokens
    outcomes, checked_groups = [], set()
    run.event('reference_qa', conversations=len(corpus['records']))
    for row in corpus['records']:
        run.charge(source=len(row['prompt_ids']), answer=len(row['answer_ids']), steps=1)
        if not fixture and (row['prompt_ids'] != prompt_tokens(tokenizer, row['prompt'])
                or row['answer_ids'] != tokenizer.encode(row['answer'], add_special_tokens=False) + corpus['eos_ids']):
            raise ValueError('authored prompt/reference token alignment changed: ' + row['id'])
        if row['domain'] == 'code' and row['group_id'] not in checked_groups:
            result = isolated_function_check(row['answer'], run.plan['sandbox'], 'solve', row['tests'], run.charge)
            if result.get('passed') is not True or result['tests'] != 8:
                raise ValueError('authored reference failed isolated QA: ' + row['id'] + ': ' + str(result))
            outcomes.append(dict(case_id=row['id'], group_id=row['group_id'], **result))
        checked_groups.add(row['group_id'])
    return dict(conversations=len(corpus['records']), logical_groups=len(checked_groups),
        functions=outcomes, functional_tests=sum(v['tests'] for v in outcomes), model_calls=0,
        scope='Authored reference/software validation only; no model-quality evidence')


def prepared_result(output, inputs):
    path = Path(output) / 'results-preparation.json'
    if not path.exists():
        return None
    value = runtime.small_json(path)
    if value['plan_identity'] != inputs['identity'] or value['sha256'] != canonical_hash(value['result']):
        raise ValueError('sealed diagnostic preparation result changed')
    result = value['result']
    receipt_path = Path(output) / 'attempts' / 'preparation' / result['attempt'] / 'receipt.json'
    if not receipt_path.exists():
        return None  # Interrupted publication is not a completed preparation.
    receipt = runtime.small_json(receipt_path)
    if receipt['status'] != 'completed':
        return None
    if (receipt['plan'] != reference(Path(output) / 'preparation-inputs.json')
            or receipt['result'] != reference(path)):
        raise ValueError('completed preparation receipt/publication changed')
    for ref in result['artifacts']:
        runtime.checked(ref)
    return result


def prepare(parent, output, selection=None, policy=Policy()):
    """Author and validate once; preserve failed attempts and all phase charges."""
    from ncm_lab.teacher.model import load_tokenizer
    parent, output = Path(parent).resolve(), Path(output).resolve()
    with runtime.kernel_lock(output / 'writer.lock'):
        core, held = selected_inputs(parent, selection, policy)
        input_path = output / 'preparation-inputs.json'
        if input_path.exists():
            inputs = runtime.small_json(input_path)
            expected = {k: v for k, v in inputs.items() if k not in ('schema', 'identity', 'inventories')}
            if (inputs['schema'] != SCHEMA or core != expected
                    or canonical_hash({k: v for k, v in inputs.items() if k != 'identity'}) != inputs['identity']):
                raise ValueError('immutable diagnostic preparation inputs changed')
        else:
            inputs = dict(schema=SCHEMA, **core,
                inventories=discover_inventories(parent, read(runtime.checked(core['parent'])), core['fixture']))
            inputs['identity'] = canonical_hash(inputs)
            # Small bootstrap metadata; every admitted attempt reserves its write allowance for it.
            write_json(input_path, inputs, exclusive=True)
        saved = prepared_result(output, inputs)
        if saved:
            return output / 'results-preparation.json'
        if len(list((output / 'attempts' / 'preparation').glob('*'))) >= policy.max_attempts:
            raise BudgetStop('finite diagnostic preparation retry allowance exhausted')
        run = PreparationRun(output, 'preparation', inputs)
        status, value = 'failed', None
        try:
            run.start()
            run.event('reading_frozen_inventories', manifests=len(inputs['inventories']))
            previous = [row for ref in inputs['inventories'] for row in inventory_rows(run.inventory_read(ref))]
            tokenizer = load_tokenizer(read(runtime.checked(inputs['settings']))['model'])
            corpus = prepare_corpus(tokenizer, inputs['eos_ids'][0], held, previous,
                policy, inputs['fixture'], run.charge, run.event)
            if corpus['template_sha256'] != read(runtime.checked(inputs['original_dataset']))['template_sha256']:
                raise ValueError('original pinned tokenizer template required')
            run.save(run.path / 'corpus.json', corpus)
            qa = reference_qa(run, corpus, tokenizer, inputs['fixture'])
            run.save(run.path / 'reference-qa.json', qa)
            run.event('reference_qa_completed', logical_groups=qa['logical_groups'],
                functions=len(qa['functions']), tests=qa['functional_tests'])
            if (output / 'corpus.json').exists():
                if read(output / 'corpus.json') != corpus:
                    raise ValueError('interrupted prepared corpus differs from deterministic authoring')
            else:
                run.save(output / 'corpus.json', corpus)
            value = dict(corpus=reference(output / 'corpus.json'), qa=reference(run.path / 'reference-qa.json'),
                counts=corpus['counts'], logical_groups=corpus['logical_groups'], model_calls=0,
                source=implementation_hash(), attempt=run.id,
                artifacts=[reference(output / 'corpus.json'), reference(run.path / 'corpus.json'),
                    reference(run.path / 'reference-qa.json')])
            wrapper = dict(plan_identity=inputs['identity'], result=value, sha256=canonical_hash(value))
            run.save(run.path / 'publication.json', wrapper)
            run.save(output / 'results-preparation.json', wrapper,
                replace=(output / 'results-preparation.json').exists())
            status = 'completed'
        except BaseException as exc:
            status = 'budget_stopped' if isinstance(exc, BudgetStop) else 'failed'
            value = dict(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()[-16000:])
        finally:
            status = run.finish(status, value, input_path)
        if status != 'completed':
            raise BudgetStop('diagnostic preparation ' + status + ': ' + str(value.get('error', 'cleanup failure')))
        return output / 'results-preparation.json'


def load_prepared(output):
    """Revalidate data and immutable inputs without any language-model forward."""
    output = Path(output).resolve()
    inputs = runtime.small_json(output / 'preparation-inputs.json')
    policy = Policy(**inputs['policy'])
    selection = inputs['selection']['manifest'] if inputs['selection'] else None
    core, held = selected_inputs(Path(inputs['parent']['manifest']).parent, selection, policy)
    if ({k: v for k, v in inputs.items() if k not in ('schema', 'identity', 'inventories')} != core
            or inputs['schema'] != SCHEMA
            or canonical_hash({k: v for k, v in inputs.items() if k != 'identity'}) != inputs['identity']
            or not 1 <= len(inputs['inventories']) <= INVENTORY_COUNT):
        raise ValueError('diagnostic preparation input identity changed')
    refs = inputs['inventories']
    if len({ref['manifest'] for ref in refs}) != len(refs) or sum(Path(ref['manifest']).stat().st_size for ref in refs) > 1024**3:
        raise ValueError('diagnostic inventory roster/read allowance changed')
    previous = []
    for ref in refs:
        path = bounded_reference(ref['manifest'])
        if path != ref:
            raise ValueError('frozen diagnostic inventory changed')
        previous.extend(inventory_rows(runtime.small_json(ref['manifest'], INVENTORY_BYTES)))
    result = prepared_result(output, inputs)
    if not result:
        raise ValueError('completed diagnostic preparation required')
    from ncm_lab.teacher.model import load_tokenizer
    tokenizer = load_tokenizer(read(runtime.checked(inputs['settings']))['model'])
    corpus = read(runtime.checked(result['corpus']))
    validate_corpus(corpus, held, previous, policy, inputs['fixture'], tokenizer)
    if (result['counts'] != corpus['counts'] or result['logical_groups'] != corpus['logical_groups']
            or result['model_calls'] != 0):
        raise ValueError('prepared diagnostic denominators/model-call contract changed')
    return inputs, corpus, policy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--fixture-policy', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        policy = Policy(**read(args.fixture_policy)) if args.fixture_policy else Policy()
        path = prepare(args.parent, args.output, args.selection, policy)
        print(json.dumps(dict(status='prepared', manifest=str(path), model_calls=0)), flush=True)
        return 0
    except (ValueError, OSError, BudgetStop, KeyError, TypeError) as exc:
        print(json.dumps(dict(status='failed', error=f'{type(exc).__name__}: {exc}')), flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
