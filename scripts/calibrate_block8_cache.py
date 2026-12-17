#!/usr/bin/env python3
"""Bounded numerical controls composed from the unchanged frozen Block8 core."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
import shutil
import traceback

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ncm_lab.block8 import commitment_inference as probes
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment_evaluation import load_model, frozen_check, release
from ncm_lab.block8.commitment_study import Run, runtime_signature
from ncm_lab.block8.coverage_evaluation import suppression
from ncm_lab.block8.coverage_seed_study import verified_executor
from ncm_lab.block8.curriculum_training import model_fingerprint
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, digest, implementation_hash, read, reference, write_json

MODULE = 'calibrate_block8_cache'
SCHEMA = 'block8_cache_numerical_calibration_v1'
POLICIES = ('bf16_default', 'bf16_math_sdpa', 'bf16_math_sdpa_no_reduced_gemm', 'fp32_math_sdpa_no_tf32')
CORE = 'ecebcdaa6358850e8a9a529cb654ffb8bf6d69584b5c671ac6ec474e3220c6da'


def flags():
    return dict(bf16_reduced_gemm=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        math_sdpa_reduction=torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
        tf32=torch.backends.cuda.matmul.allow_tf32, float32_precision=torch.get_float32_matmul_precision(),
        attention={k: getattr(torch.backends.cuda, k)() for k in
            ('flash_sdp_enabled', 'math_sdp_enabled', 'mem_efficient_sdp_enabled', 'cudnn_sdp_enabled')
            if hasattr(torch.backends.cuda, k)})


@contextmanager
def numerical_policy(name):
    if name not in POLICIES:
        raise ValueError('registered numerical policy required')
    original = flags()
    try:
        if name.endswith('no_reduced_gemm'):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        if name.startswith('fp32'):
            torch.set_float32_matmul_precision('highest')
            torch.backends.cuda.matmul.allow_tf32 = False
        if name != 'bf16_default':
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
        with nullcontext() if name == 'bf16_default' else sdpa_kernel(SDPBackend.MATH):
            yield flags()
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original['bf16_reduced_gemm']
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(original['math_sdpa_reduction'])
        torch.set_float32_matmul_precision(original['float32_precision'])
        torch.backends.cuda.matmul.allow_tf32 = original['tf32']
        if flags() != original:
            raise ValueError('numerical backend flags were not restored')


def difference(a, b):
    a, b = a.float(), b.float()
    if a.shape != b.shape or not bool(a.isfinite().all()) or not bool(b.isfinite().all()):
        raise ValueError('finite equal-shape observer states required')
    d = a - b
    return dict(maximum_absolute_error=float(d.abs().max()), rms_error=float(d.square().mean().sqrt()),
        relative_l2_error=float(d.norm() / b.norm().clamp_min(1e-12)))


class LayerObserver:
    """Read-only streams of prefix/answer differences; labels never enter hooks."""
    def __init__(self, model, prompt_length, earlier_length, *, maximum_bytes=256 * 1024**2):
        self.model, self.prompt = model, prompt_length
        self.earlier, self.context = earlier_length, prompt_length + earlier_length
        self.maximum_bytes, self.calls, self.handles = maximum_bytes, 0, []
        self.prefix, self.answer, self.rows = {}, {}, []

    def __enter__(self):
        def before(_module, _args):
            self.calls += 1
        self.handles.append(self.model.backbone.model.layers[0].register_forward_pre_hook(before))
        for index, layer in enumerate(self.model.backbone.model.layers):
            def capture(_module, _args, output, index=index):
                value = output.detach().float().cpu()
                cached_call = 2 + bool(self.earlier)
                if self.calls < cached_call:
                    self.prefix[index] = (torch.cat((self.prefix[index], value), 1)
                        if index in self.prefix else value.clone())
                elif self.calls == cached_call:
                    self.answer[index] = value.clone()
                elif self.calls == cached_call + 1:
                    if (value.shape[1] <= self.context or self.prefix[index].shape[1] != self.context
                            or value.shape[1] - self.context != self.answer[index].shape[1]):
                        raise ValueError('layer observer traversal/sequence geometry changed')
                    self.rows.append(dict(layer=index + 1, prefix_tokens=self.context,
                        answer_positions=self.answer[index].shape[1],
                        prefix=difference(self.prefix.pop(index), value[:, :self.context]),
                        answer=difference(self.answer.pop(index), value[:, self.context:])))
                else:
                    raise ValueError('unexpected extra traversal inside native layer observer')
                if sum(v.numel() * v.element_size() for v in (*self.prefix.values(), *self.answer.values())) > self.maximum_bytes:
                    raise BudgetStop('bounded layer-observer memory exhausted')
                return None
            self.handles.append(layer.register_forward_hook(capture))
        return self

    def __exit__(self, *error):
        for handle in self.handles:
            handle.remove()
        if error[0] is None and (len(self.rows) != 36 or self.prefix or self.answer):
            raise ValueError('all36 layer observations must complete')


def probability_metrics(cached, full, truth, suppressed=()):
    if cached.shape != full.shape or cached.ndim != 2:
        raise ValueError('equal two-dimensional vocabulary observations required')
    valid = torch.ones(cached.shape[1], dtype=torch.bool)
    if suppressed:
        valid[list(suppressed)] = False
    if not bool(valid.any()) or any(not bool(valid[t]) for t in truth) or len(truth) > len(cached):
        raise ValueError('valid external reference/policy vocabulary required')
    a, b = cached[:, valid].float(), full[:, valid].float()
    logp, logq = a.log_softmax(-1), b.log_softmax(-1)
    p, q = logp.exp(), logq.exp()
    ids = torch.arange(cached.shape[1])[valid]
    predicted_a, predicted_b = ids[a.argmax(-1)], ids[b.argmax(-1)]
    ref_ce = []
    for index, target in enumerate(truth):
        column = int((ids == target).nonzero()[0])
        ref_ce.append(dict(position=index + 1, reference_id=target,
            cached_nll=-float(logp[index, column]), full_nll=-float(logq[index, column])))
    return dict(kl_full_to_cached=(q * (logq - logp)).sum(-1).tolist(),
        total_variation=(.5 * (p - q).abs().sum(-1)).tolist(),
        cached_predictions=predicted_a.tolist(), full_predictions=predicted_b.tolist(),
        cached_top_probability=p.max(-1).values.tolist(), full_top_probability=q.max(-1).values.tolist(),
        reference_nll=ref_ce, vocabulary=len(ids),
        description='External probability/reference observations; no complete-answer correctness claim')


@torch.inference_mode()
def observe(model, row, start, kind, charge, reserve, suppressed):
    heads = []
    def head(_module, _args, output):
        value = output.detach().float().cpu().clone()
        heads.append(value[0] if value.ndim == 3 else value)
        return None
    hook = model.backbone.lm_head.register_forward_hook(head)
    try:
        with probes.backbone_calls(model, reserve) as calls:
            if kind == 'native':
                with LayerObserver(model, len(row['prompt_ids']), start) as layers:
                    measured = probes.native_parity(model, row['prompt_ids'], row['answer_ids'][:start], charge)
                layer_rows = layers.rows
            elif kind == 'causal':
                measured = probes.causal_parity(model.backbone, row['prompt_ids'], row['answer_ids'][:start], charge)
                layer_rows = []
            else:
                raise ValueError('native or causal numerical control required')
    finally:
        hook.remove()
    width = 8 if kind == 'native' else 1
    if len(heads) != 2 or any(v.shape != (width, model.backbone.config.vocab_size) for v in heads):
        raise ValueError('exactly two bounded vocabulary projections required')
    truth = row['answer_ids'][start:start + width]
    return dict(raw=measured, actual_backbone_calls=calls['calls'], layers=layer_rows,
        unmasked=probability_metrics(*heads, truth),
        policy=probability_metrics(*heads, truth, suppressed)), heads


@dataclass
class OriginalState:
    dtype: torch.dtype
    buffers: dict
    fingerprint: str

    @classmethod
    def capture(cls, model, check=lambda: None):
        dtypes = {p.dtype for p in model.parameters()}
        if dtypes != {torch.bfloat16}:
            raise ValueError('numerical calibration starts from uniformly BF16 checkpoint parameters')
        with torch.inference_mode(False):
            buffers = {k: v.detach().cpu().clone() for k, v in model.named_buffers()}
        if sum(v.numel() * v.element_size() for v in buffers.values()) > 1024**2:
            raise BudgetStop('bounded numerical-control buffer snapshot exhausted')
        return cls(torch.bfloat16, buffers, model_fingerprint(model, check))

    def restore(self, model, check=lambda: None):
        with torch.inference_mode(False):
            model.to(dtype=self.dtype)
            current = dict(model.named_buffers())
            if current.keys() != self.buffers.keys():
                raise ValueError('model buffer roster changed')
            for name, saved in self.buffers.items():
                parent, _, local = name.rpartition('.')
                module = model.get_submodule(parent) if parent else model
                module._buffers[local] = saved.to(current[name].device).clone()
        if model_fingerprint(model, check) != self.fingerprint:
            raise ValueError('BF16 parameter round-trip changed original checkpoint values')
        for name, value in model.named_buffers():
            expected = self.buffers[name]
            if value.dtype != expected.dtype or not torch.equal(value.cpu(), expected):
                raise ValueError('original buffer dtype/value not restored')


def limits(selected):
    b = selected['limits']
    maxima = dict(work_per_attempt=20000, aggregate_work=40000,
        source_positions_per_attempt=1000000, aggregate_source_positions=2000000,
        answer_canvas_positions_per_attempt=4096, aggregate_answer_canvas_positions=8192,
        retained_bytes_per_attempt=512 * 1024**2, aggregate_retained_bytes=1024**3,
        writes_per_attempt=1024**3, aggregate_writes=2 * 1024**3,
        model_asset_read_bytes_per_attempt=48 * 1024**3, aggregate_model_asset_read_bytes=96 * 1024**3,
        max_parameter_bytes=40000000000, max_cuda_allocated_bytes=48000000000)
    if (b['max_attempts'] != 2 or b['model_loads_per_attempt'] != 1
            or b['actual_backbone_calls_per_attempt'] != 128 or b['aggregate_backbone_calls'] != 256
            or b['max_stall_seconds'] != 14400 or any(b.get(k) != v for k, v in maxima.items())
            or any(type(value) is not int for value in b.values())):
        raise ValueError('registered finite numerical selection required')
    return dict(per_attempt_calls=b['work_per_attempt'], per_model_calls=b['aggregate_work'], aggregate_calls=b['aggregate_work'],
        per_attempt_source_positions=b['source_positions_per_attempt'], per_model_source_positions=b['aggregate_source_positions'], aggregate_source_positions=b['aggregate_source_positions'],
        per_attempt_answer_canvas=b['answer_canvas_positions_per_attempt'], per_model_answer_canvas=b['aggregate_answer_canvas_positions'], aggregate_answer_canvas=b['aggregate_answer_canvas_positions'],
        per_attempt_storage=b['retained_bytes_per_attempt'], per_model_storage=b['aggregate_retained_bytes'], aggregate_storage=b['aggregate_retained_bytes'],
        per_attempt_writes=b['writes_per_attempt'], per_model_writes=b['aggregate_writes'], aggregate_writes=b['aggregate_writes'],
        max_worker_log_bytes=32 * 1024**2, max_worker_log_bytes_per_invocation=16 * 1024**2,
        max_live_parameter_bytes=b['max_parameter_bytes'], max_cuda_allocated_bytes=b['max_cuda_allocated_bytes'],
        extra=dict(backbone_calls=dict(per_attempt=128, aggregate=256),
            asset_read_bytes=dict(per_attempt=b['model_asset_read_bytes_per_attempt'], aggregate=b['aggregate_model_asset_read_bytes'])))


def selected_rows(selected):
    corpus = read(runtime.checked(selected['corpus']))
    by_id = {r['id']: r for r in corpus['records']}
    basis = read(runtime.checked(selected['basis']))
    parent = read(runtime.checked(basis['plan']))
    if (selected['schema'] != 'block8_cache_numerical_calibration_selection_v1'
            or selected['core_source'] != CORE or len(selected['cases']) != 3
            or selected['policies'] != list(POLICIES)
            or selected['reference_tolerances'] != dict(absolute=.08, relative=.02)
            or selected['training'] is not False or selected['free_generation'] is not False
            or selected['changes_original_main_tolerances'] is not False
            or [(x['case_id'], x['start']) for x in selected['cases']] != [
                (basis['raw_metrics']['case_id'], 0), ('diagnostic-sort16-0-canonical', 0),
                ('diagnostic-code_clamp-0-canonical', 8)]
            or any(selected[k] != parent[k] for k in ('checkpoint', 'expected_fingerprint', 'corpus', 'original_dataset', 'asset_root'))
            or selected['settings'] != parent['inputs']['settings']):
        raise ValueError('three fixed prefixes and four numerical policies required')
    for entry in selected['cases']:
        row = by_id[entry['case_id']]
        if (canonical_hash(row) != entry['record_sha256'] or entry['start'] not in (0, 8)
                or not 1 <= len(row['prompt_ids']) <= 512 or not entry['start'] < len(row['answer_ids']) <= 128):
            raise ValueError('selected numerical prefix/data changed')
    return by_id


def seal(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('immutable numerical artifact changed')
    else:
        write_json(path, value, exclusive=True)


def snapshot(root, selected):
    ref = selected['frozen_core_executor']
    original = verified_executor(Path(ref['manifest']).parents[2], ref)
    if original['sha256'] != CORE or implementation_hash() != CORE:
        raise ValueError('calibration must compose the exact fully tested frozen core')
    source_root = Path(original['source_root'])
    destination = root / 'executors' / CORE
    files = dict(original['files'])
    if sum((source_root / name).stat().st_size for name in files) > 16 * 1024**2:
        raise BudgetStop('bounded numerical core snapshot exhausted')
    for name, expected in files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source_root / name, target)
        if digest(target) != expected:
            raise ValueError('numerical frozen core changed')
    script = destination / (MODULE + '.py')
    own = Path(__file__).resolve()
    if own.stat().st_size > 256 * 1024:
        raise BudgetStop('bounded composing numerical workflow exhausted')
    if not script.exists():
        shutil.copyfile(own, script)
    if digest(script) != digest(own):
        raise ValueError('composing numerical workflow changed before sealing')
    files[script.name] = digest(script)
    seal(destination / 'manifest.json', dict(schema='block8_panel_executor_v1', sha256=CORE,
        source_root=str(destination), files=files))
    return reference(destination / 'manifest.json')


def make_plan(root):
    root = Path(root).resolve()
    with runtime.kernel_lock(root / 'writer.lock'):
        if (root / 'plan.json').exists():
            return load_plan(root)[0]
        selected = runtime.small_json(root / 'selection.json')
        selected_rows(selected)
        runtime.checked(selected['basis'])
        caps = limits(selected)
        # One bounded precharged metadata snapshot; repeated failed planning is
        # capped independently from the two measurement attempts.
        ledger = root / 'planning.json'
        previous = read(ledger) if ledger.exists() else []
        if len(previous) >= 2:
            raise BudgetStop('finite numerical planning attempts exhausted')
        attempt = 'planning-' + str(len(previous))
        for writer in runtime.writers(root, 'numerics', dict(limits=caps), attempt):
            runtime.logical_write(writer, 16 * 1024**2)
        seal(root / ('planning-' + str(len(previous)) + '.json'), dict(source=CORE, entrypoint=digest(__file__)))
        from ncm_lab.runtime.io import atomic_json
        atomic_json(ledger, previous + [attempt])
        fixture = bool(read(runtime.checked(selected['settings']))['model'].get('fixture'))
        core = dict(selection=reference(root / 'selection.json'), checkpoint=selected['checkpoint'],
            expected_fingerprint=selected['expected_fingerprint'], corpus=selected['corpus'],
            inputs=dict(settings=selected['settings']), original_dataset=selected['original_dataset'],
            asset_root=selected['asset_root'], limits=caps, initial_executor=snapshot(root, selected),
            runtime=runtime_signature(), initial_flags=flags(), reserve_free_bytes=1 if fixture else 50000000000,
            origin='software_fixture' if fixture else 'actual_frozen_checkpoint_numerical_controls',
            policy=dict(max_attempts=2, max_stall_seconds=14400), jobs=['numerics'],
            training=False, free_generation=False, original_main_tolerances_unchanged=True)
        seal(root / 'resolved_config.json', dict(schema=SCHEMA + '_resolved', **core))
        plan = dict(schema=SCHEMA, **core, resolved_config=reference(root / 'resolved_config.json'))
        plan['identity'] = canonical_hash(plan)
        seal(root / 'plan.json', plan)
        return root / 'plan.json'


def load_plan(root):
    from types import SimpleNamespace
    root = Path(root).resolve()
    plan = runtime.small_json(root / 'plan.json')
    raw = {k: v for k, v in plan.items() if k != 'identity'}
    core = {k: v for k, v in raw.items() if k not in ('schema', 'resolved_config')}
    if plan['schema'] != SCHEMA or canonical_hash(raw) != plan['identity']:
        raise ValueError('sealed numerical plan changed')
    if read(runtime.checked(plan['resolved_config'])) != dict(schema=SCHEMA + '_resolved', **core):
        raise ValueError('numerical resolved config changed')
    selected = read(runtime.checked(plan['selection']))
    selected_rows(selected)
    if plan['limits'] != limits(selected) or plan['runtime'] != runtime_signature() or plan['initial_flags'] != flags():
        raise ValueError('numerical resource/runtime policy changed')
    for key in ('checkpoint', 'expected_fingerprint', 'corpus', 'original_dataset', 'asset_root'):
        if plan[key] != selected[key]:
            raise ValueError('numerical model/data identity changed')
    source = verified_executor(root, plan['initial_executor'])
    if source['files'].get(MODULE + '.py') != digest(__file__):
        raise ValueError('use the sealed composing numerical workflow')
    return root / 'plan.json', plan, SimpleNamespace(**plan['policy'])


def save_heads(run, key, heads):
    refs = {}
    for name, value in zip(('cached', 'full'), heads, strict=True):
        path = run.path / (key + '-' + name + '.pt')
        # Each vocabulary tensor remains below the shared8MiB reference cap.
        run.tensor(path, dict(logits=value))
        refs[name] = reference(path)
    return refs


def report_text(result):
    lines = ['# Frozen-checkpoint numerical calibration', '',
        'No training or full answers. Original main-study tolerances and failed outcomes remain unchanged.', '',
        '| Policy | Kind | Prefix | Max error | Outside | Argmax changes | Max policy KL |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for row in result['comparisons']:
        raw = row['raw']
        lines.append(f"| {row['policy']} | {row['kind']} | {row['case']['case_id']}@{row['case']['start']} "
            f"| {raw['maximum_absolute_error']:.6g} | {raw['outside_tolerance_fraction']:.6g} "
            f"| {raw['argmax_disagreements']} | {max(row['policy_probabilities']['kl_full_to_cached']):.6g} |")
    lines.extend(['', 'BF16 parameters and all registered buffers pass the exact post-FP32 round-trip check.',
        'These are numerical controls on three fixed prefixes, not complete-answer quality evidence.', ''])
    return '\n'.join(lines)


@torch.inference_mode()
def measure(run, plan):
    from ncm_lab.block8.transfer_evaluation import memory_check
    selected = read(runtime.checked(plan['selection']))
    by_id = selected_rows(selected)
    model, tokenizer, settings, stamp, fingerprint = load_model(run, plan, True)
    original = OriginalState.capture(model, run.meter.check)
    if original.fingerprint != fingerprint:
        raise ValueError('loaded/source numerical model fingerprints differ')
    suppressed = suppression(model, tokenizer, settings['model'].get('eos_ids', [151645, 151643]))
    results, refs, first = [], [], None
    try:
        for policy in POLICIES:
            if policy.startswith('fp32'):
                with torch.inference_mode(False):
                    model.to(dtype=torch.float32)
                stamp = parameter_stamp(model)
                memory_check(plan, model)
            with numerical_policy(policy) as active:
                for kind in ('native', 'causal'):
                    for index, entry in enumerate(selected['cases']):
                        row = by_id[entry['case_id']]
                        key = policy + '-' + kind + '-' + str(index)
                        data, heads = observe(model, row, entry['start'], kind, run.charge,
                            lambda n: run.reserve('backbone_calls', n), suppressed)
                        frozen_check(model, stamp)
                        memory_check(plan, model)
                        tensors = save_heads(run, key, heads)
                        value = dict(policy=policy, kind=kind, case=entry, flags=active,
                            dtype=str(next(model.parameters()).dtype), logits=tensors,
                            policy_probabilities=data.pop('policy'), **data)
                        path = run.path / (key + '.json')
                        run.save(path, value)
                        refs.extend((reference(path), *tensors.values()))
                        results.append(value)
                        run.event('numerical_prefix', policy=policy, kind=kind, completed=index + 1, total=3,
                            raw_tolerance_passed=data['raw']['passed'], max_error=data['raw']['maximum_absolute_error'])
                        if policy == POLICIES[0] and kind == 'native' and index == 0:
                            first = [v.clone() for v in heads]
                            repeat, again = observe(model, row, entry['start'], kind, run.charge,
                                lambda n: run.reserve('backbone_calls', n), suppressed)
                            repeated = dict(cached=probes.parity(first[0], again[0]), full=probes.parity(first[1], again[1]),
                                comparison=repeat, logits=save_heads(run, 'same-path-repeat', again))
                            run.save(run.path / 'same-path-repeat.json', repeated)
                            refs.extend((reference(run.path / 'same-path-repeat.json'), *repeated['logits'].values()))
                            first = None
                        del heads
        total = sum(v['actual_backbone_calls'] for v in results) + repeated['comparison']['actual_backbone_calls']
        if len(results) != 24 or total != 71:
            raise ValueError('complete24 numerical comparisons and71 actual traversals required')
        original.restore(model, run.meter.check)
        return dict(comparisons=results, artifacts=refs, model_loads=1, optimizer_updates=0,
            actual_backbone_calls=total, origin=plan['origin'],
            bf16_parameter_and_buffer_round_trip_verified=True,
            original_main_tolerances_unchanged=True, free_generation=False)
    finally:
        # Even failed observations must leave process-global numerical flags restored.
        del model, tokenizer
        release()


def execute_job(root):
    with runtime.kernel_lock(Path(root) / 'worker.lock'):
        path, plan, policy = load_plan(root)
        result_path = path.parent / 'results-numerics.json'
        if result_path.exists():
            value = read(result_path)
            if value['plan_identity'] != plan['identity'] or canonical_hash(value['result']) != value['sha256']:
                raise ValueError('numerical results changed')
            receipt = path.parent / 'attempts/numerics' / value['result']['attempt'] / 'receipt.json'
            if receipt.exists() and read(receipt)['status'] == 'completed':
                if read(receipt)['result'] != reference(result_path):
                    raise ValueError('completed numerical receipt changed')
                for ref in value['result']['artifacts']:
                    runtime.checked(ref)
                return 0
        if len(list((path.parent / 'attempts/numerics').glob('*'))) >= policy.max_attempts:
            raise BudgetStop('finite numerical retry allowance exhausted')
        run = Run(path.parent, 'numerics', plan)
        status, result = 'failed', None
        try:
            run.start()
            result = measure(run, plan)
            run.markdown(run.path / 'report.md', report_text(result))
            result['report'] = reference(run.path / 'report.md')
            result['artifacts'].append(result['report'])
            result['attempt'] = run.id
            wrapper = dict(plan_identity=plan['identity'], result=result, sha256=canonical_hash(result))
            run.save(run.path / 'publication.json', wrapper)
            run.save(result_path, wrapper, replace=result_path.exists())
            status = 'completed'
        except BaseException as exc:
            result = dict(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()[-16000:])
            print(result, flush=True)
            status = 'budget_stopped' if isinstance(exc, BudgetStop) else 'failed'
        finally:
            status = run.finish(status, result, path)
        return 0 if status == 'completed' else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', choices=['numerics'])
    args = parser.parse_args(argv)
    try:
        if args.worker:
            if not args.execute:
                raise ValueError('worker requires explicit execution')
            return execute_job(args.output)
        make_plan(args.output)
        if not args.execute:
            print('Numerical plan sealed; no model work started.', flush=True)
            return 0
        state = runtime.supervise(args.output, loader=load_plan, jobs=('numerics',), worker_module=MODULE)
        return 0 if state['status'] == 'completed' else 2
    except (ValueError, OSError, KeyError, TypeError, BudgetStop) as exc:
        print(f'{type(exc).__name__}: {exc}', flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
