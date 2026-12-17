"""Grouped fourfold coverage, preserved value strata and exactly paired work.

The broader arm includes the retained long problems. Explicit membership lists
avoid copying a conversation into two nominal splits or treating it as a new one.
"""

from collections import Counter, defaultdict
import json
import random

from ncm_lab.block8.commitment_data import problem_key
from ncm_lab.block8.coverage_data import Cycle, borrowed
from ncm_lab.block8.curriculum_data import FAMILIES, task
from ncm_lab.block8.transfer_data import LONG_FAMILIES, long_task
from ncm_lab.data.tokenization import prompt_tokens
from ncm_lab.runtime.io import canonical_hash

SCHEMA = 'block8_coverage_scaling_corpus_v1'
ARMS = ('replay', 'expanded')
LONG_CANDIDATES = 10000
SHORT_CANDIDATES = 4096
MAX_RECORDS = 2000
MAX_CORPUS_BYTES = 16 * 1024**2


def inherited(short, retained):
    return [borrowed(r, 'shared') for r in short] + [borrowed(r, 'long_train') for r in retained]


def length_quotas(retained, policy):
    result = {}
    for family in LONG_FAMILIES:
        counts = Counter((len(r['prompt_ids']),len(r['answer_ids'])) for r in retained if r['family'] == family)
        if sum(counts.values()) != policy.replay_per_family:
            raise ValueError('exact retained long-family draw bank required')
        result[family] = {n: 4*c for n,c in counts.items()}
    return result


def encode(raw, tokenizer, eos, policy, fixture, length=None, prompt_length=None):
    if fixture:
        prompt = [1]+[4]*((prompt_length or 2)-1)
        answer = [8] * ((length or (11 if raw['family'] in LONG_FAMILIES else 2))-1) + [eos]
    else:
        prompt = prompt_tokens(tokenizer, raw['prompt'])
        answer = tokenizer.encode(raw['answer'], add_special_tokens=False) + [eos]
    if (not prompt or len(prompt) > policy.max_prompt_tokens or not 1 <= len(answer) <= 128
            or eos in answer[:-1]):
        raise ValueError('bounded complete prompt/reference and genuine EOS required')
    return prompt, answer


def prepare_corpus(tokenizer, eos, short, retained, previous, policy, fixture=False,
                   charge=lambda **kw: None, emit=lambda *a, **kw: None):
    rows = inherited(short, retained)
    excluded = {problem_key(r) for r in previous}
    seen, groups = set(excluded), {r['group_id'] for r in previous}
    quotas = length_quotas(retained, policy)
    attempts = 0
    emit('authoring_broader_long_parameters')
    for family in LONG_FAMILIES:
        lengths = Counter((len(r['prompt_ids']),len(r['answer_ids'])) for r in retained if r['family'] == family)
        counts = Counter()
        for index in range(LONG_CANDIDATES):
            attempts += 1
            charge(steps=1)
            raw = long_task(family, index, policy.seed)
            key = problem_key(raw)
            if key in seen or 'algorithmic:' + raw['semantic_key'] in groups:
                continue
            split = ('long_train' if sum(lengths.values()) < policy.train_per_family
                else 'dev' if counts['dev'] < policy.dev_per_family else 'confirm')
            wanted = next((n for n,q in quotas[family].items() if lengths[n] < q), None)
            prompt, answer = encode(raw, tokenizer, eos, policy, fixture,
                wanted[1] if wanted else None,wanted[0] if wanted else None)
            profile = len(prompt),len(answer)
            if split == 'long_train' and lengths[profile] >= quotas[family].get(profile, 0):
                continue
            group = 'scaling:' + key
            rows.append(dict(id=f'scaling-{split}-{family}-{index}', split=split,
                group_id=group, exclusion_key=key, candidate_index=index,
                prompt_ids=prompt, answer_ids=answer, origin='new_scaling_parameters', **raw))
            charge(source=len(prompt), answer=len(answer), steps=1)
            seen.add(key)
            groups.add(group)
            counts[split] += 1
            if split == 'long_train':
                lengths[profile] += 1
            if (sum(lengths.values()) == policy.train_per_family
                    and counts['dev'] == policy.dev_per_family and counts['confirm'] == policy.confirm_per_family):
                break
        else:
            raise ValueError('finite long coverage candidate allowance exhausted: ' + family)
    emit('authoring_fresh_short_retention')
    for family in FAMILIES:
        count = 0
        for index in range(SHORT_CANDIDATES):
            attempts += 1
            charge(steps=1)
            raw = dict(family=family, **task(family, index, policy.seed, dev=True))
            key = problem_key(raw)
            if key in seen or 'algorithmic:' + raw['semantic_key'] in groups:
                continue
            prompt, answer = encode(raw, tokenizer, eos, policy, fixture)
            group = 'scaling:' + key
            rows.append(dict(id=f'scaling-retention-{family}-{index}', split='retention',
                group_id=group, exclusion_key=key, candidate_index=index,
                prompt_ids=prompt, answer_ids=answer, origin='new_scaling_parameters', **raw))
            charge(source=len(prompt), answer=len(answer), steps=1)
            seen.add(key)
            groups.add(group)
            count += 1
            if count == policy.retention_per_family:
                break
        else:
            raise ValueError('finite short coverage candidate allowance exhausted: ' + family)
    result = dict(schema=SCHEMA, records=rows, fixture=fixture, seed=policy.seed, eos_ids=[eos],
        template_sha256=canonical_hash(tokenizer.chat_template), excluded_prior_keys=sorted(excluded),
        counts=dict(Counter(r['split'] for r in rows)), candidate_attempts=attempts,
        arm_record_ids=dict(replay=sorted(r['id'] for r in retained),
            expanded=sorted(r['id'] for r in rows if r['split'] == 'long_train')),
        scope='Fourfold unique problem coverage; same canonical templates/length strata; fixtures are software only')
    validate_corpus(result, short, retained, previous, policy, fixture)
    if len(json.dumps(result).encode()) > MAX_CORPUS_BYTES:
        raise ValueError('finite scaling corpus byte allowance exhausted')
    emit('tokenization_completed', counts=result['counts'], candidate_attempts=attempts)
    return result


def validate_corpus(value, short, retained, previous, policy, fixture):
    rows = value['records']
    expected = inherited(short, retained)
    excluded = {problem_key(r) for r in previous}
    if (value['schema'] != SCHEMA or type(value['fixture']) is not bool or value['fixture'] != fixture
            or value['seed'] != policy.seed or value['excluded_prior_keys'] != sorted(excluded)
            or not 1 <= len(rows) <= MAX_RECORDS
            or len({r['id'] for r in rows}) != len(rows) or len({r['group_id'] for r in rows}) != len(rows)
            or not 1 <= value['candidate_attempts'] <= 8*LONG_CANDIDATES+16*SHORT_CANDIDATES):
        raise ValueError('bounded distinct scaling corpus and inventory required')
    by_id = {r['id']:r for r in rows}
    if any(by_id.get(r['id']) != r for r in expected):
        raise ValueError('retained training records changed')
    old_ids = {r['id'] for r in expected}
    seen = set()
    for row in rows:
        if (row['split'] not in ('shared','long_train','dev','confirm','retention')
                or not row['prompt_ids'] or len(row['prompt_ids']) > policy.max_prompt_tokens
                or not 1 <= len(row['answer_ids']) <= 128 or row['answer_ids'][-1] not in value['eos_ids']
                or any(type(t) is not int or t < 0 for t in row['prompt_ids']+row['answer_ids'])
                or any(t in value['eos_ids'] for t in row['answer_ids'][:-1])):
            raise ValueError('scaling split/true token lengths/EOS changed')
        if row['id'] in old_ids:
            continue
        index = row['candidate_index']
        short_row = row['split'] == 'retention'
        families, cap = (FAMILIES, SHORT_CANDIDATES) if short_row else (LONG_FAMILIES, LONG_CANDIDATES)
        if row['family'] not in families or type(index) is not int or not 0 <= index < cap:
            raise ValueError('bounded authored scaling identity required')
        raw = (dict(family=row['family'], **task(row['family'], index, policy.seed, dev=True))
            if short_row else long_task(row['family'], index, policy.seed))
        key = problem_key(row)
        if (row['split'] == 'shared' or key in excluded or key in seen or row['exclusion_key'] != key
                or row['group_id'] != 'scaling:' + key or any(row[k] != v for k,v in raw.items())
                or row['origin'] != 'new_scaling_parameters'):
            raise ValueError('new scaling gold/identity/split exclusion changed')
        seen.add(key)
    if {r['id'] for r in rows if r['split'] == 'shared'} != {r['id'] for r in short}:
        raise ValueError('shared short rehearsal roster changed')
    for family, quotas in length_quotas(retained, policy).items():
        chosen = [r for r in rows if r['family'] == family]
        if Counter((len(r['prompt_ids']),len(r['answer_ids'])) for r in chosen if r['split'] == 'long_train') != quotas:
            raise ValueError('fourfold true prompt/answer-length strata changed')
        for split, count in (('dev',policy.dev_per_family),('confirm',policy.confirm_per_family)):
            if sum(r['split'] == split for r in chosen) != count:
                raise ValueError('fresh long evaluation quota changed')
    if any(sum(r['split'] == 'retention' and r['family'] == f for r in rows) != policy.retention_per_family for f in FAMILIES):
        raise ValueError('fresh short retention quota changed')
    members = dict(replay=sorted(r['id'] for r in retained),
        expanded=sorted(r['id'] for r in rows if r['split'] == 'long_train'))
    if value['arm_record_ids'] != members or not set(members['replay']) < set(members['expanded']):
        raise ValueError('retained/broader arm membership changed')
    if value['counts'] != dict(Counter(r['split'] for r in rows)):
        raise ValueError('scaling corpus counts changed')
    if not fixture and (len(short) != 512 or value['counts'] != dict(shared=512, long_train=512,
            dev=256, confirm=256, retention=128)):
        raise ValueError('real scaling cohorts cannot be weakened')


def paired_draws(value, policy):
    rows = {r['id']:r for r in value['records']}
    hashes = {i:canonical_hash(r) for i,r in rows.items()}
    rng = random.Random(policy.seed)
    coverage = [(i,start) for i in value['arm_record_ids']['expanded'] for start in range(0,len(rows[i]['answer_ids']),8)]
    if len(coverage) > policy.steps*4:
        raise ValueError('fixed horizon cannot visit every broader long position')
    broader = Cycle(coverage, rng)
    terminal = Cycle([(r['id'], (len(r['answer_ids'])-1)//8*8) for r in rows.values() if r['split'] == 'shared'], rng)
    short = Cycle([(r['id'],s) for r in rows.values() if r['split'] == 'shared' for s in range(0,len(r['answer_ids']),8)], rng)
    replay = defaultdict(list)
    for i in value['arm_record_ids']['replay']:
        replay[rows[i]['family'],len(rows[i]['prompt_ids']),len(rows[i]['answer_ids'])].append(i)
    pools = {}

    def draw(i, start, pool):
        return dict(id=i, start=start, length=min(8,len(rows[i]['answer_ids'])-start),
            record_sha256=hashes[i], pool=pool)

    result = {arm:[] for arm in ARMS}
    for _ in range(policy.steps):
        shared = [draw(*terminal.next(),'short'), *[draw(*short.next(),'short') for _ in range(3)]]
        batches = {arm:list(shared) for arm in ARMS}
        for _ in range(4):
            i,start = broader.next()
            row = rows[i]
            key = row['family'],len(row['prompt_ids']),len(row['answer_ids']),start
            if key not in pools:
                pools[key] = Cycle(sorted(replay[key[:3]]),rng)
            batches['expanded'].append(draw(i,start,'long'))
            batches['replay'].append(draw(pools[key].next(),start,'long'))
        for arm in ARMS:
            result[arm].append(batches[arm])
    audit_draws(value,result,policy)
    return result


def audit_draws(value, draws, policy):
    rows = {r['id']:r for r in value['records']}
    visits = {arm:Counter() for arm in ARMS}
    totals = {arm:Counter() for arm in ARMS}
    if set(draws) != set(ARMS) or any(len(draws[arm]) != policy.steps for arm in ARMS):
        raise ValueError('two fixed scaling draw banks required')
    for arm in ARMS:
        members = set(value['arm_record_ids'][arm])
        for batch in draws[arm]:
            if len(batch) != 8 or [d['pool'] for d in batch] != ['short']*4+['long']*4:
                raise ValueError('eight matched mixed block draws required')
            for d in batch:
                row = rows[d['id']]
                allowed = row['split'] == 'shared' if d['pool'] == 'short' else row['id'] in members
                if (not allowed or d['record_sha256'] != canonical_hash(row)
                        or type(d['start']) is not int or d['start']%8 or not 0 <= d['start'] < len(row['answer_ids'])
                        or type(d['length']) is not int
                        or d['length'] != min(8,len(row['answer_ids'])-d['start'])):
                    raise ValueError('scaling draw membership/hash/true-label bounds changed')
                totals[arm]['supervised_positions'] += d['length']
                totals[arm]['terminal_anchors'] += row['answer_ids'][d['start']+d['length']-1] in value['eos_ids']
                totals[arm][d['pool']+'_positions'] += d['length']
                totals[arm]['native_source_positions'] += len(row['prompt_ids'])+d['start']+8
                totals[arm]['causal_source_positions'] += len(row['prompt_ids'])+d['start']+d['length']-1
                if d['pool'] == 'long':
                    for j in range(d['start'],d['start']+d['length']):
                        visits[arm][row['id'],j] += 1
    for left,right in zip(draws['replay'],draws['expanded'],strict=True):
        if left[:4] != right[:4]:
            raise ValueError('shared short rehearsal changed across arms')
        for a,b in zip(left[4:],right[4:],strict=True):
            ra,rb = rows[a['id']],rows[b['id']]
            if (ra['family'],len(ra['prompt_ids']),len(ra['answer_ids']),a['start'],a['length']) != (rb['family'],len(rb['prompt_ids']),len(rb['answer_ids']),b['start'],b['length']):
                raise ValueError('paired family/start/true-length/EOS exposure changed')
    minimum = min(visits['expanded'][i,j] for i in value['arm_record_ids']['expanded'] for j in range(len(rows[i]['answer_ids'])))
    if minimum < 1 or totals['replay'] != totals['expanded']:
        raise ValueError('every broader long position and matched supervision required')
    return dict(**totals['expanded'], native_views=policy.steps*8,
        expanded_minimum_position_visits=minimum,
        expanded_unique_positions=sum(len(rows[i]['answer_ids']) for i in value['arm_record_ids']['expanded']),
        replay_unique_positions=sum(len(rows[i]['answer_ids']) for i in value['arm_record_ids']['replay']))
