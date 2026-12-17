"""Matched, screened answers and frozen-coordinate targets for the two-arm pilot."""

import ast
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
import os
import random
import re
import statistics

import torch

from ncm_lab.block8.data import BlockDataset
from ncm_lab.block8.inference_experiment import repetition
from ncm_lab.block8.runtime import checked
from ncm_lab.block8.targets import TensorStore, TARGETS
from ncm_lab.block8.training import load_codec
from ncm_lab.data.records import Example
from ncm_lab.runtime.io import canonical_hash, digest, implementation_hash, read, reference
from ncm_lab.stage1.io import account
from ncm_lab.stage3.data import generation_policy
from ncm_lab.teacher.model import load_original, load_tokenizer, prediction_states

LABELS = {"yes", "no", "true", "false", "entailment", "contradiction", "neutral", "positive", "negative"}


def normalized(text):
    return " ".join(text.lower().strip().rstrip(".! ").split())


def number(text):
    """Read one literal scalar; ambiguous sets or symbolic answers are unsupported."""
    boxes = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",text)
    literal = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    scalar = literal+r"(?:/"+literal+r")?%?"
    units = r"(?:dollars?|cents?|minutes?|hours?|seconds?|days?|weeks?|months?|years?|degrees?|meters?|metres?|centimeters?|centimetres?|kilometers?|kilometres?|kilograms?|grams?|liters?|litres?|cm|km|kg)"

    def clean(value):
        value=re.sub(r"\\(?:d?frac)\{([+-]?[\d.]+)\}\{([+-]?[\d.]+)\}",r"\1/\2",value)
        value=re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}",r"\1",value)
        value=value.replace(r"\%","%").replace(r"\,","").replace(r"\ "," ").replace(r"\$","$")
        value=value.replace("**","").replace("__","").strip(" $*\t")
        value=re.sub(r"\([A-E]\)","",value)
        return re.sub(r"(?<=\d)\s*/\s*(?=[+-]?\d)","/",value).strip()

    def convert(token):
        try:
            percent=token.endswith("%")
            parts=token.rstrip("%").replace(",","").split("/")
            result=Fraction(Decimal(parts[0]))/(Fraction(Decimal(parts[1])) if len(parts)==2 else 1)
            return str(result/(100 if percent else 1))
        except (ValueError,InvalidOperation,ZeroDivisionError):
            return None

    if boxes:
        values=[]
        for box in boxes:
            value=clean(box)
            match=re.fullmatch("("+scalar+")(?:\\s+"+units+")?",value,re.I)
            if not match:
                return None
            values.append(convert(match[1]))
        return values[-1] if values[-1] is not None and len(set(values))==1 else None
    value=clean(text.strip().splitlines()[-1] if text.strip() else "")
    if value.count("=")>1:
        return None
    if "=" in value:
        value=value.rsplit("=",1)[-1]
    if "####" in value:
        value=value.rsplit("####",1)[-1]
    if re.search(r"[\[\](){}^<>\\×]|\b(?:sqrt|root|sin|cos|tan|log|pi|times|twice|plus|minus|divided|negative)\b",value,re.I):
        return None
    hits=list(re.finditer(r"(?<![\w.,+-])"+scalar+r"(?!\w|\.\d|,\d)",value))
    if len(hits)!=1:
        return None
    hit=hits[0]
    extra=value[:hit.start()]+value[hit.end():]
    if re.search(r"[\d+*/^=]",extra):
        return None
    return convert(hit.group())


def python_blocks(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if not blocks and text.lstrip().startswith(("def ", "class ", "import ", "from ")):
        blocks = [text]
    if not blocks:
        return None
    try:
        trees = [ast.parse(code.strip()) for code in blocks]
        return trees if any(tree.body for tree in trees) else None
    except (SyntaxError, ValueError, RecursionError):
        return None


def domain(parent):
    if parent.source_type == "software_fixture":
        return "instruction"
    source = parent.provenance.get("component_source", "").lower()
    if "code" in source:
        return "code"
    if "math" in source or "gsm8k" in source:
        return "math"
    return "instruction"


def reference_text(parent, tokenizer=None):
    return parent.provenance.get("reference_text") or tokenizer.decode(parent.answer_ids, skip_special_tokens=True)


def eligible(parent, maximum):
    if parent.split != "train" or len(parent.answer_ids) > maximum or not parent.eos_genuine or parent.censored:
        return False
    if parent.source_type == "software_fixture":
        return True
    text = reference_text(parent)
    if not text.strip() or repetition(parent.answer_ids[:-1])["longest_identical_run"] >= 16:
        return False
    kind = domain(parent)
    return (number(text) is not None if kind == "math" else
            python_blocks(text) is not None if kind == "code" else True)


def candidate_order(data, policy):
    ids = list(data.ids["train"])
    random.Random(policy.seed).shuffle(ids)
    buckets = defaultdict(lambda: defaultdict(list))
    seen_groups, seen_prompts = set(), set()
    for key in ids[:policy.scan_limit]:
        parent = data.parent(key)
        prompt = canonical_hash(parent.prompt_ids)
        if parent.group_id in seen_groups or prompt in seen_prompts or not eligible(parent, policy.teacher_new_tokens):
            continue
        seen_groups.add(parent.group_id)
        seen_prompts.add(prompt)
        buckets[domain(parent)][parent.provenance.get("component_source", parent.source_type)].append(key)
    selected, counts = [], Counter()
    while len(selected) < policy.candidate_limit:
        progress = False
        for kind in sorted(policy.domain_counts):
            for source in sorted(buckets[kind]):
                if buckets[kind][source]:
                    selected.append(buckets[kind][source].pop())
                    counts[kind] += 1
                    progress = True
                    if len(selected) == policy.candidate_limit:
                        break
            if len(selected) == policy.candidate_limit:
                break
        if not progress:
            break
    if any(counts[kind] < amount for kind, amount in policy.domain_counts.items()):
        raise ValueError(f"insufficient screened candidate capacity: {dict(counts)}")
    return selected


def screen_pair(parent, tokens, tokenizer, eos, vocab):
    if not tokens or tokens[-1] not in eos or any(x in eos for x in tokens[:-1]):
        return "no_genuine_eos", None
    if any(type(x) is not int or not 0 <= x < vocab for x in tokens):
        return "invalid_token", None
    if repetition(tokens[:-1])["longest_identical_run"] >= 16:
        return "identical_token_run", None
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    if not text.strip():
        return "empty_answer", None
    kind, original = domain(parent), reference_text(parent, tokenizer)
    scope = "structural_only; semantic correctness unmeasured"
    if kind == "math":
        if number(original) is None:
            return "unsupported_scalar_reference",None
        if number(text) != number(original):
            return "numeric_reference_disagreement", None
        scope = "numeric_final_answer_reference_agreement; reference truth not independently established"
    elif kind == "code":
        if python_blocks(text) is None:
            return "python_syntax", None
        scope = "Python AST syntax; functional correctness unmeasured; no generated code execution"
    elif normalized(original) in LABELS:
        if normalized(text) != normalized(original):
            return "classification_reference_disagreement", None
        scope = "classification_reference_agreement"
    if text.count("```") % 2:
        return "unclosed_code_fence", None
    return None, dict(domain=kind, correctness_scope=scope, teacher_text=text)


def next_batch(data,candidates,cursor,size,counts,quotas,cache,reviews):
    """Pack eligible parents across skipped/quota-filled candidate slices."""
    batch=[]
    while cursor < len(candidates) and len(batch) < size:
        key=candidates[cursor]
        cursor+=1
        parent=data.parent(key)
        if counts[domain(parent)] >= quotas[domain(parent)] or (cache/f"pair-{key}.json").exists():
            continue
        if key in reviews and reviews[key]["rejection"] is not None:
            continue
        decision=cache/f"candidate-{key}.json"
        if key not in reviews and decision.exists() and read(decision)["rejection"] is not None:
            continue
        batch.append((key,parent))
    return cursor,batch


def generate_batch(teacher, tokenizer, parents, policy, eos):
    device = next(teacher.parameters()).device
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]
    width = max(len(parent.prompt_ids) for parent in parents)
    ids = torch.full((len(parents), width), pad, device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, parent in enumerate(parents):
        ids[row, -len(parent.prompt_ids):] = torch.tensor(parent.prompt_ids, device=device)
        mask[row, -len(parent.prompt_ids):] = 1
    config = generation_policy(teacher, tokenizer, policy.teacher_new_tokens, eos)
    config.pad_token_id = pad
    config.suppress_tokens = sorted((set(tokenizer.all_special_ids) | set(range(
        len(tokenizer), teacher.config.vocab_size
    ))) - set(eos))
    with torch.inference_mode():
        output = teacher.generate(input_ids=ids, attention_mask=mask, generation_config=config)
    answers = []
    for row in output[:, width:].tolist():
        end = next((i + 1 for i, token in enumerate(row) if token in eos), len(row))
        answers.append(row[:end])
    return answers


def checked_record(path, root):
    value = read(path)
    for arm in ("control", "distilled"):
        item = value[arm]
        parent = Example(**item["example"])
        if parent.identity != item["example_sha256"]:
            raise ValueError("pilot parent record changed")
        target = (Path(root) / item["target_file"]).resolve()
        if not target.is_relative_to(Path(root).resolve()) or digest(target) != item["target_sha256"]:
            raise ValueError("pilot target file changed or escapes its dataset")
    return value


def prepare(run, plan, settings, policy):
    root = run.root
    cache = root / "prepared"
    cache.mkdir(exist_ok=True)
    if (cache / "manifest.json").exists():
        result = read(cache / "manifest.json")
        if result["plan"] != run.plan_ref:
            raise ValueError("prepared pilot plan changed")
        for item in result["pairs"]:
            checked_record(checked(item), root)
        return dict(prepared=reference(cache / "manifest.json"))
    tokenizer = load_tokenizer(settings["model"])
    vocab, eos = len(tokenizer), settings["model"]["eos_ids"]
    with (closing(BlockDataset(checked(plan["dataset"]), settings, run.meter.check)) as data,
          closing(TensorStore(checked(plan["targets"]), settings, data, TARGETS, run.meter.check)) as targets):
        codec, codec_receipt = load_codec(checked(plan["codec"]), settings, data, settings["device"], run.meter.check)
        teacher = load_original(settings["model"], settings["device"],
                                getattr(torch, settings["features"]["teacher_dtype"]), frozen=True)
        accepted, counts, generated, reviews = [], Counter(), {}, {}
        validator=implementation_hash()

        def review(key,parent,tokens):
            reason,details=screen_pair(parent,tokens,tokenizer,eos,vocab)
            value=dict(parent=key,input_sha256=parent.identity,tokens_sha256=canonical_hash(tokens),
                       validator=validator,rejection=reason,screening=details)
            path=cache/f"review-{validator[:12]}-{key}.json"
            if path.exists():
                if read(path) != value:
                    raise ValueError("committed screening review changed")
            else:
                run.save_json(path,value)
            value["receipt"]=reference(path)
            reviews[key]=value
            return reason,details
        for source in sorted(cache.glob("generation-*.json")):
            saved = read(source)
            if saved["plan"] != run.plan_ref:
                raise ValueError("pilot teacher generation plan changed")
            for row in saved["rows"]:
                if data.parent(row["parent"]).identity != row["input_sha256"]:
                    raise ValueError("pilot generated-answer input changed")
                if row["parent"] in generated and generated[row["parent"]] != row["tokens"]:
                    raise ValueError("conflicting committed teacher answers")
                generated[row["parent"]] = row["tokens"]
        for key,tokens in generated.items():
            review(key,data.parent(key),tokens)
        for key in plan["candidates"]:
            path = cache / f"pair-{key}.json"
            if path.exists():
                row = checked_record(path, root)
                if key not in reviews:
                    review(key,data.parent(key),row["distilled"]["example"]["answer_ids"])
                if reviews[key]["rejection"] is not None:
                    continue  # Preserve prior screening and targets, but exclude unsupported admissions.
                for arm in ("control","distilled"):
                    with (root/row[arm]["target_file"]).open("rb") as stream:
                        os.fsync(stream.fileno())
                accepted.append(reference(path))
                counts[row["domain"]] += 1
        if len(accepted) > policy.training_examples:
            raise ValueError("pilot preparation exceeded its immutable target")
        cursor=0
        while cursor < len(plan["candidates"]) and len(accepted) < policy.training_examples:
            cursor,batch=next_batch(data,plan["candidates"],cursor,policy.teacher_batch_size,counts,
                                   policy.domain_counts,cache,reviews)
            if not batch:
                continue
            maximum = policy.teacher_new_tokens
            fresh = [(key, p) for key, p in batch if key not in generated]
            run.meter.charge(source=sum(maximum * (len(p.prompt_ids) + maximum) for _, p in fresh),
                             answer=len(fresh) * maximum, canvas=len(fresh) * maximum,
                             steps=len(fresh) * maximum)
            run.event("teacher_batch", candidates=cursor, accepted=len(accepted), target=policy.training_examples)
            if fresh:
                answers = generate_batch(teacher, tokenizer, [p for _, p in fresh], policy, eos)
                rows = [dict(parent=key,input_sha256=parent.identity,tokens=tokens)
                        for (key,parent),tokens in zip(fresh,answers,strict=True)]
                batch_path = cache / ("generation-"+canonical_hash([r["parent"] for r in rows])+".json")
                run.save_json(batch_path,dict(plan=run.plan_ref,rows=rows))
                generated.update({row["parent"]:row["tokens"] for row in rows})
            for key, original in batch:
                previous_decision = cache / f"candidate-{key}.json"
                tokens = read(previous_decision)["tokens"] if previous_decision.exists() else generated[key]
                if len(tokens) > policy.teacher_new_tokens:
                    raise ValueError("teacher answer exceeded its declared generation bound")
                kind = domain(original)
                reason, details = review(key,original,tokens)
                if counts[kind] >= policy.domain_counts[kind]:
                    reason = "domain_quota_reached"
                decision_path = cache / f"candidate-{key}.json"
                if not decision_path.exists():
                    run.save_json(decision_path, dict(parent=key, input_sha256=original.identity,
                                  tokens=tokens, rejection=reason, screening=details,
                                  teacher_model=plan["teacher"], generation=plan["teacher_generation"]))
                if reason:
                    continue
                teacher_parent = replace(original, answer_ids=tokens, source_type=(
                    "software_fixture" if settings["model"].get("fixture") else "teacher_generated"),
                    provenance={**original.provenance, "reference_text":details["teacher_text"], "eos_ids":eos,
                                "authoritative_reference":False,"objective_rule":None,
                                "pilot_teacher":plan["teacher"], "pilot_screening":details["correctness_scope"]})
                pair = dict(parent=key, group_id=original.group_id, domain=kind,
                            original_record_sha256=original.identity, screening=details,
                            frozen_codec=plan["codec"], decision=reference(decision_path),
                            admission_review=reviews[key]["receipt"])
                with torch.no_grad():
                    for arm, parent in (("control", original), ("distilled", teacher_parent)):
                        run.meter.charge(source=len(parent.prompt_ids) + len(parent.answer_ids),
                                         answer=len(parent.answer_ids), canvas=len(parent.answer_ids), steps=1)
                        fine = targets.get(key, original).detach().cpu() if arm == "control" else codec.fine_codes(
                            prediction_states(teacher, parent.prompt_ids, parent.answer_ids).float()
                        ).detach().float().cpu()
                        if fine.requires_grad or not bool(fine.isfinite().all()):
                            raise ValueError("detached finite pilot targets required")
                        destination = cache / f"target-{key}-{arm}.pt"
                        run.meter.check_disk(fine.numel() * fine.element_size() + 65536)
                        if destination.exists():
                            # Preserve unpublished interrupted tensors too.
                            destination.rename(run.path / destination.name)
                        with account(run.meter, destination, fine.numel() * fine.element_size() + 65536):
                            with destination.open("xb") as stream:
                                torch.save(fine.contiguous(), stream)
                                stream.flush()
                                os.fsync(stream.fileno())
                        pair[arm] = dict(example=asdict(parent), example_sha256=parent.identity,
                                         target_file=str(destination.relative_to(root)), target_sha256=digest(destination),
                                         reused_original_targets=arm == "control")
                pair_path = cache / f"pair-{key}.json"
                run.save_json(pair_path, pair)
                accepted.append(reference(pair_path))
                counts[kind] += 1
                run.event("pair_prepared", parent=key, domain=kind, accepted=len(accepted), target=policy.training_examples)
        if len(accepted) != policy.training_examples or dict(counts) != policy.domain_counts:
            raise ValueError(f"matched pilot underfilled: {len(accepted)}/{policy.training_examples}, {dict(counts)}")
        ordered = sorted(accepted, key=lambda ref: plan["candidates"].index(read(checked(ref))["parent"]))
        lengths={arm:[len(read(checked(ref))[arm]["example"]["answer_ids"]) for ref in ordered]
                 for arm in ("control","distilled")}
        manifest = dict(schema="block8_two_arm_prepared_v1", plan=run.plan_ref, pairs=ordered,
                        domain_counts=dict(counts), dataset=plan["dataset"], codec=plan["codec"],
                        teacher_frozen=not any(p.requires_grad for p in teacher.parameters()),
                        codec_frozen=not any(p.requires_grad for p in codec.parameters()),
                        scales=codec_receipt["scales"], template_sha256=data.manifest["template_sha256"],
                        target_width=settings["architecture"]["latent_width"],
                        targets_coordinate_system="unchanged raw frozen codec encoder codes; FP32 storage",
                        screening_validator=validator,screening_reviews=[reviews[read(checked(ref))["parent"]]["receipt"]
                                                                       for ref in ordered],
                        answer_lengths={arm:dict(positions=sum(values),mean=statistics.mean(values),
                                                 median=statistics.median(values),maximum=max(values))
                                        for arm,values in lengths.items()},
                        test_data_used=False)
        for arm in ("control", "distilled"):
            run.save_json(cache / f"{arm}.json", dict(schema="block8_pilot_arm_data_v1", arm=arm,
                pairs=ordered, original_dataset=plan["dataset"], codec=plan["codec"],
                template_sha256=data.manifest["template_sha256"], dev_cases=plan["dev_cases"]))
        run.save_json(cache / "manifest.json", manifest)
        return dict(prepared=reference(cache / "manifest.json"))


class PilotData:
    def __init__(self, root, arm, base, original_targets):
        self.root, self.arm, self.base, self.original_targets = Path(root), arm, base, original_targets
        self.path = self.root / "prepared" / f"{arm}.json"
        self.manifest, self.sha256 = read(self.path), digest(self.path)
        self.rows = {}
        for ref in self.manifest["pairs"]:
            row = checked_record(checked(ref), self.root)
            self.rows[row["parent"]] = row[arm]
        self.ids = dict(train=list(self.rows), dev=[c["parent"] for c in self.manifest["dev_cases"]])
        if set(self.ids["train"]) & set(self.ids["dev"]):
            raise ValueError("pilot training and development overlap")

    def parent(self, key):
        return Example(**self.rows[key]["example"]) if key in self.rows else self.base.parent(key)

    def view(self, key, start):
        p = self.parent(key)
        if start % 8 or not 0 <= start < len(p.answer_ids):
            raise ValueError("invalid pilot block offset")
        return p.prompt_ids + p.answer_ids[:start], p.answer_ids[start:start + 8]

    def target(self, key, parent):
        if key not in self.rows:
            return self.original_targets.get(key, parent)
        row = self.rows[key]
        if row["example_sha256"] != parent.identity:
            raise ValueError("pilot target/answer identity differs")
        if digest(self.root / row["target_file"]) != row["target_sha256"]:
            raise ValueError("pilot target changed after admission")
        value = torch.load(self.root / row["target_file"], map_location="cpu", weights_only=True)
        if value.requires_grad or value.dtype != torch.float32 or tuple(value.shape) != (
            len(parent.answer_ids), self.base.manifest["architecture"]["latent_width"]
        ) or not bool(value.isfinite().all()):
            raise ValueError("pilot target length/precision differs")
        return value
