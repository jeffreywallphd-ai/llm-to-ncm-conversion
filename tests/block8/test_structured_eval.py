"""Lightweight software contracts; no tensor/model imports or quality claims."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ncm_lab.block8.structured_eval import acceptance, acquisition, data, execution, planning, profiles, scoring
from ncm_lab.block8.structured_eval.defaults import budgets
from ncm_lab.block8.structured_eval.fixtures import ByteTokenizer, FileBackend
from ncm_lab.block8.structured_eval.preparation import prepare
from ncm_lab.block8.structured_eval.runtime import (
    BudgetStop, InferenceLease, Phase, WorkLease, canonical, checked, read, write,
)


class Counter:
    def __init__(self, cap=5000000):
        self.used, self.cap = {}, cap

    def charge(self, **amounts):
        for key, amount in amounts.items():
            self.used[key] = self.used.get(key, 0)+amount
            if self.used[key] > self.cap:
                raise BudgetStop("software finite cap")

    def check(self):
        pass


def config():
    return dict(schema="ncm_structured_workflow_config_v1", asset_root="/tmp",
        data=dict(seed=20261211, roots_per_split=dict(train=2, dev=2, test=4), candidate_limit=256,
                  concept_roots_per_split=dict(train=4, dev=2, test=4), heldout_concept_groups=4),
        evaluation=dict(commit_tokens=8, inference_policy=profiles.POLICY, min_generation_tokens=128,
                        max_generation_tokens=1024, answer_margin_tokens=32, max_context_tokens=2048,
                        bootstrap_resamples=30, seed=11, original_profile="original-causal"),
        budgets=budgets(), models=[], settings={})


def tasks():
    result = {}
    for group in range(16):
        for index in range(10):
            value = group*10+index
            queries = []
            for q in range(3):
                matrix = [[value % 10, value//10 % 10, value//100], [q, 7, 8]]
                queries.append(dict(input=matrix, output=matrix))
            result[f"corpus/G{group:02d}/T{index:02d}.json"] = dict(
                train=[dict(input=[[1]], output=[[1]])] * (5 if group == 14 and index == 6 else 1), test=queries)
    return result


def fixture_profiles(_config, _budget=None):
    values = []
    for name, kind, modes in (("original", "original", ("causal",)),
                              ("adapted", "adapted", ("native", "causal"))):
        for mode in modes:
            values.append(dict(name=name, kind=kind, mode=mode, id=name+"-"+mode,
                               commit_tokens=8 if mode == "native" else 1,
                               export=dict(schema="native_reference_v1", manifest="fixture", sha256="f"*64)))
    return values, []


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sudoku = data.sudoku(0, 14, Counter())
        cls.maze = data.maze(0, 14, Counter())
        cls.graph = data.graph(4, 14, Counter())

    def test_real_tokenizer_resolves_declared_asset_root_without_model_work(self):
        import os
        from types import ModuleType

        teacher = ModuleType("ncm_lab.teacher.model")
        observed = []
        def load(spec):
            observed.append((os.environ["NCM_REPO_ROOT"], spec))
            return object()
        teacher.load_tokenizer = load
        with tempfile.TemporaryDirectory() as temp:
            settings = write(Path(temp) / "settings.json", dict(model=dict(eos_ids=[2])))
            with patch.dict(sys.modules, {"ncm_lab.teacher.model": teacher}), patch.dict(os.environ), \
                    patch.object(profiles, "admit_cpu"):
                token = profiles.RealTokenizer(dict(asset_root="/declared/cached/assets", settings=settings))
                self.assertEqual(token.eos_ids, [2])
                self.assertEqual(observed, [("/declared/cached/assets", dict(eos_ids=[2]))])

    def test_sudoku_complete_missing_cell_and_eos(self):
        result = scoring.score(self.sudoku, self.sudoku["reference"], True)
        self.assertTrue(result["complete_correct"])
        self.assertEqual(result["unknown_cells"], 41)
        self.assertEqual(result["unknown_cells_correct"], 41)
        result = scoring.score(self.sudoku, self.sudoku["reference"], False)
        self.assertTrue(result["semantic_correct"])
        self.assertFalse(result["complete_correct"])

    def test_sudoku_corruption_shape_clues_and_bool(self):
        row = self.sudoku
        matrix = deepcopy(row["truth"]["solution"])
        r, c = next((r, c) for r in range(9) for c in range(9) if row["truth"]["puzzle"][r][c])
        matrix[r][c] = matrix[r][c] % 9+1
        result = scoring.score(row, json.dumps(matrix), True)
        self.assertIn("clue_changed", result["errors"])
        self.assertFalse(result["complete_correct"])
        matrix[0][0] = True
        self.assertFalse(scoring.score(row, json.dumps(matrix), True)["complete_correct"])
        self.assertFalse(scoring.score(row, "[[1,2],[3,4]]", True)["complete_correct"])
        self.assertFalse(scoring.score(row, "```json\n"+row["reference"]+"\n```", True)["complete_correct"])

    def test_exact_unique_solver_and_finite_exhaustion(self):
        self.assertEqual(len(data.sudoku_solutions(self.sudoku["truth"]["puzzle"], Counter())), 1)
        self.assertEqual(len(data.sudoku_solutions([[0]*9 for _ in range(9)], Counter())), 2)
        duplicate = deepcopy(self.sudoku["truth"]["solution"])
        duplicate[0][0] = duplicate[0][1]
        self.assertEqual(data.sudoku_solutions(duplicate, Counter()), [])
        with self.assertRaises(BudgetStop):
            data.sudoku_solutions([[0]*9 for _ in range(9)], Counter(1))

    def test_graph_bfs_and_distractor(self):
        row = self.graph
        self.assertTrue(scoring.score(row, row["reference"], True)["complete_correct"])
        wrong = next(n for n in row["truth"]["options"] if n != row["reference"])
        self.assertFalse(scoring.score(row, wrong, True)["complete_correct"])
        self.assertEqual(scoring.bfs(row["truth"]["edges"], row["truth"]["start"])[row["reference"]], 8)
        scoring.validate_truth(row)

    def test_maze_alternative_legal_path_and_illegal_action(self):
        row = self.maze
        self.assertTrue(scoring.score(row, row["reference"], True)["optimal"])
        first = row["reference"].split(",")[0]
        reverse = dict(N="S", S="N", E="W", W="E")[first]
        alternative = first+","+reverse+","+row["reference"]
        result = scoring.score(row, alternative, True)
        self.assertTrue(result["complete_correct"])
        self.assertFalse(result["optimal"])
        self.assertEqual(result["excess_actions"], 2)
        self.assertIn("illegal_move", scoring.score(row, "N", True)["errors"])
        self.assertFalse(scoring.score(row, "__import__('os')", True)["complete_correct"])

    def test_arc_exact_dimensions_cells_and_bool(self):
        row = dict(suite="conceptarc", truth=dict(output=[[1, 2]]))
        self.assertTrue(scoring.score(row, "[[1,2]]", True)["complete_correct"])
        self.assertIn("grid_dimensions", scoring.score(row, "[[1],[2]]", True)["errors"])
        self.assertIn("grid_cells", scoring.score(row, "[[2,1]]", True)["errors"])
        self.assertFalse(scoring.score(row, "[[true,2]]", True)["complete_correct"])

    def test_acquisition_hash_and_wrong_revision(self):
        value = b"small licensed software fixture"
        expected = dict(bytes=len(value), git_blob_sha1=hashlib.sha1(b"blob "+str(len(value)).encode()+b"\0"+value).hexdigest())
        self.assertEqual(acquisition.verify_blob(value, expected), hashlib.sha256(value).hexdigest())
        with self.assertRaises(ValueError):
            acquisition.verify_blob(value+b"!", expected)
        with self.assertRaises(ValueError):
            acquisition.validate_pin(dict(revision="wrong"))


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temp.name)
        cls.config = cls.base / "config.json"
        write(cls.config, config())
        cache = write(cls.base / "fixture-source.json", dict(fixture=True))
        cls.dataset = prepare(cls.config, cache, cls.base / "prepared", fixture_tasks=tasks())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def make_plan(self, name):
        source = checked(checked(self.dataset)["dataset"])["records"]
        keep = set()
        for split in ("train", "dev", "test"):
            roots = sorted({r["root_id"] for r in source if r["suite"] == "conceptarc" and r["split"] == split})
            if split == "test":
                for distribution in ("in_distribution", "transfer"):
                    keep.add(next(r["root_id"] for r in source if r["suite"] == "conceptarc"
                                  and r["split"] == split and r["distribution"] == distribution))
            else:
                keep.update(roots[:2])
        allowed = {r["prompt"] for r in source if r["root_id"] in keep}

        class ContextFixture(ByteTokenizer):
            def prompt(self, text):
                # Exercise real whole-root context admission while keeping this
                # non-model orchestration fixture small alongside active UMA use.
                if text.startswith("Infer the grid transformation") and text not in allowed:
                    return [1]*4096
                return super().prompt(text)

        return planning.plan(self.config, self.dataset, self.base / name, execute=True,
                             tokenizer_factory=lambda c: ContextFixture(),
                             profile_resolver=fixture_profiles, allow_fixture=True)

    def response_factory(self, plan_ref, *, fault=None):
        p = checked(plan_ref)
        encoded = checked(p["tokenization"])
        rows = checked(p["dataset"])["records"]
        responses = {profile["id"]: {canonical(encoded["records"][r["id"]]["prompt_ids"]): r["reference"]
                                   for r in rows if r["id"] in encoded["records"]}
                     for profile in p["profiles"]}
        calls = []

        class Backend(FileBackend):
            def generate(self, prompt_ids, cap):
                # This API has no row, label, answer IDs, mask or true length.
                calls.append((self.profile["id"], canonical(prompt_ids), cap))
                if fault and fault(len(calls)):
                    raise RuntimeError("injected software-only interruption")
                return super().generate(prompt_ids, cap)

        return lambda profile, plan, budget: Backend(profile, plan, budget, responses), calls

    def test_prepare_real_marked_fixture_and_group_separation(self):
        prepared = checked(self.dataset)
        self.assertTrue(prepared["fixture"])
        dataset = checked(prepared["dataset"])
        with self.assertRaises(ValueError):
            data.validate_dataset(dataset)
        data.validate_dataset(dataset, allow_fixture=True)
        roots = {}
        for row in dataset["records"]:
            roots.setdefault(row["root_id"], set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in roots.values()))
        train = checked(prepared["training"])["records"]
        self.assertTrue(all(r["split"] == "train" for r in train))
        self.assertEqual({r["suite"] for r in train}, {"sudoku", "graph", "maze", "conceptarc"})
        for row in dataset["records"]:
            if row["split"] != "test":
                self.assertEqual(row["distribution"], "in_distribution")
        for split in ("train", "dev", "test"):
            graphs = [r for r in dataset["records"] if r["suite"] == "graph" and r["split"] == split]
            self.assertEqual(sum(r["truth"]["options"].index(r["truth"]["target"]) for r in graphs), len(graphs)//2)
            strata = {}
            for row in graphs:
                strata.setdefault(row["difficulty"], []).append(row)
            for values in strata.values():
                count = sum(r["truth"]["options"].index(r["truth"]["target"]) for r in values)
                self.assertLessEqual(abs(count-len(values)/2), .5)

    def test_complete_execute_idempotent_resume_and_grouped_arc(self):
        ref = self.make_plan("complete-plan")
        factory, calls = self.response_factory(ref)
        result = execution.execute(ref, self.base / "complete", backend_factory=factory, allow_fixture=True)
        report = checked(result["report"])
        self.assertTrue(report["fixture"])
        self.assertFalse(report["language_noninferiority_established"])
        arc = report["summaries"]["adapted-native"]["suites"]["conceptarc"]
        self.assertEqual(arc["queries"], 3*arc["roots"])
        self.assertEqual(arc["complete_roots"], arc["roots"])
        count = len(calls)
        self.assertEqual(execution.execute(ref, self.base / "complete", backend_factory=factory,
                                           allow_fixture=True), result)
        self.assertEqual(len(calls), count)
        self.assertEqual(checked(result["owner"])["status"], "completed")

    def test_interrupted_case_resume_preserves_failed_consumption(self):
        ref = self.make_plan("resume-plan")
        factory, calls = self.response_factory(ref, fault=lambda n: n == 2)
        output = self.base / "resume"
        with self.assertRaises(RuntimeError):
            execution.execute(ref, output, backend_factory=factory, allow_fixture=True)
        failed = read(output / "ledgers/evaluate/attempt-01.json")
        self.assertEqual(failed["status"], "failed")
        factory2, resumed_calls = self.response_factory(ref)
        result = execution.execute(ref, output, backend_factory=factory2, allow_fixture=True)
        report = checked(result["report"])
        self.assertEqual(len(resumed_calls)+1, len(report["cases"]))
        second = read(output / "ledgers/evaluate/attempt-02.json")
        self.assertEqual(second["prior_used"], failed["used"])
        self.assertEqual(len(calls), 2)

    def test_completed_case_corruption_rejected_without_model_load(self):
        ref = self.make_plan("corrupt-plan")
        factory, _ = self.response_factory(ref)
        output = self.base / "corrupt"
        result = execution.execute(ref, output, backend_factory=factory, allow_fixture=True)
        case = Path(checked(result["report"])["cases"][0]["manifest"])
        case.write_text("corrupt software fixture\n")
        with self.assertRaises(ValueError):
            execution.execute(ref, output, backend_factory=lambda *a: self.fail("model loaded"), allow_fixture=True)

    def test_shared_body_profile_root_fingerprint_and_cap_guards(self):
        ref = self.make_plan("body-plan")
        factory, _ = self.response_factory(ref)
        result = execution.execute(ref, self.base / "body", backend_factory=factory, allow_fixture=True)
        report = checked(result["report"])
        saved = checked(report["cases"][0])
        p = checked(ref)
        row = next(r for r in checked(p["dataset"])["records"] if r["id"] == saved["body"]["record_id"])
        profile = next(v for v in p["profiles"] if v["id"] == saved["body"]["profile"])
        cap = checked(p["tokenization"])["suite_generation_caps"][row["suite"]]
        for field, bad in (("profile", "other"), ("root_id", "other")):
            body = deepcopy(saved["body"])
            body[field] = bad
            with self.assertRaises(ValueError):
                execution.validate_body(body, row, profile, p, cap, True)
        with self.assertRaises(ValueError):
            execution.validate_body(saved["body"], row, profile, p, cap, True, "f"*64)
        with self.assertRaises(ValueError):
            execution.validate_body(saved["body"], row, profile, p, 1, True)
        # Real-policy validation is tested with metadata fixtures, not a model
        # claim. Actual tensor dispatch is a separate explicitly deferred gate.
        neural = deepcopy(saved["body"])
        neural["fixture"] = False
        real_profile = dict(profile, mode="native", architecture=dict(canvas=8, resolutions=[4]*32))
        gen = neural["generation"]
        count = (len(gen["token_ids"])+7)//8
        gen.update(software_simulation=False, tensor_fixture=False, generation_policy=profiles.POLICY,
                   cache_used=False, verification_or_repair=False, blocks=count, backbone_calls=count,
                   physical_canvas=8, commit_tokens=8, architecture=real_profile["architecture"],
                   hierarchy_updates=32*count)
        execution.validate_body(neural, row, real_profile, p, cap, False)
        for field, wrong in (("generation_policy", "other"), ("physical_canvas", 16),
                             ("hierarchy_updates", 31)):
            changed = deepcopy(neural)
            changed["generation"][field] = wrong
            with self.assertRaises(ValueError):
                execution.validate_body(changed, row, real_profile, p, cap, False)

    def test_completed_report_recounts_even_if_hash_references_updated(self):
        ref = self.make_plan("report-corrupt-plan")
        factory, _ = self.response_factory(ref)
        output = self.base / "report-corrupt"
        result = execution.execute(ref, output, backend_factory=factory, allow_fixture=True)
        report_path = Path(result["report"]["manifest"])
        report = read(report_path)
        report["summaries"]["original-causal"]["suites"]["sudoku"]["complete_roots"] += 1
        changed_ref = write(report_path, report, immutable=False)
        # Even internally consistent wrapper/owner hashes must not substitute
        # for recounting the underlying immutable, correctly scored cases.
        owner_path = Path(result["owner"]["manifest"])
        owner = read(owner_path)
        owner["result"] = changed_ref
        owner_ref = write(owner_path, owner, immutable=False)
        write(output / "completed.json", dict(result, report=changed_ref, owner=owner_ref), immutable=False)
        with self.assertRaisesRegex(ValueError, "recount"):
            execution.execute(ref, output, backend_factory=lambda *a: self.fail("model loaded"), allow_fixture=True)

    def test_report_publication_interruption_resumes_without_model_calls(self):
        ref = self.make_plan("publication-plan")
        factory, calls = self.response_factory(ref)
        output = self.base / "publication"
        original = execution.write

        def fail_completion(path, value, **kwargs):
            if Path(path).name == "completed.json":
                raise RuntimeError("software publication interruption")
            return original(path, value, **kwargs)

        with patch.object(execution, "write", side_effect=fail_completion):
            with self.assertRaises(RuntimeError):
                execution.execute(ref, output, backend_factory=factory, allow_fixture=True)
        self.assertTrue((output / "publication-failures/attempt-01.json").exists())
        first_calls = len(calls)
        execution.execute(ref, output, backend_factory=factory, allow_fixture=True)
        self.assertEqual(len(calls), first_calls)

    def test_actual_lengths_common_suite_caps_and_whole_root_exclusion(self):
        ref = self.make_plan("token-plan")
        p = checked(ref)
        tokens = checked(p["tokenization"])
        rows = checked(p["dataset"])["records"]
        sudoku = next(r for r in rows if r["suite"] == "sudoku")
        self.assertGreater(len(tokens["records"][sudoku["id"]]["reference_ids"]), 128)
        self.assertGreater(tokens["suite_generation_caps"]["sudoku"], 128)
        arc = next(r for r in rows if r["suite"] == "conceptarc")
        changed = deepcopy(checked(p["dataset"]))
        next(r for r in changed["records"] if r["id"] == arc["id"])["prompt"] = "x"*10000
        admitted = planning.tokenize(changed, ByteTokenizer(), p["policy"], Counter(10000000))
        removed = {r["id"] for r in changed["records"] if r["root_id"] == arc["root_id"]}
        self.assertFalse(removed.intersection(admitted["admitted_ids"]))
        self.assertEqual(len(removed), 3)

    def test_pending_models_do_not_tokenize_or_load(self):
        def unavailable(*args):
            return [], [dict(model="required_endpoint", reason="not completed")]
        result = planning.plan(self.config, self.dataset, self.base / "pending", execute=True,
            tokenizer_factory=lambda c: self.fail("tokenizer loaded before readiness"),
            profile_resolver=unavailable, allow_fixture=True)
        self.assertEqual(result["status"], "pending")
        self.assertFalse((self.base / "pending/plan.json").exists())

    def test_no_fixture_as_real_or_real_run_without_acceptance(self):
        ref = self.make_plan("scope-plan")
        with self.assertRaises(ValueError):
            execution.execute(ref, self.base / "scope", backend_factory=lambda *a: self.fail("model loaded"))
        p = checked(ref)
        p["fixture"] = False
        p["identity"] = canonical({k: v for k, v in p.items() if k != "identity"})
        modified = write(self.base / "real-shaped-plan.json", p)
        with self.assertRaisesRegex(ValueError, "acceptance"):
            execution.execute(modified, self.base / "no-acceptance", backend_factory=lambda *a: self.fail("model loaded"))

    def test_source_change_and_unsupported_geometry_rejected(self):
        ref = self.make_plan("source-plan")
        with patch.object(execution, "source_identity", return_value={"changed": "source"}):
            with self.assertRaises(ValueError):
                execution.execute(ref, self.base / "changed", allow_fixture=True)
        changed = config()
        changed["evaluation"]["commit_tokens"] = 16
        from ncm_lab.block8.structured_eval.preparation import validate_config
        with self.assertRaises(ValueError):
            validate_config(changed)

    def test_plan_only_cli_has_no_network_or_tensor_imports(self):
        script = Path(__file__).resolve().parents[2] / "scripts/run_block8_structured_eval.py"
        # Pytest's surrounding tensor fixtures legitimately import torch. Test
        # the actual CLI interpreter, including a refusal of attempted imports.
        code = r'''
import runpy, socket, sys
class RefuseTensorImports:
    def find_spec(self, name, *args):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("planning attempted a tensor import")
def no_network(*args, **kwargs):
    raise AssertionError("planning attempted network access")
sys.meta_path.insert(0, RefuseTensorImports())
socket.create_connection = no_network
socket.socket.connect = no_network
socket.socket.connect_ex = no_network
script, output = sys.argv[1:]
sys.argv = [script, "prepare", "--output", output]
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as exc:
    if exc.code not in (0, None):
        raise
assert "torch" not in sys.modules
'''
        result = subprocess.run([sys.executable, "-c", code, str(script), str(self.base / "never")],
                                check=True, capture_output=True, text=True, timeout=15)
        self.assertFalse(json.loads(result.stdout)["model_work_started"])
        self.assertFalse((self.base / "never").exists())


class BudgetContracts(unittest.TestCase):
    def test_inference_precharge_and_actual_work_refusal(self):
        budget = Counter()
        lease = InferenceLease(budget, 3, 16, 8)
        self.assertEqual(budget.used["model_calls"], 2)
        self.assertEqual(budget.used["source_positions"], 30)
        lease.charge(source=11, answer=8, canvas=8, steps=1)
        lease.charge(source=19, answer=8, canvas=8, steps=1)
        with self.assertRaises(BudgetStop):
            lease.charge(source=1, steps=1)

    def test_filtered_or_skipped_validation_cannot_admit_real_models(self):
        with tempfile.TemporaryDirectory() as temp:
            source = dict(software_fixture="not_real_acceptance")
            log = write(Path(temp) / "log.json", dict(fixture=True))
            filtered = write(Path(temp) / "filtered.json", dict(
                schema="ncm_structured_validation_component_v1", kind="full_pytest", source=source,
                status="completed", exit_code=0, command=["python", "-m", "pytest", "-k", "subset"], log=log))
            with self.assertRaises(ValueError):
                acceptance.component(filtered, "full_pytest", source)
            skipped = write(Path(temp) / "skipped.json", dict(
                schema="ncm_structured_validation_component_v1", kind="tensor_integration", source=source,
                status="completed", exit_code=0, command=["pytest"], actual_tensor_tests_executed=False, log=log))
            with self.assertRaises(ValueError):
                acceptance.component(skipped, "tensor_integration", source)

    def test_failure_carry_and_lease_reservation(self):
        with tempfile.TemporaryDirectory() as temp:
            limits = budgets()["prepare"]
            limits["per_attempt"]["cases"] = limits["aggregate"]["cases"] = 1
            with self.assertRaises(BudgetStop):
                with Phase(temp, "test", "same", limits).open() as p:
                    work = WorkLease(p)
                    work.charge(solver_nodes=1)
                    self.assertEqual(p.used["solver_nodes"], 256)
                    p.charge(cases=1)
                    p.charge(cases=1)
            first = read(Path(temp) / "ledgers/test/attempt-01.json")
            self.assertEqual(first["status"], "failed")
            with self.assertRaises(BudgetStop):
                with Phase(temp, "test", "same", limits).open() as p:
                    p.charge(cases=1)
            second = read(Path(temp) / "ledgers/test/attempt-02.json")
            self.assertEqual(second["prior_used"], first["used"])
            with self.assertRaises(BudgetStop):
                with Phase(temp, "test", "same", limits).open():
                    self.fail("extra attempt admitted")

    def test_phase_identity_and_immutable_json(self):
        with tempfile.TemporaryDirectory() as temp:
            limits = budgets()["prepare"]
            with Phase(temp, "test", "a", limits).open():
                pass
            with self.assertRaises(ValueError):
                with Phase(temp, "test", "b", limits).open():
                    self.fail("identity changed")
            path = Path(temp) / "immutable.json"
            write(path, dict(a=1))
            with self.assertRaises(ValueError):
                write(path, dict(a=2))

    def test_replacement_phase_carries_failed_allowance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            limits = budgets()["prepare"]
            with self.assertRaisesRegex(ValueError, "old implementation"):
                with Phase(root / "old", "prepare", "before", limits).open() as phase:
                    phase.charge(solver_nodes=123)
                    raise ValueError("old implementation")
            old = write(root / "carry.json", read(root / "old/ledgers/prepare/attempt-01.json"))
            with Phase(root / "new", "prepare", "after", limits, carry_receipts=[old]).open() as phase:
                self.assertEqual(phase.prior["solver_nodes"], 123)
                self.assertEqual(phase.record["prior_attempts"], 1)
                self.assertEqual(phase.path.name, "attempt-02.json")
            with self.assertRaises(BudgetStop):
                with Phase(root / "new", "prepare", "after", limits, carry_receipts=[old]).open():
                    self.fail("replacement bought extra attempt")


if __name__ == "__main__":
    unittest.main()
