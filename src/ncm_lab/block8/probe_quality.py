"""Narrow frozen task checks; generated code runs only in an isolated namespace."""

import ast
import json
from pathlib import Path
import re
import resource
import signal
import subprocess

from ncm_lab.runtime.io import digest

CIPHER_TESTS = (
    ("please encrypt me.", 3, "right", "sohdvh hqfubsw ph."),
    ("please encrypt me.", 3, "left", "mibxpb bkzovmq jb."),
    ("xyz abc!", 3, "right", "abc def!"),
    ("abc xyz!", 3, "left", "xyz uvw!"),
    ("a z.", 0, "right", "a z."),
    ("a z.", 26, "left", "a z."),
    ("abc", 29, "right", "def"),
    ("", 3, "left", ""),
)
METHODS = {"index", "append", "join", "lower", "upper", "islower", "isupper", "isalpha", "find"}
BUILTINS = {"len", "range", "ord", "chr", "str", "enumerate", "zip", "abs", "int", "min", "max", "list"}


def admitted_function(text, function_name="caesar_cipher"):
    """Admit one bounded function, never demonstrations/top-level statements."""
    if len(text.encode()) > 32768:
        return None, "over_size"
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if not blocks:
        return None, "missing_closed_python_block"
    try:
        tree = ast.parse(blocks[0])
    except SyntaxError:
        return None, "syntax_error"
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function_name]
    if len(functions) != 1:
        return None, "missing_unique_function"
    function = functions[0]
    nodes = list(ast.walk(function))
    if len(nodes) > 2000 or function.decorator_list or function.returns or function.args.defaults or function.args.kw_defaults:
        return None, "unsupported_structure"
    if any(a.annotation for a in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)):
        return None, "unsupported_annotation"
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.AsyncFunctionDef, ast.Lambda,
                             ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith)):
            return None, "unsupported_statement"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return None, "forbidden_name"
        if isinstance(node, ast.Attribute) and node.attr not in METHODS:
            return None, "unsupported_attribute"
        if isinstance(node, ast.Call):
            if not ((isinstance(node.func, ast.Name) and node.func.id in BUILTINS)
                    or (isinstance(node.func, ast.Attribute) and node.func.attr in METHODS)):
                return None, "unsupported_call"
    return ast.unparse(ast.Module(body=[function], type_ignores=[])), "admitted"


def sandbox_identity():
    paths = {"bwrap": Path("/usr/bin/bwrap"), "python": Path("/usr/bin/python3").resolve()}
    return {k: dict(path=str(p), sha256=digest(p)) for k, p in paths.items()}


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (2, 3))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def isolated_function_check(text, identity, function_name, tests, charge=None):
    if (not function_name.isidentifier() or function_name.startswith("__") or not 1 <= len(tests) <= 16
            or len(json.dumps(tests)) > 8192):
        raise ValueError("bounded named-function test contract required")
    source, admission = admitted_function(text, function_name)
    if source is None:
        return dict(status=admission, passed=None, executed=False, tests=0)
    for ref in identity.values():
        if digest(ref["path"]) != ref["sha256"]:
            raise ValueError("frozen sandbox executable changed")
    if charge:
        charge(steps=1)
    # No host home, network, devices or environment. AST admission additionally
    # excludes import, introspection, file/process access and arbitrary calls.
    command = [identity["bwrap"]["path"], "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--proc", "/proc", "--dev", "/dev",
        "--tmpfs", "/tmp", "--chdir", "/tmp", identity["python"]["path"], "-I", "-S", "-c",
        "import json,sys,builtins\n"
        "v=json.load(sys.stdin); env={'__builtins__':{k:getattr(builtins,k) for k in v['builtins']}}\n"
        "exec(compile(v['source'],'<isolated-candidate>','exec'),env)\n"
        "results=[]\n"
        "for test in v['tests']:\n"
        " try:\n"
        "  actual=env[v['function_name']](*test['args'])\n"
        "  results.append(type(actual) is type(test['expected']) and actual==test['expected'])\n"
        " except BaseException:\n"
        "  results.append(False)\n"
        "print(json.dumps({'tests':len(results),'passed_tests':sum(results),'passed':all(results)}))\n"]
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             start_new_session=True, preexec_fn=_limits, env={})
    try:
        out, err = child.communicate(json.dumps(dict(source=source, builtins=sorted(BUILTINS),
            function_name=function_name, tests=tests)).encode(), timeout=6)
    except subprocess.TimeoutExpired:
        import os
        os.killpg(child.pid, signal.SIGKILL)
        child.communicate()
        return dict(status="resource_timeout", passed=False, executed=True, tests=len(tests))
    if len(out) > 16384 or len(err) > 16384:
        raise ValueError("bounded sandbox output exceeded")
    if child.returncode:
        if child.returncode in (-signal.SIGXCPU, -signal.SIGKILL):
            return dict(status="resource_exhausted", passed=False, executed=True, tests=len(tests))
        if err.startswith(b"Traceback"):
            return dict(status="candidate_error", passed=False, executed=True, tests=len(tests))
        # Infrastructure failure is unknown, never a fabricated algorithm failure.
        return dict(status="sandbox_failure", passed=None, executed=False, tests=0,
                    returncode=child.returncode, stderr=err.decode(errors="replace")[:1000])
    value = json.loads(out)
    if value.get("tests") != len(tests) or type(value.get("passed")) is not bool:
        raise ValueError("isolated test response contract differs")
    return dict(status="passed" if value["passed"] else "test_failed", executed=True, **value)


def cipher_check(text, identity, charge=None):
    return isolated_function_check(text, identity, "caesar_cipher",
        [dict(args=[m, o, d], expected=e) for m, o, d, e in CIPHER_TESTS], charge)


def check_answer(text, spec, sandbox, charge=None):
    if spec["kind"] == "cipher":
        return cipher_check(text, sandbox, charge)
    last = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")
    numbers = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", last)
    correct = ([float(n) for n in numbers] == spec["expected"] if spec["kind"] == "pair"
               else bool(numbers) and float(numbers[-1]) == spec["expected"][0])
    return dict(status="scored", final_answer_agreement=correct, last_line=last[:2000],
                numbers_only_format=bool(re.fullmatch(r"[\s\d,;.()\[\]$+-]+", text)))
