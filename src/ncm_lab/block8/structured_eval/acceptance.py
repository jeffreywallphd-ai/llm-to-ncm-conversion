"""Bind actual same-source validation receipts; never manufacture test results."""

from .runtime import checked, source_identity, write


def component(ref, kind, source):
    value = checked(ref)
    if (value.get("schema") != "ncm_structured_validation_component_v1"
            or value.get("kind") != kind or value.get("source") != source
            or value.get("status") != "completed" or value.get("exit_code") != 0):
        raise ValueError("successful same-source validation component required: " + kind)
    command = value.get("command", [])
    if kind == "full_pytest" and (len(command) != 3 or command[1:] != ["-m", "pytest"]):
        raise ValueError("full pytest must not be a filtered software subset")
    if kind == "ruff" and (len(command) != 3 or command[1:] != ["check", "."]):
        raise ValueError("adoption requires repository-wide Ruff")
    if kind == "tensor_integration" and value.get("actual_tensor_tests_executed") is not True:
        raise ValueError("fake responses/collection/skips do not prove tensor adapters")
    if not value.get("log"):
        raise ValueError("preserved test log reference required")
    checked(value["log"])
    return value


def validate(gate, source):
    if (gate.get("schema") != "ncm_structured_acceptance_v1" or gate.get("source") != source
            or gate.get("fixture_only") is not False
            or set(gate.get("components", {})) != {"full_pytest", "ruff", "tensor_integration"}):
        raise ValueError("same-source full-suite/tensor acceptance is required")
    for kind, ref in gate["components"].items():
        component(ref, kind, source)


def make(output, components):
    source = source_identity()
    gate = dict(schema="ncm_structured_acceptance_v1", source=source,
                fixture_only=False, components=components,
                scope="Software adoption gate only; no model-quality/8B resource claim")
    validate(gate, source)
    return write(output, gate)
