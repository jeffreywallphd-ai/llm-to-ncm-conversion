"""Exact selected tensors for recovery against a separately verified frozen base."""

from ncm_lab.runtime.io import canonical_hash


def layout_fingerprint(model):
    """Bind names, dtypes, shapes, and shared tensor identities."""
    fields = []
    for kind, entries in (("parameter", model.named_parameters(remove_duplicate=False)),
                          ("buffer", model.named_buffers(remove_duplicate=False))):
        representatives = {}
        for name, tensor in entries:
            owner = representatives.setdefault(id(tensor), name)
            fields.append((kind, name, owner, list(tensor.shape), str(tensor.dtype), tensor.requires_grad))
    return canonical_hash(fields)


def select_payload(payload, model, optimizer, fingerprints):
    selected = {name: payload["model"][name] for name in optimizer.parameters}
    if any(selected[name] is not param for name, param in optimizer.parameters.items()):
        raise ValueError("optimizer tensors do not match the full model state")
    return dict(payload, model=selected, buffers=dict(model.named_buffers()), fingerprints=fingerprints)


def restore_selected(reader, model, optimizer):
    """Verify the complete selected layout before streaming any live tensors."""
    tasks = []
    for field, destinations in (("model", optimizer.parameters), ("buffers", dict(model.named_buffers()))):
        entries = reader.field(field)["items"]
        nodes = {reader.materialize(key): value for key, value in entries}
        if len(nodes) != len(entries) or list(nodes) != list(destinations):
            raise ValueError("selected recovery tensor coverage or order differs")
        for name, tensor in destinations.items():
            node = nodes[name]
            if (node["shape"] != list(tensor.shape) or node["dtype"] != str(tensor.dtype).removeprefix("torch.")
                    or not tensor.is_contiguous()):
                raise ValueError("selected recovery tensor shape or dtype differs")
            tasks.append((node, tensor))
    for node, tensor in tasks:
        reader.copy_tensor(node, tensor)
