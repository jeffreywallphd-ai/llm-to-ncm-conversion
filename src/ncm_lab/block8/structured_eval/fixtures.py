"""Explicit non-model software fixtures; forbidden for real-data evidence."""

from .runtime import canonical, read


class ByteTokenizer:
    fixture = True
    eos_ids = [2]

    def prompt(self, text):
        return [1] + [b+10 for b in text.encode()]

    def answer(self, text):
        return [b+10 for b in text.encode()] + [2]

    def identity(self):
        return dict(kind="software_byte_fixture", eos_ids=[2], template_sha256="fixture",
                    vocab_sha256="fixture", non_thinking=True)


class FileBackend:
    fixture = True
    load_seconds = 0.0

    def __init__(self, profile, plan, budget, responses):
        if not plan["fixture"]:
            raise ValueError("software backend cannot evaluate a real plan")
        self.responses = responses
        self.fingerprint = canonical(["software_fixture", profile["name"]])
        self.profile = profile

    def generate(self, prompt_ids, cap):
        key = canonical(prompt_ids)
        response = self.responses[self.profile["id"]].get(key, "wrong")
        tokens = ByteTokenizer().answer(response)[:cap]
        eos = bool(tokens and tokens[-1] == 2)
        return dict(token_ids=tokens, stop_reason="eos" if eos else "output_token_cap",
                    eos_genuine=eos, censored=not eos, backbone_calls=0, blocks=0,
                    processed_input_positions=0, hierarchy_updates=0,
                    actual_first_layer_query_positions=0, elapsed_seconds=0.0,
                    peak_cuda_allocated_bytes=0, peak_cuda_reserved_bytes=0,
                    software_simulation=True)

    def decode(self, tokens):
        return bytes(t-10 for t in tokens if t >= 10).decode()

    def close(self):
        pass


def file_factory(path):
    value = read(path)
    if value.get("fixture") is not True:
        raise ValueError("marked software fixture response file required")
    return lambda profile, plan, budget: FileBackend(profile, plan, budget, value["responses"])
