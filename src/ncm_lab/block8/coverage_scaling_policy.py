"""Finite controls for the separate fourfold unique-problem coverage pilot."""

from dataclasses import asdict, dataclass

from ncm_lab.block8.config import Training


@dataclass(frozen=True)
class Policy:
    steps: int = 1000
    replay_per_family: int = 16
    train_per_family: int = 64
    dev_per_family: int = 32
    confirm_per_family: int = 32
    retention_per_family: int = 8
    evaluation_interval: int = 250
    checkpoint_interval: int = 100
    generation_cap: int = 128
    max_prompt_tokens: int = 256
    bootstrap_resamples: int = 5000
    seed: int = 20261210
    shard_bytes: int = 67108864
    max_attempts: int = 2
    max_stall_seconds: int = 14400

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in asdict(self).values()):
            raise ValueError('positive finite coverage scaling policy required')
        caps = dict(steps=1000, replay_per_family=16, train_per_family=64,
            dev_per_family=32, confirm_per_family=32, retention_per_family=8,
            evaluation_interval=1000, checkpoint_interval=1000, generation_cap=128,
            max_prompt_tokens=256, bootstrap_resamples=5000, max_attempts=2,
            max_stall_seconds=14400, shard_bytes=67108864)
        if (any(getattr(self, key) > cap for key, cap in caps.items())
                or self.train_per_family != 4 * self.replay_per_family
                or self.generation_cap % 8 or self.shard_bytes < 1024):
            raise ValueError('coverage scaling policy exceeds reviewed bounds')

    def optimization(self):
        return Training(steps=self.steps, accumulation=8, learning_rate=2e-6,
            new_learning_rate=2e-5, warmup_steps=min(20, self.steps-1),
            checkpoint_interval=self.checkpoint_interval,
            validation_interval=self.evaluation_interval, shard_bytes=self.shard_bytes)
