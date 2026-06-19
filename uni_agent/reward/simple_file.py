"""Minimal deterministic reward for integration testing.

Works with a generic sandbox (no SWE-bench image needed): the task asks the
agent to write an expected value to a file; the reward reads that file back
from the sandbox via the (e2b-backed) runtime and scores 1.0 on match else 0.0.

Per-sample config (extra_info.tools_kwargs.reward):
    {"name": "simple_file", "metadata": {"check_path": "/tmp/answer.txt", "expected": "42"}}
"""

from uni_agent.async_logging import get_logger
from uni_agent.reward.base import AbstractRewardSpec
from uni_agent.reward.registry import register_reward_spec


@register_reward_spec("simple_file")
class SimpleFileRewardSpec(AbstractRewardSpec):
    def __init__(self, *, run_id: str, env, metadata: dict | None = None, eval_timeout: int = 60, **_):
        self.run_id = run_id
        self.env = env
        self.metadata = metadata or {}
        self.eval_timeout = eval_timeout
        self.logger = get_logger("reward_spec", run_id=run_id)

    async def compute_reward(self, interaction_result: dict, **kwargs) -> tuple:
        check_path = self.metadata.get("check_path", "/tmp/answer.txt")
        expected = str(self.metadata.get("expected", "42")).strip()
        got = None
        try:
            got = (await self.env.read_file(check_path)).strip()
        except Exception as e:  # noqa: BLE001
            self.logger.warning(f"simple_file reward: could not read {check_path}: {e}")
        score = 1.0 if got == expected else 0.0
        self.logger.info(f"simple_file reward={score} got={got!r} expected={expected!r}")
        return score, {"got": got, "expected": expected, "check_path": check_path}
