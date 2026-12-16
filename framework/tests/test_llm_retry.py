"""Designer LLM calls: retry with backoff; a lasting outage raises LLMUnavailable (the run stops)."""
import pytest

from advevolve.designer.llm import LLMUnavailable, complete_with_retry


class Flaky:
    def __init__(self, failures):
        self.failures, self.calls = failures, 0

    def complete(self, system, user):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("claude exited with 1")
        return "ok"


def test_retries_then_succeeds():
    waits = []
    out, retries = complete_with_retry(Flaky(3), "s", "u", max_wait=1000, first_delay=10, sleep=waits.append)
    assert out == "ok" and retries == 3 and waits == [10, 20, 40]


def test_lasting_outage_stops_the_run():
    waits = []
    with pytest.raises(LLMUnavailable):
        complete_with_retry(Flaky(10 ** 6), "s", "u", max_wait=100, first_delay=10, sleep=waits.append)
    assert sum(waits) <= 100
