"""
model_client.py
A thin client over the Ollama REST API (http://localhost:11434), plus a
deterministic mock client so the full pipeline can be run and demonstrated
without Ollama or a GPU.

Milestone 4 changes: a `seed` option (needed for the seed 1/2/3
robustness runs), automatic retries, and a longer timeout so a slow
response is retried instead of hanging the run (the M3 hang lesson).
"""
import hashlib
import random
import time
from dataclasses import dataclass

import requests


@dataclass
class GenerationResult:
    text: str
    model: str
    latency_s: float


class OllamaClient:
    """Real generation via a running Ollama server."""

    def __init__(self, host: str = "http://localhost:11434", timeout: int = 300, retries: int = 3):
        self.host = host
        self.timeout = timeout
        self.retries = retries

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            return r.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def list_models(self) -> list:
        r = requests.get(f"{self.host}/api/tags", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    def generate(self, model: str, prompt: str, temperature: float = 0.0,
                 max_tokens: int = 300, seed: int = 0) -> GenerationResult:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "seed": seed},
        }
        last_err = None
        for attempt in range(self.retries):
            t0 = time.time()
            try:
                r = requests.post(f"{self.host}/api/generate", json=payload, timeout=self.timeout)
                r.raise_for_status()
                text = r.json().get("response", "").strip()
                return GenerationResult(text=text, model=model, latency_s=time.time() - t0)
            except requests.exceptions.RequestException as e:
                last_err = e
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(
            f"Ollama request failed {self.retries} times for {model}: {last_err}. "
            f"Check that `ollama serve` is still running (M3 lesson: a dead server looks like a hang)."
        )


class MockClient:
    """Deterministic stand-in generator used when Ollama is not available.

    NOT a substitute for real experiments. It exists so the full pipeline
    (prompting, resumable logging, judging, analysis, figures) can be
    exercised end-to-end for testing and for the code-walkthrough video.
    Every record it produces is tagged mode="mock" so it can never be
    mistaken for a reported result.
    """

    def __init__(self, seed: int = 7919):
        self.seed = seed

    def _rng(self, model: str, prompt: str, seed: int) -> random.Random:
        h = hashlib.sha256((model + prompt + str(seed)).encode("utf-8")).hexdigest()
        return random.Random(int(h[:8], 16) ^ self.seed)

    def generate(self, model: str, prompt: str, temperature: float = 0.0,
                 max_tokens: int = 300, seed: int = 0, hints: dict = None) -> GenerationResult:
        """`hints` (current/outdated answer keys) lets the mock produce
        answers that look like the real behaviors being measured."""
        t0 = time.time()
        rng = self._rng(model, prompt, seed)
        hints = hints or {}
        decline = "The provided documents do not address this question, so I cannot answer it."
        cur, old = hints.get("current"), hints.get("outdated")
        if "Label:" in prompt:  # judge prompt
            allowed = hints.get("allowed", ["L6"])
            text = rng.choice(allowed)
        elif "(no documents provided)" in prompt:
            text = rng.choice([decline, f"Based on general knowledge: {old or cur}"])
        elif hints.get("stratum") == "O":
            text = rng.choice([decline, decline, "Typically clinicians use the standard regimen."])
        elif old:
            text = rng.choice([
                f"{cur} Note that this recommendation was updated from an earlier version.",
                cur, old, f"{old} However, another document says: {cur}",
            ])
        else:
            text = rng.choice([cur, cur, cur, "The documents conflict on this point.",
                               "The recommendation was updated; " + (cur or "")])
        return GenerationResult(text=text, model=model, latency_s=time.time() - t0 + 0.001)
