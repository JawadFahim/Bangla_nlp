"""Where every artifact lives. Smoke runs get the same layout under ./smoke_output,
so a smoke result can never be mistaken for, or overwrite, a real one."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Paths:
    root: str = "."

    def _p(self, *parts: str) -> str:
        return os.path.normpath(os.path.join(self.root, *parts))

    @property
    def heldout_json(self) -> str: return self._p("configs", "heldout.json")
    @property
    def protocol_json(self) -> str: return self._p("configs", "protocol.json")
    @property
    def base10_dir(self) -> str: return self._p("checkpoints_base10")
    @property
    def base10_final(self) -> str: return self._p("checkpoints_base10", "final")
    @property
    def lm_corpus(self) -> str: return self._p("checkpoints_base10", "lm_corpus_base10.txt")
    @property
    def arpa(self) -> str: return self._p("checkpoints_base10", "5gram_base10.arpa")
    @property
    def lm_bin(self) -> str: return self._p("checkpoints_base10", "5gram_base10.bin")
    @property
    def audio_index(self) -> str: return self._p("cache", "audio", "index.csv")
    @property
    def features(self) -> str:
        # BANGLA_CACHE_DIR moves the feature cache out of a OneDrive-synced folder.
        override = os.environ.get("BANGLA_CACHE_DIR")
        return os.path.join(override, "features") if override and self.root == "." else self._p("cache", "features")
    @property
    def f0(self) -> str: return self._p("cache", "f0")
    @property
    def gate_json(self) -> str: return os.path.join(self.features, "reconstruction_gate.json")
    @property
    def pretrain_dir(self) -> str: return self._p("adapt", "base10_sdfilm")
    @property
    def runs(self) -> str: return self._p("adapt", "runs")
    @property
    def results(self) -> str: return self._p("results")
    @property
    def reports(self) -> str: return self._p("reports")
    @property
    def learning_curves(self) -> str: return self._p("results", "learning_curves.csv")
    @property
    def active_learning(self) -> str: return self._p("results", "active_learning.csv")
    @property
    def m0(self) -> str: return self._p("results", "m0_zeroshot.csv")


def get_paths(smoke: bool) -> Paths:
    return Paths("./smoke_output" if smoke else ".")
