"""Unit tests for real PyTorch causal Transformer baselines (G1).

Automatically skipped in lightweight environments without ``torch`` installed;
runs live when PyTorch is available.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from prometheus.arc3_adapter import (
    Arc3AutoregressiveTransformer,
    Arc3Game,
    RestrictedArc3Env,
)
from prometheus.core.neural_transformer import HiddenLawAutoregressiveTransformer
from prometheus.lab.tier3_worlds import Tier3World


def test_arc3_causal_transformer_trains_and_runs_behind_blanket():
    train_games = [
        Arc3Game(seed=10 + i, family="ice_slide", permute_colors=False, permute_controls=False)
        for i in range(6)
    ]
    tf = Arc3AutoregressiveTransformer(d_model=32, n_heads=2, n_layers=1, context_len=8, seed=0)
    stats = tf.fit_on_games(train_games, epochs=4, batch_size=4)
    assert stats.n_params > 1000
    assert stats.train_transitions > 0

    eval_env = RestrictedArc3Env(Arc3Game(seed=99, family="ice_slide", max_steps=10))
    res = tf.play(eval_env, deterministic=True)
    assert res["steps"] <= 10
    assert res["forward_passes"] == res["steps"]


def test_hidden_law_causal_transformer_trains_and_predicts_14_laws():
    train_worlds = [Tier3World(seed=10 + i, budget=30, noise=0.10) for i in range(8)]
    tf = HiddenLawAutoregressiveTransformer(
        max_symbols=8, seq_len=16, d_model=32, n_heads=2, n_layers=1, seed=0
    )
    stats = tf.fit_on_worlds(train_worlds, epochs=4, batch_size=4)
    assert stats.n_params > 1000

    res = tf.evaluate_world(Tier3World(seed=50, budget=30, noise=0.10))
    assert 0.0 <= res["accuracy"] <= 1.0
    assert len(res["claims"]) == 14
