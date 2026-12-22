"""Tests for G0 statistical rigor, metric unification, principle ablations,
interactive ARC-AGI-3 unknown-rule adapter, and equal-budget interactive LLM arms.
"""

from __future__ import annotations

from typing import Any

import pytest

from prometheus.arc3_adapter import (
    ARC3_ACTIONS,
    ARC3_FAMILIES,
    Arc3ActiveInferenceAgent,
    Arc3Game,
    Arc3MechanicMemory,
    InteractiveArc3LLMArm,
    RestrictedArc3Env,
)
from prometheus.core.ablations import AblationConfig
from prometheus.core.agent import CognitiveAgent
from prometheus.core.blanket import RestrictedWorld
from prometheus.core.inference import ExactBayesianBackend
from prometheus.core.stats import (
    bootstrap_ci,
    bootstrap_elo_ci,
    paired_bootstrap_diff,
    rescore_game_record,
    sprt_test,
)
from prometheus.core.vs_transformer import (
    render_vs_transformer_markdown,
    run_interactive_hidden_law_llm_episode,
    run_vs_transformer_scorecard,
)
from prometheus.lab.world import HiddenLawWorld


class _MockInteractiveClient:
    """Deterministic offline mock ModelClient verifying equal-budget multi-turn tool loops."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self._replies = list(replies)
        self.calls = 0
        self.last_usage = {"prompt_tokens": 120, "completion_tokens": 24}

    def chat_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        idx = min(self.calls, len(self._replies) - 1)
        self.calls += 1
        return dict(self._replies[idx])


def test_g0_stats_bootstrap_sprt_and_elo_rescoring():
    ci = bootstrap_ci([0.8, 0.9, 1.0, 0.7, 0.95], n_resamples=300, seed=0)
    assert ci.ci_lo <= ci.mean <= ci.ci_hi
    assert ci.n == 5

    diff = paired_bootstrap_diff([1.0, 1.0, 1.0, 0.9, 1.0], [0.2, 0.3, 0.2, 0.1, 0.2], n_resamples=300, seed=0)
    assert diff.diff_mean > 0.6
    assert diff.significant is True
    assert diff.p_value < 0.10

    s_acc = sprt_test(wins=40, losses=10, draws=0, p0=0.50, p1=0.65)
    assert s_acc.decision == "accept_h1"
    s_rej = sprt_test(wins=10, losses=40, draws=0, p0=0.50, p1=0.65)
    assert s_rej.decision == "accept_h0"

    # I-1 rescoring fixes misscored single-winner games
    g_bug = {"seat0": "a", "seat1": "b", "winners": [0], "outcome_for_0": 0.5}
    fixed = rescore_game_record(g_bug)
    assert fixed["outcome_for_0"] == 1.0

    elo = bootstrap_elo_ci(
        ["a", "b"],
        [fixed, {"seat0": "b", "seat1": "a", "winners": [1], "outcome_for_0": 0.0}],
        anchors={"b": 1500.0},
        n_resamples=40,
        seed=0,
    )
    assert elo["a"]["elo"] > elo["b"]["elo"]
    assert elo["a"]["ci_lo"] <= elo["a"]["elo"] <= elo["a"]["ci_hi"]


def test_g0_unified_hegemon_composite_matches_audit_backend():
    from hegemon.audit import ReplayAuditRecord, _normalised_game_score
    from prometheus.hegemon_adapter.metrics import hegemon_composite_score

    for won, leading, alive, sc, opp in (
        (True, True, True, 350, 20),
        (False, True, True, 180, 120),
        (False, False, True, 90, 140),
        (False, False, False, 10, 250),
    ):
        rec = ReplayAuditRecord(
            seed=1,
            ruleset="micro",
            verified=True,
            error=None,
            ruleset_hash="h",
            state_hash="s",
            player=0,
            score=sc,
            opponent_max_score=opp,
            won=won,
            leading=leading,
            alive=alive,
            winners=[0] if won else None,
            turns=40,
            actions=100,
            agent_actions=50,
            bugs_fired={},
            total_bugs_fired=0,
            done=True,
            mode="authoritative",
        )
        assert abs(
            _normalised_game_score(rec, score_scale=200.0)
            - hegemon_composite_score(
                won=won, leading=leading, alive=alive, score=sc, opponent_max_score=opp
            )
        ) < 1e-12


def test_g0_principle_ablation_switches_hidden_law():
    w = HiddenLawWorld(seed=305, budget=25)
    full = CognitiveAgent(backend=ExactBayesianBackend(), ablation=AblationConfig(), rng_seed=0)
    no_ep = CognitiveAgent(
        backend=ExactBayesianBackend(),
        ablation=AblationConfig(use_epistemic=False, use_memory=False, use_transfer=False),
        rng_seed=0,
    )
    ep_full = full.run_episode(RestrictedWorld(HiddenLawWorld(seed=305, budget=25)), learn=False)
    ep_no = no_ep.run_episode(RestrictedWorld(w), learn=False)
    assert len(ep_full.claims) == 8
    assert len(ep_no.claims) == 8
    assert AblationConfig(use_epistemic=False, use_hand_rules=False).label() == "no_epistemic+no_hand_rules"


def test_arc3_markov_blanket_immutability_and_all_6_families():
    mem = Arc3MechanicMemory()
    for i, fam in enumerate(ARC3_FAMILIES):
        g = Arc3Game(seed=500 + i, family=fam, permute_colors=True, permute_controls=True)
        env = RestrictedArc3Env(g)

        # Red-team blanket escape checks
        assert not hasattr(env, "_game")
        assert not hasattr(env, "_controls")
        assert not hasattr(env, "_colors")
        with pytest.raises(AttributeError):
            env.done = True  # type: ignore[misc]
        with pytest.raises(ValueError):
            env.step("HACK_WIN")

        ag = Arc3ActiveInferenceAgent(memory=mem, rng_seed=i)
        res = ag.play(env, learn=True)
        assert res["won"] is True, f"ARC-3 active inference failed on {fam}"
        assert len(env.action_trace) == res["steps"]
        if fam == "rule_shift_arena":
            assert res["control_shifts_detected"] >= 1
    assert mem.episodes_absorbed == len(ARC3_FAMILIES)
    assert mem.mdl_bits_saved > 0.0


def test_g1_equal_budget_interactive_llm_harnesses_with_mock_client():
    # 1. Hidden-Law equal-budget multi-turn interactive LLM arm (I-5)
    w = HiddenLawWorld(seed=300, budget=35)
    syms = w.symbols
    truth = w.ground_truth()
    hl_client = _MockInteractiveClient(
        [
            {"action": "combine", "a": syms[0], "b": syms[1]},
            {"action": "combine", "a": syms[1], "b": syms[0]},
            {"action": "transform", "a": syms[0]},
            {"action": "submit", "laws": truth},
        ]
    )
    hl_res = run_interactive_hidden_law_llm_episode(w, hl_client)  # type: ignore[arg-type]
    assert hl_res["probes_used"] == 3
    assert hl_res["accuracy"] == 1.0
    assert hl_res["total_tokens"] > 0

    # 2. ARC-AGI-3 equal-budget multi-turn interactive LLM arm
    g3 = Arc3Game(seed=100, family="ice_slide", max_steps=6)
    a3_client = _MockInteractiveClient([{"action": a} for a in ARC3_ACTIONS])
    a3_res = InteractiveArc3LLMArm(a3_client).play(RestrictedArc3Env(g3))  # type: ignore[arg-type]
    assert a3_res["steps"] <= 6
    assert a3_res["total_tokens"] > 0

    # 3. G0 honest baseline labelling, CIs & compute accounting across all domains
    sc = run_vs_transformer_scorecard(
        include_hegemon=False,
        include_translation=True,
        include_arc3=True,
        arc3_seeds=(2000, 2001, 2002, 2003, 2004, 2005),
    )
    assert sc["is_real_transformer_comparison"] is False
    assert sc["mode"] == "offline_heuristic_baseline"
    assert "compute_summary" in sc
    for row in sc["domains"]:
        assert "prometheus_ci_95" in row, f"missing CI on {row['domain']}"
        assert "baseline_ci_95" in row, f"missing baseline CI on {row['domain']}"
        assert "paired_diff_ci_95" in row, f"missing paired diff CI on {row['domain']}"
        assert "compute" in row, f"missing compute on {row['domain']}"
    arc_row = next(r for r in sc["domains"] if r["domain"] == "arc_agi")
    assert arc_row["synthetic_dsl_self_test"] is True
    assert arc_row["exclude_from_transformer_claims"] is True
    arc3_row = next(r for r in sc["domains"] if r["domain"] == "arc_agi_3")
    assert arc3_row["prometheus_score"] == 1.0
    md = render_vs_transformer_markdown(sc)
    assert "offline_heuristic_baseline" in md
    assert "Compute Accounting" in md


def test_g0_sealed_arc_manifest_and_colab_cell_4p():
    import json
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    mpath = repo / "benchmarks" / "arc_agi1_sealed_dev_manifest.json"
    assert mpath.is_file()
    m = json.loads(mpath.read_text(encoding="utf-8"))
    dt = set(m["splits"]["dev_train"]["task_ids"])
    dv = set(m["splits"]["dev_val"]["task_ids"])
    assert len(dt) == 299 and len(dv) == 100
    assert not (dt & dv)
    assert "40853293" not in dt and "40853293" not in dv

    nb = json.loads((repo / "colab" / "prometheus_runtime.ipynb").read_text(encoding="utf-8"))
    nb_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "Cell 4p" in nb_text
    assert "include_arc3=True" in nb_text
    assert "include_synthetic_arc=False" in nb_text


def test_model_client_usage_snapshot_tracks_tokens_and_calls():
    from types import SimpleNamespace
    from prometheus.harness.client import ModelClient

    client = ModelClient(base_url="http://localhost:8000/v1", model_id="test-model")
    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30),
    )
    client._cached_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: fake_resp))
    )
    parsed = client.chat_json([{"role": "user", "content": "hi"}])
    assert parsed == {"ok": True}
    snap = client.usage_snapshot()
    assert snap["calls"] == 1
    assert snap["prompt_tokens"] == 120
    assert snap["completion_tokens"] == 30
    assert snap["total_tokens"] == 150
    assert client.last_usage == {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
