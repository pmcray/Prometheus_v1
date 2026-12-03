"""Tests for v0.7.0 Workstream 2: Cross-size Hofstadter transfer calibration,
out-of-distribution carrier-size tempering, and structural-role probe targeting.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prometheus.core.agent import CognitiveAgent
from prometheus.core.blanket import ExperimentAction, LawBelief, Observation, RestrictedWorld
from prometheus.core.harness_loader import HarnessValidationError, load_harness
from prometheus.core.inference import (
    NUM_VALID_PROFILES,
    PROFILE_INDEX,
    UNIFORM_JOINT_PRIOR,
)
from prometheus.core.memory import AssemblyMemory, MemoryParams
from prometheus.core.transfer import StructuralAnalogyTransfer, TransferParams
from prometheus.lab.laws import LAW_NAMES
from prometheus.lab.stress_worlds import Tier2StressWorld


def _sharp_belief(flags: dict[str, bool], conf: float = 0.96, id_probs: dict[str, float] | None = None) -> LawBelief:
    key = "".join("1" if flags[k] else "0" for k in LAW_NAMES)
    t_idx = PROFILE_INDEX[key]
    rem = (1.0 - conf) / (NUM_VALID_PROFILES - 1)
    joint = tuple(conf if i == t_idx else rem for i in range(NUM_VALID_PROFILES))
    probs = {k: (conf if flags[k] else 1.0 - conf) for k in LAW_NAMES}
    return LawBelief(
        law_probs=probs,
        joint_probs=joint,
        entropy_bits=0.35,
        map_claims=dict(flags),
        identity_probs=id_probs or {},
    )


_CYCLIC_FLAGS = {
    "commutative": True,
    "associative": True,
    "has_identity": True,
    "has_inverses": True,
    "idempotent": False,
    "f_involution": True,
    "f_homomorphism": True,
    "f_bijective": True,
}


def test_memory_recall_tempers_prior_on_unseen_carrier_size():
    """Assemblies trained on n=4 apply full prior_blend on n=4, but temper gently on OOD n=8."""
    mem = AssemblyMemory(MemoryParams(prior_blend=0.40))
    feats = {"diag_fixpoint_rate": 0.25, "f_fixpoint_rate": 0.25, "row_uniqueness": 1.0, "identity_prob": 0.98}
    b_cyc = _sharp_belief(_CYCLIC_FLAGS)
    for ep in range(3):
        mem.consolidate(b_cyc, feats, n_symbols=4, episode_idx=ep)

    t_idx = PROFILE_INDEX["".join("1" if _CYCLIC_FLAGS[k] else "0" for k in LAW_NAMES)]
    rec_in = mem.recall(b_cyc, feats, n_symbols=4)
    rec_ood = mem.recall(b_cyc, feats, n_symbols=8)

    # In-distribution n=4 keeps full recall strength; OOD n=8 stays closer to uniform
    assert rec_in.prior_joint[t_idx] > rec_ood.prior_joint[t_idx] * 2.0
    assert rec_ood.prior_joint[t_idx] > UNIFORM_JOINT_PRIOR[t_idx]


def test_transfer_tempers_confidence_and_prior_on_unseen_carrier_size():
    """StructuralAnalogyTransfer attenuates OOD carrier-size prior pull smoothly."""
    mem = AssemblyMemory()
    feats = {"diag_fixpoint_rate": 0.25, "f_fixpoint_rate": 0.25, "row_uniqueness": 1.0, "identity_prob": 0.95}
    for ep in range(3):
        mem.consolidate(_sharp_belief(_CYCLIC_FLAGS), feats, n_symbols=4, episode_idx=ep)

    obs_4 = [
        Observation(0, ExperimentAction("combine", ("a", "a"), 1.0), "b", 1.1),
        Observation(1, ExperimentAction("combine", ("a", "b"), 1.0), "c", 1.1),
        Observation(2, ExperimentAction("combine", ("b", "a"), 1.0), "c", 0.2),
        Observation(3, ExperimentAction("transform", ("a",), 0.5), "a", 1.1),
    ]
    b_in = _sharp_belief(_CYCLIC_FLAGS, conf=0.80, id_probs={"a": 0.1, "b": 0.1, "c": 0.7, "d": 0.1})
    b_ood = _sharp_belief(
        _CYCLIC_FLAGS,
        conf=0.80,
        id_probs={f"s{i}": (0.7 if i == 0 else 0.04) for i in range(8)},
    )

    tr = StructuralAnalogyTransfer(TransferParams(min_observations=3, min_confidence=0.35, ood_size_temper=0.25))
    h_in = tr.propose_transfer(b_in, obs_4, mem.assemblies)
    h_ood = tr.propose_transfer(b_ood, obs_4, mem.assemblies)
    assert h_in is not None
    if h_ood is not None:
        t_idx = PROFILE_INDEX["".join("1" if _CYCLIC_FLAGS[k] else "0" for k in LAW_NAMES)]
        assert h_ood.confidence < h_in.confidence
        assert h_ood.prior_joint is not None and h_in.prior_joint is not None
        assert h_ood.prior_joint[t_idx] < h_in.prior_joint[t_idx]


def test_transfer_suggests_associativity_witness_and_skips_identity_for_commutativity():
    """Structural-role probe targeting completes associativity triples and avoids trivial e*x=x*e."""
    mem = AssemblyMemory()
    for ep in range(4):
        mem.consolidate(_sharp_belief(_CYCLIC_FLAGS), {}, n_symbols=4, episode_idx=ep)
    asm = mem.assemblies[0]

    # Current belief is uncertain about commutative and associative, with 'e' identified as identity
    law_probs = {k: (0.95 if _CYCLIC_FLAGS[k] else 0.05) for k in LAW_NAMES}
    law_probs["associative"] = 0.50
    law_probs["commutative"] = 0.52
    belief = LawBelief(
        law_probs=law_probs,
        joint_probs=UNIFORM_JOINT_PRIOR,
        entropy_bits=1.8,
        map_claims=dict(_CYCLIC_FLAGS),
        identity_probs={"e": 0.90, "x": 0.04, "y": 0.03, "z": 0.03},
    )
    obs = [
        # Trivial identity pair (e, x) without (x, e) — should be skipped in favor of (x, y)
        Observation(0, ExperimentAction("combine", ("e", "x"), 1.0), "x", 0.5),
        # Partial associativity triple: op(x, y) = z and op(y, z) = x; missing op(z, z) or op(x, x)
        Observation(1, ExperimentAction("combine", ("x", "y"), 1.0), "z", 0.5),
        Observation(2, ExperimentAction("combine", ("y", "z"), 1.0), "x", 0.5),
    ]
    tr = StructuralAnalogyTransfer(TransferParams(min_observations=2, max_probe_steps=10))
    probes = tr._suggest_discriminative_probes(asm, belief, obs)
    keys = {(p.kind, p.args) for p in probes}
    # Must propose the non-identity commutativity mirror (y, x), not (x, e)
    assert ("combine", ("y", "x")) in keys
    assert ("combine", ("x", "e")) not in keys
    # Must propose an associativity triple completion: (z, z) or (x, x)
    assert ("combine", ("z", "z")) in keys or ("combine", ("x", "x")) in keys


def test_harness_loader_validates_ood_size_temper(tmp_path: Path):
    hdir = tmp_path / "harness"
    mp = hdir / "memory_params"
    mp.mkdir(parents=True)
    (mp / "transfer_params.json").write_text(json.dumps({"ood_size_temper": 0.45}), encoding="utf-8")
    loaded = load_harness(hdir)
    assert loaded.transfer_params.ood_size_temper == 0.45

    (mp / "transfer_params.json").write_text(json.dumps({"ood_size_temper": 1.5}), encoding="utf-8")
    with pytest.raises(HarnessValidationError):
        load_harness(hdir)


def test_tier2_large_carrier_transfer_respects_blanket():
    mem = AssemblyMemory()
    mem.consolidate(_sharp_belief(_CYCLIC_FLAGS), {}, n_symbols=4, episode_idx=0)
    w = Tier2StressWorld(seed=602, noise=0.05, budget=40.0)
    gt = w.ground_truth()
    tr = StructuralAnalogyTransfer(TransferParams(enabled=True))
    ag = CognitiveAgent(memory=mem, transfer=tr, rng_seed=602)
    res = ag.run_episode(RestrictedWorld(w), learn=False)
    acc = sum(res.claims[k] == gt[k] for k in LAW_NAMES) / len(LAW_NAMES)
    assert acc >= 0.75
    assert res.budget_spent <= 40.0 + 1e-9
