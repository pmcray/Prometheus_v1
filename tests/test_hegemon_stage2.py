"""Stage-2 Cognitive Core Tests on Hegemon:
Markov blanket, Friston Active Inference over Phase 8 variants & opponents,
Good's MDL StrategicAssemblyMemory, Hofstadter StrategicAnalogyTransfer,
closed-loop HegemonCognitiveAgent, and mid-campaign shift benchmark.
"""

from __future__ import annotations

from pathlib import Path

from prometheus.hegemon_adapter import (
    HEGEMON_TOOL_TEMPLATES,
    HegemonCognitiveAgent,
    HegemonParams,
    LoadedHegemonHarness,
    StrategicActiveInference,
    StrategicAnalogyTransfer,
    StrategicAssemblyMemory,
    StrategicObservation,
    extract_structural_signature,
    run_hegemon_episode,
    run_hegemon_shift_benchmark,
)


def _obs(**overrides) -> StrategicObservation:
    defaults = dict(
        turn=1,
        year=-3950,
        own_cities=1,
        own_pop=2,
        own_units=2,
        own_settlers=1,
        own_military_units=1,
        own_sea_units=0,
        own_air_units=0,
        own_nuclear_units=0,
        own_gold=50,
        own_techs=1,
        own_score=10,
        score_delta=2,
        peace_score=0,
        peace_delta=0,
        wonder_score=0,
        pollution_score=0,
        circumnavigation_score=0,
        polluted_seen=0,
        warming_bouts=0,
        sun_indicator=0,
        explored_tiles=20,
        explored_fraction=0.10,
        visible_enemy_units=0,
        visible_enemy_cities=0,
        visible_enemy_sea_units=0,
        known_rivals=0,
        at_war_rivals=0,
        peace_rivals=0,
    )
    defaults.update(overrides)
    return StrategicObservation(**defaults)


def test_friston_active_inference_identifies_phase8_variants_and_adapts_efe():
    # 1. Earth Park: +10 peace/turn in early BC + -50 pollution penalty
    inf = StrategicActiveInference()
    for t in range(1, 5):
        inf.observe(_obs(turn=t, year=-4000 + t * 50, peace_score=10 * t, peace_delta=10, polluted_seen=1, pollution_score=-50))
    bel = inf.belief()
    assert bel.map_regime == "earth_park"
    assert bel.regime_probs["earth_park"] > 0.85
    scores = {s.role: s for s in inf.score_roles(_obs(turn=5, polluted_seen=1))}
    assert scores["clean_pollution"].priority > scores["military"].priority
    assert scores["wonder"].priority > scores["military"].priority

    # 2. Climate Breakdown: -25/tile pollution slope + early warming
    inf2 = StrategicActiveInference()
    for t in range(1, 5):
        inf2.observe(_obs(turn=t, polluted_seen=2, pollution_score=-50, warming_bouts=1, sun_indicator=2))
    assert inf2.belief().map_regime == "climate_breakdown"

    # 3. Circumnavigation bonus
    inf3 = StrategicActiveInference()
    inf3.observe(_obs(turn=8, circumnavigation_score=200, own_sea_units=1))
    assert inf3.belief().map_regime == "circumnavigation"

    # 4. Singularity / New Units / Tech Tree / Nuclear Armageddon clues
    for clue_kwargs, expected in [
        ({"seen_singularity_clues": ("machine_learning",)}, "singularity"),
        ({"seen_new_units": ("pikemen",)}, "new_units"),
        ({"seen_tech_tree_advances": ("printing_press",)}, "tech_tree"),
        ({"seen_early_nuclear_clue": True}, "nuclear_armageddon"),
    ]:
        inf_c = StrategicActiveInference()
        inf_c.observe(_obs(turn=4, **clue_kwargs))
        assert inf_c.belief().map_regime == expected


def test_friston_active_inference_detects_mid_campaign_changepoint():
    inf = StrategicActiveInference(
        HegemonParams(forgetting_factor=0.95, changepoint_surprise_threshold=1.5)
    )
    # Phase A: strong earth_park + peaceful_builder signals
    for t in range(1, 8):
        inf.observe(
            _obs(
                turn=t,
                year=-4000 + t * 50,
                peace_score=10 * t,
                peace_delta=10,
                peace_rivals=1,
                known_rivals=1,
            )
        )
    assert inf.belief().map_regime == "earth_park"
    assert inf.belief().map_opponent == "peaceful_builder"

    # Phase B: abrupt shift to nuclear_armageddon + aggressive_conqueror
    surprises = []
    for t in range(8, 16):
        s = inf.observe(
            _obs(
                turn=t,
                year=-3000 + t * 50,
                peace_delta=0,
                seen_early_nuclear_clue=True,
                visible_enemy_units=4,
                at_war_rivals=1,
                known_rivals=1,
                peace_rivals=0,
            )
        )
        surprises.append(s)
    assert max(surprises) > 1.5
    assert inf.changepoints_detected >= 1
    assert inf.belief().map_regime == "nuclear_armageddon"
    assert inf.belief().map_opponent == "aggressive_conqueror"


def test_mdl_strategic_memory_spawn_merge_persist_and_transfer_veto(tmp_path: Path):
    mem = StrategicAssemblyMemory()

    # Episode 1: earth_park motif
    inf1 = StrategicActiveInference()
    hist1 = []
    for t in range(1, 5):
        o = _obs(turn=t, peace_score=10 * t, peace_delta=10, wonder_score=40)
        hist1.append(o)
        inf1.observe(o)
    sig1 = extract_structural_signature(hist1)
    act1, _gain1 = mem.absorb(
        signature=sig1,
        belief=inf1.belief(),
        role_usage={"wonder": 5.0, "clean_pollution": 4.0, "diplomacy": 3.0},
        outcome_quality=0.95,
    )
    assert act1 == "spawned"
    assert len(mem.motifs) == 1

    # Episode 2: near-identical earth_park motif should merge
    act2, _ = mem.absorb(
        signature=sig1,
        belief=inf1.belief(),
        role_usage={"wonder": 6.0, "clean_pollution": 4.0},
        outcome_quality=0.90,
    )
    assert act2 == "merged"
    assert len(mem.motifs) == 1
    assert mem.motifs[0].episodes_absorbed == 2

    # Episode 3: distinct circumnavigation + seafaring_raider motif should spawn
    inf3 = StrategicActiveInference()
    hist3 = []
    for t in range(1, 5):
        o = _obs(turn=t, circumnavigation_score=200, own_sea_units=2, visible_enemy_sea_units=2, at_war_rivals=1)
        hist3.append(o)
        inf3.observe(o)
    sig3 = extract_structural_signature(hist3)
    act3, _ = mem.absorb(
        signature=sig3,
        belief=inf3.belief(),
        role_usage={"naval_explore": 7.0, "defend": 4.0},
        outcome_quality=0.88,
    )
    assert act3 == "spawned"
    assert len(mem.motifs) == 2

    # Save & reload round-trip
    mpath = tmp_path / "strategic_memory.json"
    mem.save(mpath)
    reloaded = StrategicAssemblyMemory.load(mpath)
    assert len(reloaded.motifs) == 2

    # Hofstadter transfer recalls matching motif under low surprise
    tr = StrategicAnalogyTransfer(HegemonParams(transfer_surprise_veto=4.0))
    hint = tr.propose_transfer(
        belief=StrategicActiveInference().belief(),
        history=hist1,
        memory=reloaded,
        mean_surprise=0.2,
        max_surprise=0.5,
    )
    assert hint is not None
    assert not hint.vetoed_by_surprise
    assert hint.source_motif_id == "motif_001"
    assert hint.prior_regime_probs is not None
    assert hint.prior_regime_probs["earth_park"] > hint.prior_regime_probs["circumnavigation"]

    # Anti-dogmatism Bayesian surprise veto fires on high surprise!
    vetoed = tr.propose_transfer(
        belief=StrategicActiveInference().belief(),
        history=hist1,
        memory=reloaded,
        mean_surprise=3.5,
        max_surprise=5.5,
    )
    assert vetoed is not None
    assert vetoed.vetoed_by_surprise
    assert vetoed.prior_regime_probs is None


def test_hegemon_cognitive_agent_live_determinism_tool_and_llm_advisor():
    class _MockClient:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages, *, max_tokens=160, temperature=0.0):
            del messages, max_tokens, temperature
            self.calls += 1
            return '{"priority_role": "found_city", "rationale": "expand early"}'

    har = LoadedHegemonHarness(
        hegemon_params=HegemonParams(
            use_mcts=True,
            simulations=6,
            determinisations=1,
            rollout_turns=2,
            use_tool_hook=True,
            use_llm_advisor=True,
            max_llm_calls_per_episode=1,
        ),
        tool_source=HEGEMON_TOOL_TEMPLATES["balanced_tactician"],
    )
    c1, c2 = _MockClient(), _MockClient()
    a1 = HegemonCognitiveAgent(harness=har, client=c1, rng_seed=7)
    a2 = HegemonCognitiveAgent(harness=har, client=c2, rng_seed=7)
    ep1 = run_hegemon_episode(a1, seed=19, ruleset="micro", opponent="builder", max_turns=6, record_actions=True)
    ep2 = run_hegemon_episode(a2, seed=19, ruleset="micro", opponent="builder", max_turns=6, record_actions=True)

    assert ep1.sandbox_errors == 0
    assert ep1.llm_calls == 1
    assert ep1.save_json is not None and ep2.save_json is not None
    assert ep1.save_json["state_hash"] == ep2.save_json["state_hash"]
    assert ep1.score == ep2.score


def test_hegemon_cross_variant_shift_benchmark():
    har = LoadedHegemonHarness(
        hegemon_params=HegemonParams(use_mcts=False, transfer_enabled=True)
    )
    rep = run_hegemon_shift_benchmark(
        seeds=(1, 2),
        source_ruleset="micro",
        target_variants=("earth_park", "climate_breakdown"),
        source_opponent="builder",
        shifted_opponent="conqueror",
        max_turns=5,
        harness=har,
    )
    assert len(rep["source_episodes"]) == 2
    assert len(rep["target_episodes"]) == 2
    assert rep["motifs_learned"] >= 1
    # Earth Park starts awarding peace points immediately; cognitive agent should detect it!
    ep_earth = rep["target_episodes"][0]
    assert ep_earth["map_regime"] == "earth_park"


def test_hegemon_tournament_player_turn_by_turn_and_parity():
    import hegemon
    from prometheus.hegemon_adapter import HegemonTournamentPlayer

    har = LoadedHegemonHarness(hegemon_params=HegemonParams(use_mcts=False))

    # 1. Exact state-hash parity between play_view (run_hegemon_episode) and HegemonTournamentPlayer
    ep = run_hegemon_episode(
        HegemonCognitiveAgent(harness=har, rng_seed=11),
        seed=11,
        ruleset="micro",
        opponent="builder",
        max_turns=6,
        fixed=True,
        record_actions=True,
    )
    rdir = hegemon.rules_path("micro")
    tmp = hegemon.RawEnv(rdir, ["agent", "idle"], seed=0, max_turns=1)
    fixes = list(tmp.all_fix_flags())
    raw = hegemon.RawEnv(rdir, ["agent", "builder"], seed=11, max_turns=6, fixes=fixes)
    tp = HegemonTournamentPlayer(harness=har, seed=11, max_turns=6)
    while not raw.done():
        active = raw.agent()
        if active is None:
            break
        tp.play_turn(raw, player=active)
    assert int(raw.score(0)) == ep.score
    assert tp.summary()["turns_observed"] == int(ep.essential_metrics.budget_spent)

    # 2. Head-to-head multi-agent turn alternation (seat 0 vs seat 1 Prometheus)
    raw2 = hegemon.RawEnv(rdir, ["agent", "agent"], seed=17, max_turns=6, fixes=fixes)
    p0 = HegemonTournamentPlayer(harness=har, seed=17 * 2 + 1, max_turns=6)
    p1 = HegemonTournamentPlayer(harness=har, seed=17 * 2 + 2, max_turns=6)
    players = [p0, p1]
    guard = 0
    while not raw2.done() and guard < 60:
        active = raw2.agent()
        if active is None:
            break
        players[active].play_turn(raw2, player=active)
        guard += 1
    assert raw2.done()
    assert p0.summary()["turns_observed"] >= 5
    assert p1.summary()["turns_observed"] >= 5
