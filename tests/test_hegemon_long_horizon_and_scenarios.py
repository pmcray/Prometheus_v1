"""Phase 1 Long-Horizon, Multi-Civ, Simultaneous & Scenario Tests for Hegemon Cognitive Core."""

from __future__ import annotations

from pathlib import Path

from prometheus.hegemon_adapter import (
    HegemonCognitiveAgent,
    HegemonParams,
    LoadedHegemonHarness,
    StrategicActiveInference,
    StrategicContract,
    StrategicObservation,
    load_scenario_contract,
    resolve_scenario_path,
    run_hegemon_episode,
)


def test_hegemon_scenarios_solve_and_obey_vsm_s5_contracts():
    agent = HegemonCognitiveAgent(
        harness=LoadedHegemonHarness(hegemon_params=HegemonParams(use_mcts=False)),
        rng_seed=0,
    )
    # 1. Space Race: solves cleanly with balanced spaceship placement & launch
    ep_space = run_hegemon_episode(agent, seed=7001, scenario="space_race", record_actions=False)
    assert ep_space.scenario == "space_race"
    assert ep_space.objective_met is True
    assert ep_space.turns <= 15
    assert ep_space.vsm_summary.get("total_steps", 0) >= 1

    # 2. Barbarian Siege: holds walled capital through 25 turns
    ep_barb = run_hegemon_episode(agent, seed=5001, scenario="barbarian_siege", record_actions=False)
    assert ep_barb.objective_met is True
    assert ep_barb.alive is True

    # 3. Tech Race: learns Monarchy first against Builder
    ep_tech = run_hegemon_episode(agent, seed=3001, scenario="tech_race", record_actions=False)
    assert ep_tech.objective_met is True

    # 4. Contract loader sanity across all 7 shipped scenarios
    for name in (
        "settle",
        "one_city",
        "tech_race",
        "border_war",
        "barbarian_siege",
        "pure_diplomacy",
        "space_race",
    ):
        p = resolve_scenario_path(name)
        c = load_scenario_contract(p)
        assert isinstance(c, StrategicContract)
        assert c.scenario_id == name


def test_hegemon_long_horizon_classic_1991_and_4civ_ffa():
    agent = HegemonCognitiveAgent(
        harness=LoadedHegemonHarness(hegemon_params=HegemonParams(use_mcts=False)),
        rng_seed=0,
    )
    # Classic 1991 ruleset: zero bug_fired exploits
    ep_1991 = run_hegemon_episode(
        agent,
        seed=200000,
        ruleset="classic",
        opponent="builder",
        max_turns=60,
        fixed=False,
        record_actions=False,
    )
    assert ep_1991.alive is True
    assert ep_1991.bugs_fired == 0
    assert ep_1991.turns >= 50
    assert ep_1991.vsm_summary.get("total_steps", 0) >= 50

    # 4-civilisation FFA chaotic environment
    ep_4civ = run_hegemon_episode(
        agent,
        seed=200001,
        ruleset="micro",
        opponents=("builder", "conqueror", "sea_conqueror"),
        max_turns=50,
        record_actions=False,
    )
    assert ep_4civ.opponents == ("builder", "conqueror", "sea_conqueror")
    assert ep_4civ.turns >= 10
    assert ep_4civ.sandbox_errors == 0


def test_hegemon_simultaneous_turns_and_multi_rival_inference():
    agent = HegemonCognitiveAgent(
        harness=LoadedHegemonHarness(hegemon_params=HegemonParams(use_mcts=False)),
        rng_seed=0,
    )
    ep_sim = run_hegemon_episode(
        agent,
        seed=100000,
        ruleset="micro",
        opponent="builder",
        max_turns=30,
        simultaneous=True,
        record_actions=False,
    )
    assert ep_sim.turns >= 25
    assert ep_sim.alive is True
    assert ep_sim.score >= 1

    # Per-rival Bayesian opponent tracking distinguishes peaceful vs aggressive rivals
    inf = StrategicActiveInference()
    for t in range(1, 6):
        obs = StrategicObservation(
            turn=t,
            year=-4000 + t * 50,
            own_cities=2,
            own_pop=4,
            own_units=4,
            own_settlers=1,
            own_military_units=3,
            own_sea_units=0,
            own_air_units=0,
            own_nuclear_units=0,
            own_gold=50,
            own_techs=2,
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
            explored_tiles=40,
            explored_fraction=0.2,
            visible_enemy_units=3,
            visible_enemy_cities=1,
            visible_enemy_sea_units=1,
            known_rivals=3,
            at_war_rivals=2,
            peace_rivals=1,
            rivals_detail=(
                (1, False, True, 0, 1, 0),   # peaceful builder
                (2, True, False, 3, 0, 0),   # aggressive conqueror
                (3, True, False, 1, 0, 2),   # seafaring raider
            ),
        )
        inf.observe(obs)
    bel = inf.belief()
    assert bel.rival_map_archetypes[1] == "peaceful_builder"
    assert bel.rival_map_archetypes[2] == "aggressive_conqueror"
    assert bel.rival_map_archetypes[3] == "seafaring_raider"


def test_hegemon_transfer_dynamic_negative_transfer_veto_and_experience_curve(tmp_path: Path):
    """Verify dynamic regime-conflict/threat-stall vetoing and experience learning curve API."""
    from prometheus.hegemon_adapter import (
        HegemonParams,
        StrategicAnalogyTransfer,
        StrategicAssemblyMemory,
        run_hegemon_experience_learning_curve,
    )
    from prometheus.hegemon_adapter.blanket import StrategicObservation
    from prometheus.hegemon_adapter.inference import OPPONENT_ARCHETYPES, STRATEGIC_ROLES, VARIANT_REGIMES, StrategicBelief

    # 1. Build a memory motif trained on earth_park, then verify dynamic veto fires on nuclear_armageddon conflict
    mem = StrategicAssemblyMemory()
    ep_probs = {r: (0.86 if r == "earth_park" else 0.02) for r in VARIANT_REGIMES}
    op_probs = {o: (0.80 if o == "peaceful_builder" else 0.05) for o in OPPONENT_ARCHETYPES}
    b_ep = StrategicBelief(
        regime_probs=ep_probs,
        opponent_probs=op_probs,
        joint_probs=(0.025,) * 40,
        entropy_bits=1.0,
        regime_entropy_bits=0.6,
        opponent_entropy_bits=0.4,
        map_regime="earth_park",
        map_opponent="peaceful_builder",
        mean_confidence=0.90,
    )
    sig = (0.8, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.4, 0.2)
    mem.absorb(
        signature=sig,
        belief=b_ep,
        role_usage={r: 1.0 for r in STRATEGIC_ROLES},
        outcome_quality=0.90,
    )
    assert len(mem.motifs) == 1

    # Now agent faces a confident nuclear_armageddon regime conflict at turn 14 -> MUST VETO
    nuc_probs = {r: (0.86 if r == "nuclear_armageddon" else 0.02) for r in VARIANT_REGIMES}
    b_nuc = StrategicBelief(
        regime_probs=nuc_probs,
        opponent_probs=op_probs,
        joint_probs=(0.025,) * 40,
        entropy_bits=1.0,
        regime_entropy_bits=0.6,
        opponent_entropy_bits=0.4,
        map_regime="nuclear_armageddon",
        map_opponent="peaceful_builder",
        mean_confidence=0.90,
    )
    hist = [
        StrategicObservation(
            turn=t,
            year=-4000 + 20 * t,
            own_cities=2,
            own_pop=4,
            own_units=3,
            own_settlers=1,
            own_military_units=2,
            own_sea_units=0,
            own_air_units=0,
            own_nuclear_units=0,
            own_gold=50,
            own_techs=2,
            own_score=10 + t,
            score_delta=1,
            peace_score=8 * t,
            peace_delta=8,
            wonder_score=40,
            pollution_score=0,
            circumnavigation_score=0,
            polluted_seen=0,
            warming_bouts=0,
            sun_indicator=0,
            explored_tiles=40,
            explored_fraction=0.2,
            visible_enemy_units=0,
            visible_enemy_cities=0,
            visible_enemy_sea_units=0,
            known_rivals=1,
            at_war_rivals=0,
            peace_rivals=1,
        )
        for t in range(14)
    ]
    tr = StrategicAnalogyTransfer(HegemonParams(transfer_enabled=True, transfer_surprise_veto=4.5))
    hint = tr.propose_transfer(belief=b_nuc, history=hist, memory=mem, mean_surprise=0.5, max_surprise=1.0)
    assert hint is not None and hint.vetoed_by_surprise is True
    assert tr.surprise_vetoes == 1

    # 2. Fast experience learning curve smoke test (2 checkpoints, 20-turn horizon)
    cp = tmp_path / "heg_lc.json"
    lc = run_hegemon_experience_learning_curve(
        checkpoints=(0, 2),
        source_max_turns=25,
        eval_max_turns=25,
        eval_variants=("new_units",),
        eval_seeds=(310000,),
        checkpoint_path=cp,
    )
    assert cp.is_file()
    assert len(lc["curve"]) == 2
    assert lc["curve"][0]["episodes_experienced"] == 0
    assert lc["curve"][1]["episodes_experienced"] == 2
    assert lc["curve"][1]["motifs_count"] >= 1

