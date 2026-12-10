"""Phase 1 Long-Horizon, Multi-Civ, Simultaneous & Scenario Tests for Hegemon Cognitive Core."""

from __future__ import annotations

import pytest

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
