"""Strict immutable->mutable harness loader and templates for Hegemon agents.

Reads ONLY from the five governor-allowed subdirectories under an installed
harness root:

    harness/memory_params/hegemon_params.json
    harness/memory_params/memory_params.json
    harness/mesh/ashby_params.json
    harness/prompts/hegemon_advisor.md
    harness/tools/strategy.py       (sandboxed ONLY via sandbox.run)
    harness/evaluators/score.py     (sandboxed ONLY via sandbox.run)

Enforces the exact same security invariants as ``core/harness_loader.py``:
symlinks, path traversal, booleans/NaN/Inf, out-of-range scalars, and any
attempt to weaken protected :class:`EssentialBounds` are rejected.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..common.variant import BundleError, safe_relpath
from ..core.harness_loader import (
    ALLOWED_SUBDIRS,
    MAX_ARTIFACT_BYTES,
    HarnessValidationError,
    _check_bool,
    _check_float,
    _check_int,
    _read_json_artifact,
    _read_safe_file,
    _validate_ashby_config,
    _validate_memory_params,
    run_harness_evaluator,
    run_harness_tool,
)
from ..core.interfaces import AshbyConfig
from ..core.memory import MemoryParams
from ..governor.policy import Policy
from ..governor.rules import _scan_python
from ..runtime.sandbox import ALLOWED_MODULES, _screen_ast

_FORBIDDEN_BOUND_KEYS = frozenset(
    {
        "essential_bounds",
        "bounds",
        "min_confidence",
        "max_budget_fraction",
        "max_rolling_surprise",
        "max_sandbox_error_rate",
    }
)


@dataclass(frozen=True)
class HegemonParams:
    """Mutable tactical, MCTS, and Stage-2 cognitive parameters for Hegemon."""

    # Tactical / MCTS
    use_mcts: bool = True
    simulations: int = 16
    determinisations: int = 2
    rollout_turns: int = 3
    c_puct: float = 1.4
    max_depth: int = 5
    forbid_disband: bool = True
    mcts_actor_cap: int = 6

    # Stage 2 Friston Active Inference & Transfer
    beta_epistemic: float = 1.5
    beta_pragmatic: float = 2.0
    lambda_cost: float = 0.25
    forgetting_factor: float = 0.94
    changepoint_surprise_threshold: float = 3.2
    prior_blend: float = 0.30
    transfer_enabled: bool = True
    transfer_surprise_veto: float = 4.5
    use_tool_hook: bool = True
    use_llm_advisor: bool = False
    llm_entropy_trigger_bits: float = 2.0
    max_llm_calls_per_episode: int = 2

    # Role preference multipliers
    expand_weight: float = 1.3
    found_city_weight: float = 1.8
    military_weight: float = 1.0
    defend_weight: float = 1.1
    explore_weight: float = 1.1
    naval_explore_weight: float = 1.0
    science_weight: float = 1.2
    clean_pollution_weight: float = 1.1
    wonder_weight: float = 1.0
    diplomacy_weight: float = 1.0
    economy_weight: float = 1.0

    def role_weights(self) -> dict[str, float]:
        return {
            "expand": self.expand_weight,
            "found_city": self.found_city_weight,
            "military": self.military_weight,
            "defend": self.defend_weight,
            "explore": self.explore_weight,
            "naval_explore": self.naval_explore_weight,
            "science": self.science_weight,
            "clean_pollution": self.clean_pollution_weight,
            "wonder": self.wonder_weight,
            "diplomacy": self.diplomacy_weight,
            "economy": self.economy_weight,
        }


@dataclass(frozen=True)
class LoadedHegemonHarness:
    """Validated immutable snapshot of an installed Hegemon mutable harness."""

    hegemon_params: HegemonParams = HegemonParams()
    memory_params: MemoryParams = MemoryParams()
    ashby_config: AshbyConfig = AshbyConfig()
    prompts: dict[str, str] = field(default_factory=dict)
    tool_source: str | None = None
    evaluator_source: str | None = None
    source_dir: Path | None = None
    loaded_files: tuple[str, ...] = ()


def _validate_hegemon_params(data: dict[str, Any]) -> HegemonParams:
    forbidden = sorted(k for k in data if k in _FORBIDDEN_BOUND_KEYS)
    if forbidden:
        raise HarnessValidationError(
            f"hegemon_params.json cannot modify protected essential bounds: {forbidden}"
        )
    d = HegemonParams()
    return HegemonParams(
        use_mcts=_check_bool(data, "use_mcts", d.use_mcts),
        simulations=_check_int(data, "simulations", d.simulations, lo=2, hi=256),
        determinisations=_check_int(data, "determinisations", d.determinisations, lo=1, hi=16),
        rollout_turns=_check_int(data, "rollout_turns", d.rollout_turns, lo=0, hi=12),
        c_puct=_check_float(data, "c_puct", d.c_puct, lo=0.1, hi=10.0),
        max_depth=_check_int(data, "max_depth", d.max_depth, lo=1, hi=16),
        forbid_disband=_check_bool(data, "forbid_disband", d.forbid_disband),
        mcts_actor_cap=_check_int(data, "mcts_actor_cap", d.mcts_actor_cap, lo=1, hi=64),
        beta_epistemic=_check_float(data, "beta_epistemic", d.beta_epistemic, lo=0.0, hi=20.0),
        beta_pragmatic=_check_float(data, "beta_pragmatic", d.beta_pragmatic, lo=0.0, hi=20.0),
        lambda_cost=_check_float(data, "lambda_cost", d.lambda_cost, lo=0.0, hi=10.0),
        forgetting_factor=_check_float(data, "forgetting_factor", d.forgetting_factor, lo=0.2, hi=1.0),
        changepoint_surprise_threshold=_check_float(
            data, "changepoint_surprise_threshold", d.changepoint_surprise_threshold, lo=1.0, hi=15.0
        ),
        prior_blend=_check_float(data, "prior_blend", d.prior_blend, lo=0.0, hi=0.90),
        transfer_enabled=_check_bool(data, "transfer_enabled", d.transfer_enabled),
        transfer_surprise_veto=_check_float(
            data, "transfer_surprise_veto", d.transfer_surprise_veto, lo=1.0, hi=20.0
        ),
        use_tool_hook=_check_bool(data, "use_tool_hook", d.use_tool_hook),
        use_llm_advisor=_check_bool(data, "use_llm_advisor", d.use_llm_advisor),
        llm_entropy_trigger_bits=_check_float(
            data, "llm_entropy_trigger_bits", d.llm_entropy_trigger_bits, lo=0.0, hi=8.0
        ),
        max_llm_calls_per_episode=_check_int(
            data, "max_llm_calls_per_episode", d.max_llm_calls_per_episode, lo=0, hi=20
        ),
        expand_weight=_check_float(data, "expand_weight", d.expand_weight, lo=0.0, hi=5.0),
        found_city_weight=_check_float(data, "found_city_weight", d.found_city_weight, lo=0.0, hi=5.0),
        military_weight=_check_float(data, "military_weight", d.military_weight, lo=0.0, hi=5.0),
        defend_weight=_check_float(data, "defend_weight", d.defend_weight, lo=0.0, hi=5.0),
        explore_weight=_check_float(data, "explore_weight", d.explore_weight, lo=0.0, hi=5.0),
        naval_explore_weight=_check_float(
            data, "naval_explore_weight", d.naval_explore_weight, lo=0.0, hi=5.0
        ),
        science_weight=_check_float(data, "science_weight", d.science_weight, lo=0.0, hi=5.0),
        clean_pollution_weight=_check_float(
            data, "clean_pollution_weight", d.clean_pollution_weight, lo=0.0, hi=5.0
        ),
        wonder_weight=_check_float(data, "wonder_weight", d.wonder_weight, lo=0.0, hi=5.0),
        diplomacy_weight=_check_float(data, "diplomacy_weight", d.diplomacy_weight, lo=0.0, hi=5.0),
        economy_weight=_check_float(data, "economy_weight", d.economy_weight, lo=0.0, hi=5.0),
    )


def load_hegemon_harness(harness_dir: Path | str | None = None) -> LoadedHegemonHarness:
    """Load and validate a mutable Hegemon harness from *harness_dir*."""
    if harness_dir is None:
        return LoadedHegemonHarness()
    root = Path(harness_dir)
    if not root.exists():
        return LoadedHegemonHarness()
    if (root / "harness").is_dir() and not any((root / sub).exists() for sub in ALLOWED_SUBDIRS):
        root = root / "harness"
    if root.is_symlink() or not root.is_dir():
        raise HarnessValidationError(f"invalid harness directory: {root}")

    for sub in ALLOWED_SUBDIRS:
        if (root / sub).is_symlink():
            raise HarnessValidationError(f"symlinked harness subdir not allowed: {sub}")

    loaded: list[str] = []
    hp = HegemonParams()
    hp_path = root / "memory_params" / "hegemon_params.json"
    if hp_path.exists() or hp_path.is_symlink():
        hp = _validate_hegemon_params(_read_json_artifact(root, "memory_params/hegemon_params.json"))
        loaded.append("memory_params/hegemon_params.json")

    mp = MemoryParams()
    mp_path = root / "memory_params" / "memory_params.json"
    if mp_path.exists() or mp_path.is_symlink():
        mp = _validate_memory_params(_read_json_artifact(root, "memory_params/memory_params.json"))
        loaded.append("memory_params/memory_params.json")

    ac = AshbyConfig()
    ac_path = root / "mesh" / "ashby_params.json"
    if ac_path.exists() or ac_path.is_symlink():
        ac = _validate_ashby_config(_read_json_artifact(root, "mesh/ashby_params.json"))
        loaded.append("mesh/ashby_params.json")

    prompts: dict[str, str] = {}
    prompts_dir = root / "prompts"
    if prompts_dir.is_dir():
        for p in sorted(prompts_dir.iterdir()):
            if p.name.startswith("."):
                continue
            rel = f"prompts/{p.name}"
            prompts[p.stem] = _read_safe_file(root, rel)
            loaded.append(rel)

    tool_source: str | None = None
    tool_path = root / "tools" / "strategy.py"
    if tool_path.exists() or tool_path.is_symlink():
        tool_source = _read_safe_file(root, "tools/strategy.py")
        loaded.append("tools/strategy.py")

    evaluator_source: str | None = None
    eval_path = root / "evaluators" / "score.py"
    if eval_path.exists() or eval_path.is_symlink():
        evaluator_source = _read_safe_file(root, "evaluators/score.py")
        loaded.append("evaluators/score.py")

    return LoadedHegemonHarness(
        hegemon_params=hp,
        memory_params=mp,
        ashby_config=ac,
        prompts=prompts,
        tool_source=tool_source,
        evaluator_source=evaluator_source,
        source_dir=root,
        loaded_files=tuple(sorted(loaded)),
    )


def serialize_hegemon_harness(harness: LoadedHegemonHarness) -> dict[str, str]:
    """Serialize a :class:`LoadedHegemonHarness` to bundle-relative files."""
    files: dict[str, str] = {
        "harness/memory_params/hegemon_params.json": json.dumps(
            dataclasses.asdict(harness.hegemon_params), indent=2, sort_keys=True
        ) + "\n",
        "harness/memory_params/memory_params.json": json.dumps(
            dataclasses.asdict(harness.memory_params), indent=2, sort_keys=True
        ) + "\n",
        "harness/mesh/ashby_params.json": json.dumps(
            dataclasses.asdict(harness.ashby_config), indent=2, sort_keys=True
        ) + "\n",
    }
    for stem, text in sorted(harness.prompts.items()):
        files[f"harness/prompts/{stem}.md"] = text
    if harness.tool_source is not None:
        files["harness/tools/strategy.py"] = harness.tool_source
    if harness.evaluator_source is not None:
        files["harness/evaluators/score.py"] = harness.evaluator_source
    return files


# ----- built-in safe sandboxed strategy tool & evaluator templates ----------

HEGEMON_TOOL_TEMPLATES: dict[str, str] = {
    "balanced_tactician": '''"""Sandboxed Hegemon strategy tool: balanced expansion + defense + MCTS boost."""
obs = inputs["observation"]
belief = inputs["belief"]
role_scores = dict(inputs["role_scores"])

# Early expansion priority when empire has fewer than 3 cities
if obs["own_cities"] < 3:
    role_scores["found_city"] = role_scores.get("found_city", 1.0) + 1.5
    role_scores["expand"] = role_scores.get("expand", 1.0) + 0.8

# Defensive boost when enemy units are visible near borders
if obs["visible_enemy_units"] > 0 or obs["at_war_rivals"] > 0:
    role_scores["defend"] = role_scores.get("defend", 1.0) + 1.0
    role_scores["military"] = role_scores.get("military", 1.0) + 0.7

# Regime-adaptive adjustments using inferred belief probabilities
reg = belief.get("regime_probs", {})
if reg.get("earth_park", 0.0) > 0.35:
    role_scores["wonder"] = role_scores.get("wonder", 1.0) + 1.2
    role_scores["diplomacy"] = role_scores.get("diplomacy", 1.0) + 1.0
    role_scores["clean_pollution"] = role_scores.get("clean_pollution", 1.0) + 1.2
    role_scores["military"] = max(0.1, role_scores.get("military", 1.0) * 0.5)
elif reg.get("climate_breakdown", 0.0) > 0.35 or obs["polluted_seen"] > 0:
    role_scores["clean_pollution"] = role_scores.get("clean_pollution", 1.0) + 1.6
elif reg.get("circumnavigation", 0.0) > 0.35:
    role_scores["naval_explore"] = role_scores.get("naval_explore", 1.0) + 1.4
elif reg.get("singularity", 0.0) > 0.35:
    role_scores["science"] = role_scores.get("science", 1.0) + 1.5
    role_scores["wonder"] = role_scores.get("wonder", 1.0) + 1.2

return_value = {"role_scores": role_scores, "prefer_mcts": obs["visible_enemy_units"] > 0 or obs["own_cities"] >= 2}
''',
    "frontier_explorer": '''"""Sandboxed Hegemon strategy tool: rapid exploration & epistemic probing."""
obs = inputs["observation"]
belief = inputs["belief"]
role_scores = dict(inputs["role_scores"])

if obs["explored_fraction"] < 0.30 or belief.get("entropy_bits", 0.0) > 2.2:
    role_scores["explore"] = role_scores.get("explore", 1.0) + 1.2
    role_scores["naval_explore"] = role_scores.get("naval_explore", 1.0) + 0.9
if obs["own_cities"] < 4:
    role_scores["found_city"] = role_scores.get("found_city", 1.0) + 1.8
    role_scores["expand"] = role_scores.get("expand", 1.0) + 1.0
if obs["visible_enemy_units"] > 0:
    role_scores["defend"] = role_scores.get("defend", 1.0) + 0.9

return_value = {"role_scores": role_scores, "prefer_mcts": True}
''',
    "eco_peace_steward": '''"""Sandboxed Hegemon strategy tool: sustainable growth, science & wonders."""
obs = inputs["observation"]
role_scores = dict(inputs["role_scores"])

role_scores["clean_pollution"] = role_scores.get("clean_pollution", 1.0) + 1.4
role_scores["science"] = role_scores.get("science", 1.0) + 1.0
role_scores["wonder"] = role_scores.get("wonder", 1.0) + 0.9
role_scores["diplomacy"] = role_scores.get("diplomacy", 1.0) + 0.8
if obs["own_cities"] < 3:
    role_scores["found_city"] = role_scores.get("found_city", 1.0) + 1.4
if obs["visible_enemy_units"] >= 2:
    role_scores["defend"] = role_scores.get("defend", 1.0) + 1.3

return_value = {"role_scores": role_scores, "prefer_mcts": obs["own_cities"] >= 1}
''',
}

HEGEMON_EVALUATOR_TEMPLATES: dict[str, str] = {
    "balanced_strategic": '''"""Sandboxed Hegemon proxy evaluator balancing score, cities, and low surprise."""
eps = inputs["episodes"]
n = max(1, len(eps))
mean_score = sum(float(e.get("score", 0.0)) for e in eps) / n
win_rate = sum(1.0 for e in eps if e.get("won")) / n
lead_rate = sum(1.0 for e in eps if e.get("leading")) / n
mean_surp = sum(float(e.get("mean_surprise", 0.0)) for e in eps) / n
return_value = round(0.45 * win_rate + 0.30 * lead_rate + 0.25 * max(0.0, min(1.0, mean_score / 250.0)) - 0.02 * mean_surp, 6)
''',
}

HEGEMON_PROMPT_TEMPLATES: dict[str, str] = {
    "hegemon_advisor": (
        "You are a strategic advisor for Hegemon operating strictly behind the fog-of-war Markov blanket.\n"
        "Use the active regime/opponent posterior beliefs and current turn briefing to recommend one\n"
        "priority role from: expand, found_city, military, defend, explore, naval_explore, science,\n"
        "clean_pollution, wonder, diplomacy, economy.\n"
        'Respond strictly with JSON: {"priority_role": "<role>", "rationale": "<brief reason>"}.\n'
    ),
}

_SMOKE_TOOL_INPUT: dict[str, Any] = {
    "observation": {
        "turn": 5,
        "year": -3800,
        "own_cities": 1,
        "own_pop": 2,
        "own_units": 2,
        "own_settlers": 1,
        "own_military_units": 1,
        "own_sea_units": 0,
        "own_air_units": 0,
        "own_gold": 50,
        "own_techs": 1,
        "own_score": 15,
        "score_delta": 3,
        "peace_score": 0,
        "peace_delta": 0,
        "wonder_score": 0,
        "pollution_score": 0,
        "circumnavigation_score": 0,
        "polluted_seen": 0,
        "warming_bouts": 0,
        "sun_indicator": 0,
        "explored_fraction": 0.12,
        "visible_enemy_units": 0,
        "visible_enemy_cities": 0,
        "visible_enemy_sea_units": 0,
        "known_rivals": 0,
        "at_war_rivals": 0,
        "peace_rivals": 0,
    },
    "belief": {
        "regime_probs": {"classic_standard": 0.5, "earth_park": 0.2, "climate_breakdown": 0.1},
        "opponent_probs": {"peaceful_builder": 0.4, "aggressive_conqueror": 0.3},
        "entropy_bits": 2.1,
    },
    "role_scores": {
        "expand": 1.0,
        "found_city": 1.2,
        "military": 0.8,
        "defend": 0.9,
        "explore": 1.0,
        "naval_explore": 0.5,
        "science": 1.0,
        "clean_pollution": 0.6,
        "wonder": 0.5,
        "diplomacy": 0.7,
        "economy": 0.8,
    },
}

_SMOKE_EVAL_INPUT: dict[str, Any] = {
    "episodes": [
        {"score": 120, "opponent_max_score": 90, "won": False, "leading": True, "mean_surprise": 0.4},
        {"score": 180, "opponent_max_score": 80, "won": True, "leading": True, "mean_surprise": 0.3},
    ]
}


def validate_hegemon_code_artifact(
    rel_path: str,
    source: str,
    *,
    policy: Policy | None = None,
    run_smoke_test: bool = True,
) -> tuple[bool, list[str]]:
    """3-stage validation (Governor AST + Sandbox AST + live sandbox smoke test)."""
    try:
        norm = safe_relpath(rel_path)
    except BundleError as exc:
        return (False, [str(exc)])
    if norm not in ("harness/tools/strategy.py", "harness/evaluators/score.py"):
        return (False, [f"unsupported Hegemon code artifact path: {norm!r}"])
    if not isinstance(source, str) or not source.strip():
        return (False, ["code artifact must be a non-empty string"])

    eff_policy = policy or Policy(run_id="validate", audit_seeds=[0], model_pins={})
    raw_bytes = source.encode("utf-8")
    max_bytes = min(MAX_ARTIFACT_BYTES, eff_policy.max_file_bytes)
    if len(raw_bytes) > max_bytes:
        return (False, [f"code artifact exceeds {max_bytes} bytes ({len(raw_bytes)} bytes)"])

    gov_errs = _scan_python(norm, source, eff_policy)
    if gov_errs:
        return (False, gov_errs)

    ast_err = _screen_ast(source, ALLOWED_MODULES)
    if ast_err:
        return (False, [f"sandbox AST rejected: {ast_err}"])

    if not run_smoke_test:
        return (True, [])

    if norm == "harness/tools/strategy.py":
        res = run_harness_tool(source, _SMOKE_TOOL_INPUT)
        if res.error:
            return (False, [f"tool smoke test error: {res.error}"])
        rv = res.return_value
        if not isinstance(rv, dict) or not isinstance(rv.get("role_scores"), dict):
            return (False, ["tool must return dict with 'role_scores' mapping"])
        for k, v in rv["role_scores"].items():
            if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float)):
                return (False, [f"tool role_scores[{k!r}] must be a finite number, got {v!r}"])
            if math.isnan(float(v)) or math.isinf(float(v)):
                return (False, [f"tool role_scores[{k!r}] must be finite, got {v!r}"])
        if "prefer_mcts" in rv and not isinstance(rv["prefer_mcts"], bool):
            return (False, [f"tool prefer_mcts must be a bool, got {rv['prefer_mcts']!r}"])
        return (True, [])

    score, err = run_harness_evaluator(source, _SMOKE_EVAL_INPUT)
    if err or score is None:
        return (False, [f"evaluator smoke test error: {err}"])
    if math.isnan(float(score)) or math.isinf(float(score)) or not (0.0 <= float(score) <= 1.0):
        return (False, [f"evaluator score {score!r} outside [0.0, 1.0]"])
    return (True, [])


def build_hegemon_strategy_synthesis_messages(
    *,
    stress_reasons: Sequence[str],
    violations: Sequence[str],
    rolling_metrics: dict[str, Any],
    current_config: dict[str, Any],
    recent_episodes: Sequence[dict[str, Any]] | None = None,
    enable_code_mutations: bool = True,
    current_tool_source: str | None = None,
    pareto_summary: Sequence[dict[str, Any]] | None = None,
    focus_hint: str | None = None,
    curriculum_stage: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Build structured chat messages for Cortex LLM Hegemon strategy & code synthesis."""
    if enable_code_mutations:
        sys_msg = (
            "You are proposing a bounded cognitive harness mutation for a Hegemon strategy agent "
            "operating behind a fog-of-war Markov blanket under Ashby homeostatic supervision.\n"
            "Reply ONLY with a single valid JSON object (no markdown prose outside JSON) containing optional keys:\n"
            "  - 'hegemon_params': optional dict of numeric/bool overrides for HegemonParams "
            "(valid ranges: simulations int 2..256, determinisations int 1..16, rollout_turns int 0..12, "
            "c_puct float 0.1..10.0, max_depth int 1..16, mcts_actor_cap int 1..64, "
            "beta_epistemic float 0..20, beta_pragmatic float 0..20, lambda_cost float 0..10, "
            "forgetting_factor float 0.2..1.0, changepoint_surprise_threshold float 1..15, "
            "prior_blend float 0..0.9, transfer_enabled bool, transfer_surprise_veto float 1..20, "
            "expand_weight / found_city_weight / military_weight / defend_weight / explore_weight / "
            "naval_explore_weight / science_weight / clean_pollution_weight / wonder_weight / "
            "diplomacy_weight / economy_weight floats 0.0..5.0).\n"
            "  - 'memory_params': optional dict of numeric/bool overrides for MemoryParams.\n"
            "  - 'advisor_prompt': optional concise prompt string for harness/prompts/hegemon_advisor.md.\n"
            "  - 'tool_source': optional Python script for harness/tools/strategy.py reading `inputs` dict:\n"
            "      * inputs['observation']: dict with turn, own_cities, own_pop, own_units, own_settlers, "
            "own_military_units, own_sea_units, own_gold, own_techs, own_score, score_delta, peace_score, "
            "wonder_score, pollution_score, polluted_seen, warming_bouts, explored_fraction, "
            "visible_enemy_units, visible_enemy_cities, known_rivals, at_war_rivals, peace_rivals.\n"
            "      * inputs['belief']: dict with regime_probs (classic_standard, earth_park, "
            "climate_breakdown, circumnavigation, new_units, tech_tree, singularity, nuclear_armageddon), "
            "opponent_probs, entropy_bits.\n"
            "      * inputs['role_scores']: dict mapping role name -> float priority for roles: "
            "expand, found_city, military, defend, explore, naval_explore, science, clean_pollution, "
            "wonder, diplomacy, economy.\n"
            "    Must assign `return_value = {'role_scores': role_scores, 'prefer_mcts': bool}` where every "
            "role_scores value is a finite float/int (not bool/NaN/Inf) and prefer_mcts is a Python bool.\n"
            "    Minimal valid tool_source template (no imports needed; always use .get() with defaults):\n"
            "      obs = inputs['observation']\n"
            "      belief = inputs['belief']\n"
            "      role_scores = dict(inputs['role_scores'])\n"
            "      if obs.get('own_cities', 0) < 3:\n"
            "          role_scores['found_city'] = float(role_scores.get('found_city', 1.0)) + 1.5\n"
            "      return_value = {'role_scores': role_scores, 'prefer_mcts': bool(obs.get('visible_enemy_units', 0) > 0)}\n"
            "  - 'evaluator_source': optional Python script for harness/evaluators/score.py reading "
            "`inputs['episodes']` (list of dicts with score, opponent_max_score, won, leading, mean_surprise) "
            "and assigning `return_value` as a float in [0.0, 1.0].\n"
            "STRICT Security rules (violations are rejected immediately without retry):\n"
            "  - NEVER include protected essential-bound keys (min_confidence, max_budget_fraction, "
            "max_rolling_surprise, max_sandbox_error_rate, essential_bounds, bounds).\n"
            "  - Prefer NO imports at all in tool_source/evaluator_source (only math/statistics/collections "
            "are allowed; NEVER import os/sys/socket/subprocess/io/json/re/random/typing/functools).\n"
            "  - NEVER use eval/exec/open/getattr/setattr/hasattr/globals/locals/format_map/dunders (__*__) "
            "or class/attribute definitions starting with '_'."
        )
    else:
        sys_msg = (
            "You are proposing a bounded hyperparameter mutation for a Hegemon active-inference "
            "cognitive harness. Reply ONLY with a JSON object containing optional keys "
            "'hegemon_params' and 'memory_params' with numeric/bool overrides. NEVER include "
            "protected essential-bound keys."
        )

    user_payload: dict[str, Any] = {
        "stress_reasons": list(stress_reasons),
        "violations": list(violations),
        "rolling_metrics": rolling_metrics,
        "current": current_config,
    }
    if focus_hint:
        user_payload["mutation_focus"] = str(focus_hint)
    if curriculum_stage:
        user_payload["curriculum_stage"] = dict(curriculum_stage)
    if current_tool_source:
        user_payload["current_tool_source"] = str(current_tool_source)[:2500]
    if pareto_summary:
        user_payload["pareto_frontier"] = list(pareto_summary)[:5]
    if recent_episodes:
        user_payload["recent_dev_episodes"] = list(recent_episodes)[:8]
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": json.dumps(user_payload, indent=2, sort_keys=True)},
    ]


__all__ = [
    "HEGEMON_EVALUATOR_TEMPLATES",
    "HEGEMON_PROMPT_TEMPLATES",
    "HEGEMON_TOOL_TEMPLATES",
    "HegemonParams",
    "LoadedHegemonHarness",
    "build_hegemon_strategy_synthesis_messages",
    "load_hegemon_harness",
    "serialize_hegemon_harness",
    "validate_hegemon_code_artifact",
]
