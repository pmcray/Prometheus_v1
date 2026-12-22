"""Real Transformer baselines & equal-budget interactive LLM arm for ARC-AGI-3 (G1).

Provides TWO real transformer baselines (zero heuristic faking):
  1. :class:`InteractiveArc3LLMArm` — equal-budget, multi-turn interactive
     tool-using LLM arm (for vLLM Qwen3-8B / 27B–32B on Colab GPU or mock tests)
     with exact token and wall-clock accounting.
  2. :class:`Arc3AutoregressiveTransformer` — real PyTorch multi-head causal
     Transformer (``nn.TransformerEncoder`` with causal attention mask) trained
     via behavioral cloning on expert optimal trajectories from training games,
     then evaluated both in-distribution (fixed colors/controls) and on
     out-of-distribution unknown-rule games (permuted colors/controls + mid-run
     control shifts).
"""

from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

from ..harness.client import ModelClient
from .blanket import ARC3_ACTIONS, Arc3EnvView, Arc3Frame, RestrictedArc3Env
from .games import ARC3_FAMILIES, Arc3Game


def _optimal_action_trajectory(game: Arc3Game) -> list[tuple[Arc3Frame, str]]:
    """Extract an optimal ``[(frame, action), ...]`` trajectory for supervised BC training."""
    # Run exact BFS storing parent pointers on a fresh deterministic game copy
    g_copy = Arc3Game(
        game.seed,
        family=game.family,
        permute_colors=game.permute_colors,
        permute_controls=game.permute_controls,
        max_steps=game.max_steps,
    )
    start_state = (
        g_copy._avatar,
        g_copy._box,
        g_copy._door_open,
        g_copy._cycle_state,
        g_copy._control_shifted,
    )
    q: deque[tuple[Any, ...]] = deque([start_state])
    parent: dict[tuple[Any, ...], tuple[tuple[Any, ...] | None, str | None]] = {
        start_state: (None, None)
    }
    orig_controls = dict(g_copy._controls)
    goal_state = None

    while q:
        st = q.popleft()
        av, bx, d_open, cyc, shifted = st
        if av == g_copy._goal:
            goal_state = st
            break
        ctrls = (
            {k: (-dr, -dc) for k, (dr, dc) in orig_controls.items()}
            if shifted
            else orig_controls
        )
        for act in g_copy.available_actions:
            n_av, n_bx, n_open, n_cyc, n_sh = av, bx, d_open, cyc, shifted
            if act == "ACTION5":
                if g_copy._switch is not None and n_av == g_copy._switch:
                    if g_copy.family == "color_cycle_lock" and not n_open:
                        n_cyc += 1
                        if n_cyc >= g_copy._cycle_target:
                            n_open = True
                    elif not n_open:
                        n_open = True
                        if g_copy.family == "rule_shift_arena" and not n_sh:
                            n_sh = True
            else:
                dr, dc = ctrls[act]
                nxt = (n_av[0] + dr, n_av[1] + dc)
                blocked = (nxt in g_copy._walls) or (
                    g_copy._door is not None and not n_open and nxt == g_copy._door
                )
                if n_bx is not None and nxt == n_bx:
                    bn = (n_bx[0] + dr, n_bx[1] + dc)
                    bn_blocked = (
                        (bn in g_copy._walls)
                        or (g_copy._door is not None and not n_open and bn == g_copy._door)
                        or (bn == g_copy._goal)
                    )
                    if not bn_blocked:
                        n_bx = bn
                        n_av = nxt
                        if g_copy._pad is not None and n_bx == g_copy._pad:
                            n_open = True
                elif not blocked:
                    n_av = nxt
                    if n_av in g_copy._ice:
                        guard = 0
                        while n_av in g_copy._ice and guard < 10:
                            guard += 1
                            sn = (n_av[0] + dr, n_av[1] + dc)
                            if (sn in g_copy._walls) or (
                                g_copy._door is not None and not n_open and sn == g_copy._door
                            ):
                                break
                            n_av = sn
                            if n_av == g_copy._goal:
                                break
                    if n_av in g_copy._portals:
                        n_av = g_copy._portals[n_av]
                    if (
                        g_copy.family in ("switch_door", "rule_shift_arena")
                        and g_copy._switch is not None
                        and n_av == g_copy._switch
                        and not n_open
                    ):
                        n_open = True
                        if g_copy.family == "rule_shift_arena":
                            n_sh = True
            nst = (n_av, n_bx, n_open, n_cyc, n_sh)
            if nst not in parent:
                parent[nst] = (st, act)
                q.append(nst)

    if goal_state is None:
        return []
    actions: list[str] = []
    cur: tuple[Any, ...] | None = goal_state
    while cur is not None:
        prev_st, act = parent[cur]
        if act is not None:
            actions.append(act)
        cur = prev_st
    actions.reverse()

    # Roll out actions on fresh game to capture exact frames
    replay_game = Arc3Game(
        game.seed,
        family=game.family,
        permute_colors=game.permute_colors,
        permute_controls=game.permute_controls,
        max_steps=game.max_steps,
    )
    traj: list[tuple[Arc3Frame, str]] = []
    for act in actions:
        fr = replay_game.render_frame()
        traj.append((fr, act))
        replay_game.step(act)
    return traj


class InteractiveArc3LLMArm:
    """Equal-budget multi-turn interactive LLM Transformer baseline for ARC-AGI-3."""

    def __init__(self, client: ModelClient) -> None:
        self.client = client

    def play(self, env: Arc3EnvView) -> dict[str, Any]:
        t0 = time.perf_counter()
        frame = env.observe()
        history: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        parse_errors = 0

        sys_prompt = (
            "You are playing an interactive 2D grid game (ARC-AGI-3) with unknown rules. "
            "Colors 0..9 represent unknown objects (floor, walls, avatar, switches, doors, "
            "boxes, pads, portals, ice, goal) and ACTION1..ACTION4 map to unknown movement "
            "directions while ACTION5 is interact/toggle. Rules may shift mid-episode. "
            'Reply ONLY with JSON: {"action": "ACTION1"|"ACTION2"|"ACTION3"|"ACTION4"|"ACTION5"}.'
        )

        while not frame.done:
            hist_txt = "\n".join(history[-12:]) if history else "(none)"
            user_prompt = (
                f"Step {frame.step}/{frame.max_steps}. Last action changed grid: {frame.frame_changed}.\n"
                f"Current grid:\n{frame.to_ascii()}\n\n"
                f"Recent actions:\n{hist_txt}\n"
                "Choose your next action."
            )
            chosen = ARC3_ACTIONS[frame.step % len(ARC3_ACTIONS)]
            try:
                raw = self.client.chat_json(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ]
                )
                usage = getattr(self.client, "last_usage", None)
                if isinstance(usage, dict):
                    prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                    completion_tokens += int(usage.get("completion_tokens", 0) or 0)
                if isinstance(raw, dict):
                    act = str(raw.get("action") or "").strip().upper()
                    if act in frame.available_actions:
                        chosen = act
                    else:
                        parse_errors += 1
                else:
                    parse_errors += 1
            except Exception:
                parse_errors += 1

            frame = env.step(chosen)
            history.append(f"step {frame.step}: {chosen} -> changed={frame.frame_changed}")

        return {
            "won": bool(frame.won),
            "steps": int(frame.step),
            "max_steps": int(frame.max_steps),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "parse_errors": parse_errors,
            "wall_clock_s": round(time.perf_counter() - t0, 4),
        }


@dataclass
class Arc3TransformerStats:
    n_params: int
    d_model: int
    n_heads: int
    n_layers: int
    train_episodes: int
    train_transitions: int
    train_epochs: int
    train_final_loss: float
    train_wall_s: float


class Arc3AutoregressiveTransformer:
    """Real PyTorch multi-head causal Transformer policy for ARC-AGI-3 (G1).

    Processes a causal sequence of ``(flattened_grid_embedding + prev_action_embedding)``
    tokens through stacked ``nn.TransformerEncoderLayer`` blocks with a strict
    causal attention mask to predict the next action logits autoregressively.
    """

    def __init__(
        self,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        context_len: int = 16,
        seed: int = 0,
    ) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(int(seed))
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.context_len = int(context_len)
        self.seed = int(seed)
        self._action_to_idx = {a: i for i, a in enumerate(ARC3_ACTIONS)}
        self.forward_passes = 0

        # Grid is 7x7 with 10 colors (0..9) -> 49 * 10 = 490 one-hot + 6 prev-action one-hot
        in_dim = 49 * 10 + 6

        class _CausalTransformerPolicy(nn.Module):
            def __init__(self, in_d: int, dm: int, nh: int, nl: int, ctx: int) -> None:
                super().__init__()
                self.proj = nn.Linear(in_d, dm)
                self.pos_emb = nn.Embedding(ctx, dm)
                layer = nn.TransformerEncoderLayer(
                    d_model=dm,
                    nhead=nh,
                    dim_feedforward=dm * 2,
                    dropout=0.0,
                    batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=nl)
                self.head = nn.Linear(dm, len(ARC3_ACTIONS))

            def forward(self, x: Any) -> Any:
                # x: (B, T, in_dim)
                bsz, seq_len, _ = x.shape
                pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, seq_len)
                h = self.proj(x) + self.pos_emb(pos)
                mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
                out = self.encoder(h, mask=mask, is_causal=True)
                return self.head(out)

        self.model = _CausalTransformerPolicy(in_dim, self.d_model, self.n_heads, self.n_layers, self.context_len)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.train_stats: Arc3TransformerStats | None = None

    def _encode_step(self, grid: tuple[tuple[int, ...], ...], prev_act_idx: int) -> list[float]:
        vec = [0.0] * (49 * 10 + 6)
        idx = 0
        for r in range(7):
            for c in range(7):
                col = int(grid[r][c])
                if 0 <= col < 10:
                    vec[idx + col] = 1.0
                idx += 10
        vec[490 + max(0, min(5, prev_act_idx))] = 1.0
        return vec

    def fit_on_games(
        self,
        train_games: Sequence[Arc3Game],
        *,
        epochs: int = 25,
        lr: float = 3e-3,
        batch_size: int = 32,
    ) -> Arc3TransformerStats:
        """Train causal Transformer via supervised behavioral cloning on expert trajectories."""
        import torch
        import torch.nn as nn

        t0 = time.perf_counter()
        seqs_x: list[list[list[float]]] = []
        seqs_y: list[list[int]] = []
        total_trans = 0

        for g in train_games:
            traj = _optimal_action_trajectory(g)
            if not traj:
                continue
            prev_idx = 5  # BOS token
            step_vecs: list[list[float]] = []
            targets: list[int] = []
            for fr, act in traj:
                step_vecs.append(self._encode_step(fr.grid, prev_idx))
                a_idx = self._action_to_idx[act]
                targets.append(a_idx)
                prev_idx = a_idx
                total_trans += 1
            # Chunk into context_len windows (padded with -100 ignore_index)
            for start in range(0, len(step_vecs), self.context_len):
                wx = step_vecs[start : start + self.context_len]
                wy = targets[start : start + self.context_len]
                while len(wx) < self.context_len:
                    wx.append([0.0] * (49 * 10 + 6))
                    wy.append(-100)
                seqs_x.append(wx)
                seqs_y.append(wy)

        x_tensor = torch.tensor(seqs_x, dtype=torch.float32)
        y_tensor = torch.tensor(seqs_y, dtype=torch.long)

        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        self.model.train()
        final_loss = 0.0
        n_samples = len(seqs_x)
        rng = random.Random(self.seed)

        for _ in range(int(epochs)):
            order = list(range(n_samples))
            rng.shuffle(order)
            ep_loss = 0.0
            n_batches = 0
            for i in range(0, n_samples, batch_size):
                batch_idx = order[i : i + batch_size]
                bx = x_tensor[batch_idx]
                by = y_tensor[batch_idx]
                opt.zero_grad()
                logits = self.model(bx)
                loss = loss_fn(logits.reshape(-1, len(ARC3_ACTIONS)), by.reshape(-1))
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                n_batches += 1
            final_loss = ep_loss / max(1, n_batches)

        self.model.eval()
        self.train_stats = Arc3TransformerStats(
            n_params=self.n_params,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            train_episodes=len(train_games),
            train_transitions=total_trans,
            train_epochs=int(epochs),
            train_final_loss=round(final_loss, 4),
            train_wall_s=round(time.perf_counter() - t0, 3),
        )
        return self.train_stats

    def play(self, env: Arc3EnvView, *, deterministic: bool = True, rng_seed: int = 0) -> dict[str, Any]:
        import torch

        t0 = time.perf_counter()
        self.model.eval()
        frame = env.observe()
        history_vecs: list[list[float]] = []
        prev_idx = 5  # BOS
        rng = random.Random(int(rng_seed))
        passes = 0

        with torch.no_grad():
            while not frame.done:
                history_vecs.append(self._encode_step(frame.grid, prev_idx))
                window = history_vecs[-self.context_len :]
                x = torch.tensor([window], dtype=torch.float32)
                logits = self.model(x)[0, -1]
                passes += 1
                self.forward_passes += 1
                if deterministic:
                    a_idx = int(torch.argmax(logits).item())
                else:
                    probs = torch.softmax(logits, dim=-1).tolist()
                    r = rng.random()
                    acc = 0.0
                    a_idx = len(ARC3_ACTIONS) - 1
                    for i, p in enumerate(probs):
                        acc += p
                        if r <= acc:
                            a_idx = i
                            break
                act = ARC3_ACTIONS[a_idx]
                prev_idx = a_idx
                frame = env.step(act)

        return {
            "won": bool(frame.won),
            "steps": int(frame.step),
            "max_steps": int(frame.max_steps),
            "forward_passes": passes,
            "wall_clock_s": round(time.perf_counter() - t0, 4),
        }


__all__ = [
    "Arc3AutoregressiveTransformer",
    "Arc3TransformerStats",
    "InteractiveArc3LLMArm",
]
