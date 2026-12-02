"""Terminal renderer plus optional Matplotlib board export."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from ..core.constants import BOARD_SIZE, WALL_GRID_SIZE
from ..core.state import State


def _v_blocked(v_walls: np.ndarray, r: int, boundary: int) -> bool:
    """True if the horizontal edge (r, boundary)-(r, boundary+1) is walled."""
    return bool(
        (r < WALL_GRID_SIZE and v_walls[r, boundary])
        or (r > 0 and v_walls[r - 1, boundary])
    )


def _h_blocked(h_walls: np.ndarray, boundary: int, c: int) -> bool:
    """True if the vertical edge (boundary, c)-(boundary+1, c) is walled."""
    return bool(
        (c < WALL_GRID_SIZE and h_walls[boundary, c])
        or (c > 0 and h_walls[boundary, c - 1])
    )


def render_ascii(source: State | object, show_header: bool = True) -> str:
    """Render a Unicode board with box-drawing walls.

    ``source`` may be a :class:`State` or anything with a ``.state`` attribute
    (e.g. :class:`BlocadeEngine`).
    """
    state = source.state if hasattr(source, "state") and not isinstance(source, State) else source
    assert isinstance(state, State)

    p0 = tuple(int(x) for x in state.pos[0])
    p1 = tuple(int(x) for x in state.pos[1])
    h = state.h_walls
    v = state.v_walls

    lines: list[str] = []
    if show_header:
        lines.append(
            f"G walls={int(state.walls_left[0])}  R walls={int(state.walls_left[1])}  "
            f"ply={state.ply}  to_move={'G' if state.current_player == 0 else 'R'}"
        )
    lines.append("    " + " ".join(str(c) for c in range(BOARD_SIZE)))

    for r in range(BOARD_SIZE):
        row = f"{r:2d}  "
        for c in range(BOARD_SIZE):
            cell = "."
            if (r, c) == p0:
                cell = "G"
            elif (r, c) == p1:
                cell = "R"
            row += f" {cell} "
            if c < BOARD_SIZE - 1:
                row += "│" if _v_blocked(v, r, c) else " "
        lines.append(row)

        if r < BOARD_SIZE - 1:
            wall_line = "    "
            for c in range(BOARD_SIZE):
                wall_line += "───" if _h_blocked(h, r, c) else "   "
                if c < BOARD_SIZE - 1:
                    wall_line += "│" if v[r, c] else " "
            lines.append(wall_line)

    if state.done:
        if state.winner == 0:
            lines.append("Result: G wins")
        elif state.winner == 1:
            lines.append("Result: R wins")
        else:
            lines.append("Result: draw")
    return "\n".join(lines)


def render_matplotlib(source: State | object, path: str | None = None, show: bool = False):
    """Optional Matplotlib rendering.  Returns the ``(fig, ax)`` pair."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Rectangle
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("matplotlib is required for render_matplotlib") from exc

    state = source.state if hasattr(source, "state") and not isinstance(source, State) else source
    assert isinstance(state, State)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(0, BOARD_SIZE)
    ax.set_ylim(0, BOARD_SIZE)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks(range(BOARD_SIZE + 1))
    ax.set_yticks(range(BOARD_SIZE + 1))
    ax.grid(color="#d0d0d0", linewidth=0.6)
    ax.set_title(
        f"Blocade - {'G' if state.current_player == 0 else 'R'} to move, "
        f"ply {state.ply}"
    )

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if (r + c) % 2 == 0:
                ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#f5e9d0", edgecolor="none", zorder=0))

    wall_color = "#8a5a2b"
    h = state.h_walls
    v = state.v_walls
    for wr in range(WALL_GRID_SIZE):
        for wc in range(WALL_GRID_SIZE):
            if h[wr, wc]:
                ax.plot([wc, wc + 2], [wr + 1, wr + 1], color=wall_color, linewidth=7,
                        solid_capstyle="round", zorder=3)
            if v[wr, wc]:
                ax.plot([wc + 1, wc + 1], [wr, wr + 2], color=wall_color, linewidth=7,
                        solid_capstyle="round", zorder=3)

    for player, color, label in ((0, "#2e9e4f", "G"), (1, "#d64545", "R")):
        r, c = state.pos[player]
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.34, facecolor=color, edgecolor="white",
                            linewidth=2, zorder=4))
        ax.text(c + 0.5, r + 0.5, label, ha="center", va="center", color="white",
                fontsize=13, fontweight="bold", zorder=5)

    if state.done:
        result = "draw" if state.winner < 0 else ("G wins" if state.winner == 0 else "R wins")
        ax.set_xlabel(result)

    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140)
    if show:  # pragma: no cover - interactive
        plt.show()
    return fig, ax


def render_game(actions: Iterable[int]) -> str:  # pragma: no cover - convenience
    """Replay global actions and return the final ASCII board."""
    from ..core.engine import BlocadeEngine

    engine = BlocadeEngine()
    for action in actions:
        if engine.state.done:
            break
        engine.apply(int(action))
    return render_ascii(engine)


__all__ = ["render_ascii", "render_matplotlib", "render_game"]
