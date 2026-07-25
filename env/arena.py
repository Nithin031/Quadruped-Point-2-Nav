"""A bounded arena for point navigation.

The stock ``robots/go1.xml`` scene is an infinite plane, which is fine for
velocity tracking but useless for "navigate inside a 10 x 10 area": there is no
boundary to sample goals within, nothing to keep the robot inside, and no visual
reference in the viewer.

This module adds one at load time. :func:`build_arena_xml` reads the base MJCF,
injects four wall boxes and a goal marker into the worldbody, rewrites
``meshdir`` to an absolute path so the generated file can live anywhere, and
writes it to a temporary XML that the env loads instead. Nothing on disk in the
original project is touched.

:class:`Arena` then owns the geometry questions: is this point inside, where do
I sample a goal, which grid cell is this. It supports two flavours of "10 x 10":

* **Continuous** (``grid_cells=0``): a 10 m x 10 m area, goals anywhere inside.
* **Grid** (``grid_cells=10``): a 10 x 10 lattice of 1 m cells, goals snapped to
  cell centres. Use this if you want discrete waypoints, a planner on top, or
  reproducible evaluation over a fixed set of targets.
"""
from __future__ import annotations

import math
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


@dataclass
class ArenaConfig:
    """Geometry and behaviour of the bounded navigation area."""

    # Full extent in metres. (10, 10) means x and y both span [-5, +5].
    size_x: float = 10.0
    size_y: float = 10.0
    center: tuple[float, float] = (0.0, 0.0)

    # --- walls ---------------------------------------------------------
    walls: bool = True
    wall_height: float = 0.5
    wall_thickness: float = 0.1

    # --- sampling ------------------------------------------------------
    # Goals stay at least this far from the boundary, so the robot never has to
    # park with its nose against a wall.
    goal_margin: float = 0.75
    # Spawn point stays this far from the boundary.
    spawn_margin: float = 1.0
    randomize_spawn: bool = True
    randomize_spawn_yaw: bool = True
    # Minimum straight-line distance between spawn and goal, so an episode is
    # never trivially already-solved.
    min_goal_separation: float = 1.5

    # --- grid mode -----------------------------------------------------
    # 0 disables snapping; 10 gives a 10 x 10 lattice of cell centres.
    grid_cells: int = 0

    # --- termination ---------------------------------------------------
    # End the episode if the trunk gets this far past the boundary. With walls
    # enabled this should almost never fire; it is the safety net for the
    # walls-off configuration.
    terminate_out_of_bounds: bool = True
    out_of_bounds_margin: float = 0.5

    # --- visuals -------------------------------------------------------
    show_goal_marker: bool = True

    @property
    def half(self) -> np.ndarray:
        """Half-extents ``(hx, hy)`` in metres."""
        return np.array([self.size_x / 2.0, self.size_y / 2.0])

    @property
    def center_xy(self) -> np.ndarray:
        """Arena centre as a ``(2,)`` array."""
        return np.asarray(self.center, dtype=np.float64)


# ---------------------------------------------------------------------------
# MJCF generation
# ---------------------------------------------------------------------------
def add_goal_marker(
    worldbody: ET.Element,
    tolerance_radius: float = 0.25,
    pole_height: float = 1.1,
) -> None:
    """Append a flag marking the goal to a ``<worldbody>`` element.

    The flag is four sites:

    * ``goal_zone``   - a translucent disc on the ground whose radius *is* the
      arrival tolerance, so you can see the exact region that counts as success,
    * ``goal_pole``   - a thin vertical pole,
    * ``goal_banner`` - a box hanging off the top of the pole, the part actually
      visible from across a 10 m arena, and
    * ``goal_finial`` - a small sphere capping the pole.

    Sites never participate in collision, so the flag cannot be knocked over,
    walked into, or perturb a single physics result. The env keeps the whole
    assembly on the target by writing ``model.site_pos`` each control step, and
    recolours the banner green on success.

    Args:
        worldbody: The ``<worldbody>`` element to append to.
        tolerance_radius: Arrival radius in metres; sets the ground disc size.
        pole_height: Height of the flagpole in metres.
    """
    banner_w, banner_h = 0.34, 0.22
    top = pole_height
    sites = [
        # name, type, pos, size, rgba
        ("goal_zone", "cylinder", (0.0, 0.0, 0.005),
         (tolerance_radius, 0.005), "0.95 0.25 0.20 0.30"),
        ("goal_pole", "cylinder", (0.0, 0.0, pole_height / 2.0),
         (0.018, pole_height / 2.0), "0.92 0.92 0.92 1.0"),
        ("goal_banner", "box", (banner_w / 2.0, 0.0, top - banner_h / 2.0 - 0.03),
         (banner_w / 2.0, 0.004, banner_h / 2.0), "0.95 0.20 0.15 1.0"),
        ("goal_finial", "sphere", (0.0, 0.0, top),
         (0.035, 0.0), "1.0 0.82 0.10 1.0"),
    ]
    for name, kind, pos, size, rgba in sites:
        attrs = {
            "name": name,
            "type": kind,
            "pos": " ".join(f"{v:.4f}" for v in pos),
            "rgba": rgba,
        }
        if kind == "sphere":
            attrs["size"] = f"{size[0]:.4f}"
        elif kind == "box":
            attrs["size"] = " ".join(f"{v:.4f}" for v in size)
        else:
            attrs["size"] = f"{size[0]:.4f} {size[1]:.4f}"
        ET.SubElement(worldbody, "site", attrs)


# Every site name written by :func:`add_goal_marker`, in creation order.
GOAL_MARKER_SITES = ("goal_zone", "goal_pole", "goal_banner", "goal_finial")

# Banner colours: red while the flag is unclaimed, green once reached.
GOAL_COLOR_PENDING = (0.95, 0.20, 0.15, 1.0)
GOAL_COLOR_REACHED = (0.15, 0.85, 0.35, 1.0)


def build_scene_xml(
    base_xml_path: str,
    arena_cfg: ArenaConfig | None = None,
    goal_marker: bool = True,
    out_path: str | None = None,
    tolerance_radius: float = 0.25,
) -> str:
    """Write a copy of ``base_xml_path`` with arena walls and/or a goal marker.

    Both additions are independent: you can have a marker on the stock infinite
    plane, walls with no marker, or either alone. If neither is requested the
    original path is returned unchanged, so nothing is generated needlessly.

    Args:
        base_xml_path: The stock robot/scene MJCF.
        arena_cfg: Arena configuration, or ``None`` for no walls.
        goal_marker: Inject the goal flag.
        out_path: Where to write. Defaults to a temporary file.
        tolerance_radius: Arrival radius, drawn as the flag's ground disc.

    Returns:
        Path to the generated MJCF, or ``base_xml_path`` if nothing was added.

    Raises:
        ValueError: If the base MJCF has no ``<worldbody>``.
    """
    want_walls = arena_cfg is not None and arena_cfg.walls
    if not want_walls and not goal_marker:
        return base_xml_path

    base_dir = os.path.dirname(os.path.abspath(base_xml_path))
    tree = ET.parse(base_xml_path)
    root = tree.getroot()

    # The generated file may live outside the original directory, so make every
    # asset lookup absolute rather than relative to the XML location.
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("meshdir"):
        compiler.set("meshdir", os.path.join(base_dir, compiler.get("meshdir")))
    if compiler is not None and compiler.get("texturedir"):
        compiler.set("texturedir", os.path.join(base_dir, compiler.get("texturedir")))

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"{base_xml_path} has no <worldbody> to add the scene to.")

    if want_walls:
        cx, cy = arena_cfg.center
        hx, hy = arena_cfg.half
        t, h = arena_cfg.wall_thickness, arena_cfg.wall_height
        # Four boxes forming a closed rectangle. The y-walls are extended by the
        # thickness so the corners meet cleanly with no gap.
        walls = [
            ("wall_xp", (cx + hx + t, cy, h / 2.0), (t, hy + 2 * t, h / 2.0)),
            ("wall_xn", (cx - hx - t, cy, h / 2.0), (t, hy + 2 * t, h / 2.0)),
            ("wall_yp", (cx, cy + hy + t, h / 2.0), (hx, t, h / 2.0)),
            ("wall_yn", (cx, cy - hy - t, h / 2.0), (hx, t, h / 2.0)),
        ]
        for name, pos, size in walls:
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": name,
                    "type": "box",
                    "pos": " ".join(f"{v:.4f}" for v in pos),
                    "size": " ".join(f"{v:.4f}" for v in size),
                    "rgba": "0.35 0.38 0.42 0.35",
                    "condim": "3",
                    "friction": "0.6 0.02 0.01",
                },
            )

    if goal_marker:
        add_goal_marker(worldbody, tolerance_radius=tolerance_radius)

    if out_path is None:
        handle, out_path = tempfile.mkstemp(prefix="go1_scene_", suffix=".xml")
        os.close(handle)
    tree.write(out_path, encoding="unicode", xml_declaration=False)
    return out_path


def build_arena_xml(base_xml_path: str, cfg: ArenaConfig, out_path: str | None = None) -> str:
    """Backwards-compatible wrapper around :func:`build_scene_xml`."""
    return build_scene_xml(base_xml_path, cfg, cfg.show_goal_marker, out_path)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
class Arena:
    """Bounds queries, point sampling and grid indexing for the arena.

    Args:
        cfg: Arena configuration.
    """

    def __init__(self, cfg: ArenaConfig) -> None:
        self.cfg = cfg

    # -- bounds --------------------------------------------------------
    def contains(self, xy: np.ndarray, margin: float = 0.0) -> bool:
        """True if ``xy`` lies inside the arena shrunk by ``margin``."""
        d = np.abs(np.asarray(xy, dtype=np.float64)[:2] - self.cfg.center_xy)
        return bool(np.all(d <= self.cfg.half - margin))

    def out_of_bounds(self, xy: np.ndarray) -> bool:
        """True if ``xy`` has escaped past ``out_of_bounds_margin``."""
        d = np.abs(np.asarray(xy, dtype=np.float64)[:2] - self.cfg.center_xy)
        return bool(np.any(d > self.cfg.half + self.cfg.out_of_bounds_margin))

    def clamp(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Return ``xy`` projected into the arena shrunk by ``margin``."""
        lo = self.cfg.center_xy - (self.cfg.half - margin)
        hi = self.cfg.center_xy + (self.cfg.half - margin)
        return np.clip(np.asarray(xy, dtype=np.float64)[:2], lo, hi)

    def distance_to_wall(self, xy: np.ndarray) -> float:
        """Shortest distance from ``xy`` to the boundary (negative if outside)."""
        d = np.abs(np.asarray(xy, dtype=np.float64)[:2] - self.cfg.center_xy)
        return float(np.min(self.cfg.half - d))

    # -- sampling ------------------------------------------------------
    def sample_point(self, rng: np.random.Generator, margin: float = 0.0) -> np.ndarray:
        """Uniformly sample a point inside the arena shrunk by ``margin``."""
        half = np.maximum(self.cfg.half - margin, 1e-3)
        point = self.cfg.center_xy + rng.uniform(-half, half)
        return self.snap(point) if self.cfg.grid_cells > 0 else point

    def sample_goal(
        self,
        rng: np.random.Generator,
        away_from: np.ndarray,
        level: float = 1.0,
        max_tries: int = 32,
    ) -> np.ndarray:
        """Sample a goal inside the arena, far enough from ``away_from``.

        The curriculum shrinks the sampling radius around ``away_from`` at low
        levels, so early goals are nearby, then widens to the whole arena.

        Args:
            rng: Random generator.
            away_from: ``(2,)`` point the goal must not sit on top of - normally
                the robot's current position.
            level: Curriculum level in ``[0, 1]``.
            max_tries: Rejection-sampling budget before falling back to the
                farthest of the rejected candidates.

        Returns:
            A ``(2,)`` world-frame goal.
        """
        cfg = self.cfg
        away_from = np.asarray(away_from, dtype=np.float64)[:2]
        # At level 0 sample within a quarter of the arena diagonal; at level 1
        # anywhere inside.
        diagonal = float(np.linalg.norm(2.0 * cfg.half))
        radius = diagonal * (0.25 + 0.75 * float(np.clip(level, 0.0, 1.0)))

        best, best_sep = None, -1.0
        for _ in range(max_tries):
            angle = rng.uniform(-math.pi, math.pi)
            r = radius * math.sqrt(rng.random())  # uniform over the disc
            candidate = away_from + r * np.array([math.cos(angle), math.sin(angle)])
            candidate = self.clamp(candidate, cfg.goal_margin)
            if cfg.grid_cells > 0:
                candidate = self.snap(candidate)
            separation = float(np.linalg.norm(candidate - away_from))
            if separation >= cfg.min_goal_separation:
                return candidate
            if separation > best_sep:
                best, best_sep = candidate, separation
        # Degenerate case (tiny arena, huge separation requirement): take the
        # farthest candidate we saw rather than looping forever.
        return best if best is not None else self.clamp(away_from, cfg.goal_margin)

    # -- grid ----------------------------------------------------------
    @property
    def cell_size(self) -> np.ndarray:
        """Size of one grid cell in metres, or the arena size if grid is off."""
        n = max(1, self.cfg.grid_cells)
        return np.array([self.cfg.size_x / n, self.cfg.size_y / n])

    def cell_center(self, i: int, j: int) -> np.ndarray:
        """World position of the centre of grid cell ``(i, j)``, zero-indexed."""
        n = self.cfg.grid_cells
        if n <= 0:
            raise ValueError("cell_center requires grid_cells > 0")
        size = self.cell_size
        origin = self.cfg.center_xy - self.cfg.half
        return origin + (np.array([i, j], dtype=np.float64) + 0.5) * size

    def cell_index(self, xy: np.ndarray) -> tuple[int, int]:
        """Grid cell containing ``xy``, clamped to the arena."""
        n = self.cfg.grid_cells
        if n <= 0:
            raise ValueError("cell_index requires grid_cells > 0")
        origin = self.cfg.center_xy - self.cfg.half
        idx = np.floor((np.asarray(xy, dtype=np.float64)[:2] - origin) / self.cell_size)
        idx = np.clip(idx, 0, n - 1).astype(int)
        return int(idx[0]), int(idx[1])

    def snap(self, xy: np.ndarray) -> np.ndarray:
        """Snap ``xy`` to the centre of its grid cell (identity if grid is off)."""
        if self.cfg.grid_cells <= 0:
            return np.asarray(xy, dtype=np.float64)[:2].copy()
        return self.cell_center(*self.cell_index(xy))

    def all_cell_centers(self) -> np.ndarray:
        """``(grid_cells**2, 2)`` array of every cell centre, row-major in x."""
        n = self.cfg.grid_cells
        if n <= 0:
            raise ValueError("all_cell_centers requires grid_cells > 0")
        return np.array([self.cell_center(i, j) for i in range(n) for j in range(n)])
