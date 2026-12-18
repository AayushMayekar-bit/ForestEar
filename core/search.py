"""Graph search algorithms (BFS, UCS, A*) on the 20x20 ForestEar terrain grid."""

from __future__ import annotations

from collections import deque
import heapq
import math
from typing import Any

GridCoord = tuple[int, int]

DEFAULT_TERRAIN_COSTS: dict[int, int] = {
    0: 1,   # open
    1: 3,   # dense_forest
    2: 5,   # hill
    3: 10,  # river
}

_DIRECTIONS: tuple[GridCoord, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_ETA_MINUTES_PER_COST = 1.5


def _reconstruct_path(
    came_from: dict[GridCoord, GridCoord | None], goal: GridCoord
) -> list[GridCoord]:
    path: list[GridCoord] = []
    curr: GridCoord | None = goal
    while curr is not None:
        path.append(curr)
        curr = came_from[curr]
    path.reverse()
    return path


def _path_terrain_cost(
    grid: list[list[int]], path: list[GridCoord], costs: dict[int, int]
) -> int:
    if len(path) <= 1:
        return 0
    return sum(costs.get(int(grid[r][c]), 1) for r, c in path[1:])


def _heuristic(a: GridCoord, b: GridCoord, kind: str) -> float:
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    if kind.lower() == "euclidean":
        return math.hypot(dr, dc)
    return float(dr + dc)


def _neighbors(coord: GridCoord, rows: int, cols: int) -> list[GridCoord]:
    r, c = coord
    out: list[GridCoord] = []
    for dr, dc in _DIRECTIONS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            out.append((nr, nc))
    return out


def _build_result(
    *,
    algorithm: str,
    heuristic: str | None,
    path: list[GridCoord],
    explored: list[GridCoord],
    total_cost: int,
    status: str = "ok",
) -> dict[str, Any]:
    steps = max(0, len(path) - 1)
    return {
        "status": status,
        "algorithm": algorithm,
        "heuristic": heuristic,
        "path": path,
        "explored": explored,
        "total_cost": total_cost,
        "steps": steps,
        "cells_expanded": len(explored),
        "eta_minutes": round(total_cost * _ETA_MINUTES_PER_COST, 1),
    }


def bfs_search(
    grid: list[list[int]],
    start: GridCoord,
    goal: GridCoord,
    terrain_costs: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Breadth-First Search minimizing step count while ignoring terrain weights."""
    costs = terrain_costs or DEFAULT_TERRAIN_COSTS
    rows, cols = len(grid), len(grid[0])

    queue: deque[GridCoord] = deque([start])
    came_from: dict[GridCoord, GridCoord | None] = {start: None}
    explored: list[GridCoord] = []

    while queue:
        current = queue.popleft()
        explored.append(current)
        if current == goal:
            path = _reconstruct_path(came_from, goal)
            total_cost = _path_terrain_cost(grid, path, costs)
            return _build_result(
                algorithm="BFS",
                heuristic=None,
                path=path,
                explored=explored,
                total_cost=total_cost,
            )

        for nxt in _neighbors(current, rows, cols):
            if nxt not in came_from:
                came_from[nxt] = current
                queue.append(nxt)

    return _build_result(
        algorithm="BFS",
        heuristic=None,
        path=[],
        explored=explored,
        total_cost=0,
        status="no_path",
    )


def ucs_search(
    grid: list[list[int]],
    start: GridCoord,
    goal: GridCoord,
    terrain_costs: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Uniform Cost Search (Dijkstra) minimizing cumulative terrain movement cost."""
    costs = terrain_costs or DEFAULT_TERRAIN_COSTS
    rows, cols = len(grid), len(grid[0])

    tie_breaker = 0
    heap: list[tuple[int, int, GridCoord]] = [(0, tie_breaker, start)]
    best_cost: dict[GridCoord, int] = {start: 0}
    came_from: dict[GridCoord, GridCoord | None] = {start: None}
    explored: list[GridCoord] = []
    closed: set[GridCoord] = set()

    while heap:
        curr_cost, _, current = heapq.heappop(heap)
        if current in closed:
            continue
        closed.add(current)
        explored.append(current)

        if current == goal:
            path = _reconstruct_path(came_from, goal)
            return _build_result(
                algorithm="Uniform Cost Search",
                heuristic=None,
                path=path,
                explored=explored,
                total_cost=curr_cost,
            )

        for nxt in _neighbors(current, rows, cols):
            if nxt in closed:
                continue
            step_cost = costs.get(int(grid[nxt[0]][nxt[1]]), 1)
            new_cost = curr_cost + step_cost
            if new_cost < best_cost.get(nxt, 10**9):
                best_cost[nxt] = new_cost
                came_from[nxt] = current
                tie_breaker += 1
                heapq.heappush(heap, (new_cost, tie_breaker, nxt))

    return _build_result(
        algorithm="Uniform Cost Search",
        heuristic=None,
        path=[],
        explored=explored,
        total_cost=0,
        status="no_path",
    )


def astar_search(
    grid: list[list[int]],
    start: GridCoord,
    goal: GridCoord,
    heuristic: str = "Manhattan",
    terrain_costs: dict[int, int] | None = None,
) -> dict[str, Any]:
    """A* Search minimizing terrain cost with Manhattan or Euclidean heuristic."""
    costs = terrain_costs or DEFAULT_TERRAIN_COSTS
    rows, cols = len(grid), len(grid[0])
    h_name = "Euclidean" if heuristic.lower() == "euclidean" else "Manhattan"

    tie_breaker = 0
    g_score: dict[GridCoord, int] = {start: 0}
    h0 = _heuristic(start, goal, h_name)
    heap: list[tuple[float, float, int, GridCoord]] = [(h0, h0, tie_breaker, start)]
    came_from: dict[GridCoord, GridCoord | None] = {start: None}
    explored: list[GridCoord] = []
    closed: set[GridCoord] = set()

    while heap:
        _, _, _, current = heapq.heappop(heap)
        if current in closed:
            continue
        closed.add(current)
        explored.append(current)

        if current == goal:
            path = _reconstruct_path(came_from, goal)
            return _build_result(
                algorithm="A*",
                heuristic=h_name,
                path=path,
                explored=explored,
                total_cost=g_score[goal],
            )

        for nxt in _neighbors(current, rows, cols):
            if nxt in closed:
                continue
            step_cost = costs.get(int(grid[nxt[0]][nxt[1]]), 1)
            tentative_g = g_score[current] + step_cost
            if tentative_g < g_score.get(nxt, 10**9):
                g_score[nxt] = tentative_g
                came_from[nxt] = current
                h_val = _heuristic(nxt, goal, h_name)
                f_val = tentative_g + h_val
                tie_breaker += 1
                heapq.heappush(heap, (f_val, h_val, tie_breaker, nxt))

    return _build_result(
        algorithm="A*",
        heuristic=h_name,
        path=[],
        explored=explored,
        total_cost=0,
        status="no_path",
    )


def find_route(
    grid: list[list[int]],
    start: GridCoord,
    goal: GridCoord,
    algorithm: str = "A*",
    heuristic: str = "Manhattan",
    terrain_costs: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Dispatch route planning to BFS, Uniform Cost Search, or A*."""
    algo_key = algorithm.strip().lower()
    if algo_key in ("bfs", "breadth-first search"):
        return bfs_search(grid, start, goal, terrain_costs=terrain_costs)
    if algo_key in ("ucs", "uniform cost search", "uniform_cost_search"):
        return ucs_search(grid, start, goal, terrain_costs=terrain_costs)
    return astar_search(
        grid, start, goal, heuristic=heuristic, terrain_costs=terrain_costs
    )


def compute_dispatch_priority(confidence: float, priority_weight: float = 1.0) -> float:
    """Compute ecological dispatch priority score as confidence * priority_weight."""
    return round(float(confidence) * float(priority_weight), 4)


def rank_sensor_threats(
    threats: list[dict[str, Any]],
    sensor_by_name: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Enrich and sort active sensor threats by ecological dispatch priority score."""
    ranked: list[dict[str, Any]] = []
    for item in threats:
        s_name = str(item.get("sensor", ""))
        s_meta = sensor_by_name.get(s_name, {})
        weight = float(item.get("priority_weight", s_meta.get("priority_weight", 1.0)))
        zone_type = str(item.get("zone_type", s_meta.get("zone_type", "Buffer Zone")))
        conf = float(item.get("confidence", 0.0))
        score = compute_dispatch_priority(conf, weight)
        ranked.append(
            {
                **item,
                "zone_type": zone_type,
                "priority_weight": weight,
                "priority_score": score,
            }
        )
    ranked.sort(key=lambda row: (row["priority_score"], row["confidence"]), reverse=True)
    return ranked
