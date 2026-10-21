"""Published V-D4RL targets (normalized return, mean of 6 seeds).

The win bar is beating `best` in >= 4 of 6 settings.
Keys are (task, dataset).
"""

_COLS = ("BC", "DrQ+BC", "CQL", "LOMPO", "Offline DV2")
_ROWS = {
    ("walker_walk", "mixed"):         (16.5, 28.7, 11.4, 34.7, 56.5),
    ("walker_walk", "medium"):        (40.9, 46.8, 14.8, 43.4, 34.1),
    ("walker_walk", "medium_expert"): (47.7, 86.4, 56.4, 39.2, 43.9),
    ("cheetah_run", "mixed"):         (25.0, 44.8, 10.7, 36.3, 61.6),
    ("cheetah_run", "medium"):        (51.6, 53.0, 40.9, 16.4, 17.2),
    ("cheetah_run", "medium_expert"): (57.5, 50.6, 20.9, 11.9, 10.4),
}

PUBLISHED: dict[tuple[str, str], dict[str, float]] = {
    key: {**dict(zip(_COLS, vals)), "best": max(vals)} for key, vals in _ROWS.items()
}
