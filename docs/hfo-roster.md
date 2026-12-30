# Stable player histories in HFO

![Roster identity, server receipt and accepted action counters](visuals/guides/hfo.svg)

An offensive observer's closest teammate can change from one cycle to the next. If a recurrent policy stores history at index zero for the nearest player, it can silently transfer one player's history to another when the two exchange distance rank. This can happen during a perfectly ordered sequence of actions.

The [pinned librcsc world model](https://github.com/mhauskn/librcsc/blob/d2227580bdb56c4a6bee2b7f020b1bd2c52f4612/rcsc/player/world_model.cpp#L3482-L3487) sorts teammates and opponents separately using [distance from the observer](https://github.com/mhauskn/librcsc/blob/d2227580bdb56c4a6bee2b7f020b1bd2c52f4612/rcsc/player/player_object.h#L412-L427). The comparator has no uniform-number tie break. The [pinned high-level extractor](https://github.com/LARG/HFO/blob/b8b2a1d462823c6732f4d5581aa7fe2e371d55cb/src/highlevel_feature_extractor.cpp#L28-L191) visits those lists, filters players without a usable position or positive uniform number and fills missing fields with [the invalid sentinel](https://github.com/LARG/HFO/blob/b8b2a1d462823c6732f4d5581aa7fe2e371d55cb/src/feature_extractor.h). Losing visibility can move a player to a different rank even without a crossing.

## A recorded rank reversal at cycles 18 and 19

In [two consecutive observations](../controls/hfo/identity-example.json) from the synchronous three-client run with seed 37, observer 7 reports both teammates in both frames. The distances below come from the reported positions. For this pitch, a unit difference in normalized offensive x corresponds to 31.5 m and a unit difference in normalized y corresponds to 37.4 m.

| Cycle | Distance to 8 | Distance to 11 | Native slots | Fixed slots |
|---:|---:|---:|---|---|
| 18 | 11.57 m | 11.49 m | 11, 8 | 8, 11 |
| 19 | 10.63 m | 10.91 m | 8, 11 | 8, 11 |

A recurrent controller using the first slot's previous position would give player 8 the last position of 11, creating an apparent **20.61 m jump in one cycle**. With fixed identities, player 8's reported displacement is zero and player 11 moves about 1 m. The regression test checks the distance reversal and the entire reordered vector. These two observations isolate a feature ordering failure for a consumer assuming stable slots. They cannot establish the server's action timing.

## Choose the fixed roster view

The [adapter](../scripts/hfo_roster.py) is opt-in. It works on one high-level observation from a left-side offensive client. The native API and the original observation stay unchanged. Build a fixed ordered list of teammate uniform numbers excluding self, plus a separate ordered opponent list. Verify both counts against the session configuration before use. The feature width alone cannot distinguish every roster shape. Obtain the roster from trusted session metadata and client registration. Using the first observed distance order as the roster would misidentify players missing from that frame.

```python
from scripts.hfo_roster import roster_view

teammates = (7, 11)
opponents = ()
view = roster_view(env.getState(), teammates, opponents)
assert view.keys == (("l", 7), ("l", 11))
```

For this example, if 11 moves ahead of 7 in the observation, `view.raw_ids` is `(11, 7)`, `view.source_slots` is `(1, 0)` and `view.ids` remains `(7, 11)`. If only 11 is reported, `view.ids` becomes `(None, 11)` and `view.visible` becomes `(False, True)`. The absent player's features stay at −2. No old coordinates are carried forward.

| Property | Meaning |
|---|---|
| `raw`, `canonical` | Immutable snapshots of the original vector and the reordered vector with the same width |
| `keys` | Fixed side and uniform-number pairs, teammates first |
| `raw_ids`, `ids` | Reported uniform numbers in source and canonical order, with missing observations marked `None` |
| `source_slots` | Zero-based original player slot for each destination slot, or `None` |
| `visible` | True if the extractor supplied that player's ID and position, which can come from its world model |
| `valid` | Per-feature mask for the canonical vector, false where HFO supplied −2 or a roster slot is absent |

Keep observation histories keyed by session, reset epoch, observer and player key. Clear history on resets and replacements. A uniform number can be reused. Unknown and duplicate identities, malformed IDs, incomplete coordinates, mismatched widths and nonfinite data raise `ValueError`. Absence is allowed only when all of that player's features are invalid. The adapter cannot verify whether the simulator or world model assigned the correct physical identity to a valid reported number.

## Feature layout

For T teammates and O opponents the width is 12 + 6T + 3O. Positions below are zero-based. The adapter moves all four teammate groups together. For example, the opponent-distance field can remain invalid for an otherwise visible teammate when there are no opponents.

| Start | Width | Contents |
|---|---:|---|
| 0 | 10 | Observer, ball, goal and nearest-opponent features |
| 10 | T | Open goal angle for each teammate |
| 10 + T | T | Each teammate's distance to the closest opponent |
| 10 + 2T | T | Open angle toward each teammate |
| 10 + 3T | 3T | Teammate triples of x, y and raw uniform number |
| 10 + 6T | 3O | Opponent triples of x, y and raw uniform number |
| 10 + 6T + 3O | 2 | Last action status and stamina |

Sorting the triples alone would corrupt the association between the angles, distances and players. The [regression tests](../tests/test_hfo_roster.py) cover rank reversals, equal distances, missing players, every permutation of three teammates and two opponents, shared numbers across sides, a reused NumPy observation buffer and invalid input. They run without a server.

```bash
python -m pytest -q tests/test_hfo_roster.py
```

This adapter solves a feature indexing problem. It provides no evidence of when a command was accepted by the server. Compare native cycle and action records separately to investigate timing.
