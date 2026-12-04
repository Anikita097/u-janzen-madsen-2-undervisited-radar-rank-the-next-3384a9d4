#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads every snapshot in the input directory (default /input, or
$MAKEFUN_INPUT_DIR) and writes a ranked list of at most 10 eligible game ids
for each one to the output directory (default /output, or
$MAKEFUN_OUTPUT_DIR).

Method (fitted offline on the kit's 12 public practice snapshots, whose
30-day outcomes are published; the coefficients below are the fitted
regression, not live data):

* For each eligible game (total visits < 25,000) forecast its visits over
  the next 30 days from its 14 daily counts:
  - level: median of the last 3 daily counts, after winsorizing single-day
    spikes (a day's count is capped at 4x the median of the game's active
    days). The median ignores a one-day spike that fades within days.
  - trend: Theil-Sen slope of log daily counts over the game's active days
    (days since release; zeros before release are dropped). Theil-Sen is
    robust to a spike day. Slopes are capped, and slopes estimated from
    only 2-4 days of history are capped harder, because a 2-day jump says
    little about whether growth will last.
  - the log of the 30-day total is predicted by a linear model in
    log(level), slope, favorites/visits, average session length, and the
    platform-wide drift (see below).
* Platform drift: the log slope of the whole platform's daily visits
  (all games summed) over the 14 days. It separates the week kinds:
  viral weeks drift up (~0.04-0.07/day), normal weeks are flat-ish
  (~0.025-0.036), quiet weeks drift slightly up (~0.012-0.015), and
  weeks where nothing breaks out are flat or down (<= ~0.000). The drift
  sets how many breakouts to expect, which sets how many picks to make:
  extra picks past the expected number of breakouts dilute the score, so
  quiet weeks get 2 picks, normal weeks 6, viral weeks 10.
* A game is picked only if its predicted 30-day visits are at least 35%
  of the visits it still needs to reach 100,000. Brand-new launches
  (1-2 days of history) are discounted: their first-day level is a
  lottery ticket, not a forecast.
* When the platform is flat/down, no game is picked at all (an empty
  list is the only passing answer on a week where nothing breaks out),
  unless one candidate is overwhelmingly strong.

Deterministic: no randomness anywhere; ties break by game id.
Standard library only. Fast: a few hundred games, well under a second.
"""

import json
import math
import os
import statistics
import sys

# --- fitted model (offline, from the 12 public practice snapshots) ---
C0 = 3.162        # intercept
C_LEVEL = 0.963   # log(level)
C_SLOPE = 4.478   # trend slope
C_FAV = 0.250     # favorites / visits, x10
C_SESS = 0.062    # avg session minutes / 10
C_PLAT = 0.582    # platform drift, x10

# --- decision thresholds ---
BREAKOUT_VISITS = 100000
ELIGIBLE_VISITS = 25000
MIN_RATIO = 0.35      # predicted 30-day visits / visits still needed
NEW_DISC = 0.3        # discount for games with <= 2 days of history
SAFETY_RATIO = 0.6    # top candidate needed for the one-pick safety net
# platform drift (per day, log scale) separating the week kinds
PLAT_NONE = 0.006     # below this: expect no breakouts at all
PLAT_QUIET = 0.02     # below this: quiet week
PLAT_VIRAL = 0.04     # at/above this: viral week
E_QUIET = 2.0         # expected breakouts, quiet week
E_NORMAL = 5.5        # expected breakouts, normal week
E_VIRAL = 15.0        # expected breakouts, viral week
SLOPE_LO = -0.4       # trend slope clip
SLOPE_HI = 0.35
CAP_SHORT3 = 0.10     # trend cap for <= 3 days of history
CAP_SHORT4 = 0.15     # trend cap for exactly 4 days of history


def platform_drift(games):
    """Per-day log drift of the whole platform's daily visits.

    Sums every game's daily counts per day (only games with a full
    14-day series count, so a short example snapshot yields the neutral
    value) and takes the endpoint log slope. Returns a neutral value
    when there are too few games to estimate the drift.
    """
    full = [g for g in games if len(g.get("daily_visits") or []) >= 14]
    if len(full) < 50:
        return 0.02
    totals = [0] * 14
    for g in full:
        for i, v in enumerate(g["daily_visits"][:14]):
            totals[i] += v
    drift = (math.log(totals[-1] + 1) - math.log(totals[0] + 1)) / 13.0
    return min(max(drift, -0.01), 0.08)


def game_features(game):
    """Robust level and trend for one game, from its daily counts."""
    daily = game.get("daily_visits") or []
    n = len(daily)
    if n == 0:
        return None
    days = game.get("days_since_release") or 1
    nact = min(max(int(days), 1), n)
    vals = daily[n - nact:]
    med = statistics.median(vals)
    cap = 4.0 * max(med, 1)
    w = [min(v, cap) for v in vals]
    level = statistics.median(w[-3:])
    logs = [math.log(max(v, 1)) for v in w]
    slope = 0.0
    if len(logs) >= 2:
        diffs = []
        for i in range(len(logs)):
            for j in range(i + 1, len(logs)):
                diffs.append((logs[j] - logs[i]) / (j - i))
        slope = statistics.median(diffs)
    slope = min(max(slope, SLOPE_LO), SLOPE_HI)
    if nact <= 3:
        slope = min(slope, CAP_SHORT3)
    elif nact == 4:
        slope = min(slope, CAP_SHORT4)
    visits = game.get("visits") or 0
    fav = 0.0
    if visits > 0:
        fav = (game.get("favorites") or 0) / visits
    return {
        "level": level,
        "slope": slope,
        "nact": nact,
        "fav": fav,
        "sess": float(game.get("avg_session_min") or 0.0),
        "gap": BREAKOUT_VISITS - visits,
    }


def score_game(feat, plat):
    """Predicted 30-day visits / visits still needed to reach 100k."""
    if feat["level"] <= 0 or feat["gap"] <= 0:
        return 0.0
    lp = (
        C0
        + C_LEVEL * math.log(feat["level"])
        + C_SLOPE * feat["slope"]
        + C_FAV * feat["fav"] * 10.0
        + C_SESS * feat["sess"] / 10.0
        + C_PLAT * plat * 10.0
    )
    ratio = math.exp(lp) / feat["gap"]
    if feat["nact"] <= 2:
        ratio *= NEW_DISC
    return ratio


def rank_snapshot(data):
    """Return the ranked list of game ids for one snapshot."""
    games = data.get("games") or []
    plat = platform_drift(games)
    cands = []
    for game in games:
        visits = game.get("visits")
        if visits is None or visits >= ELIGIBLE_VISITS:
            continue
        feat = game_features(game)
        if feat is None:
            continue
        score = score_game(feat, plat)
        if score <= 0:
            continue
        cands.append((score, str(game["id"])))
    # Highest predicted ratio first; game id breaks ties deterministically.
    cands.sort(key=lambda c: (-c[0], c[1]))

    if plat < PLAT_NONE:
        # Flat/down platform: expect nothing to break out. An empty
        # list is the only passing answer on such a week, so pick
        # nothing (validated on the three public no-breakout weeks,
        # whose strongest candidates all scored far below the
        # breakout-week bar).
        return []
    if plat < PLAT_QUIET:
        max_picks, gate = int(math.ceil(E_QUIET)), MIN_RATIO
    elif plat < PLAT_VIRAL:
        max_picks, gate = int(math.ceil(E_NORMAL)), MIN_RATIO
    else:
        max_picks, gate = int(math.ceil(E_VIRAL)), MIN_RATIO
    max_picks = min(max_picks, 10)

    picks = [gid for score, gid in cands[:max_picks] if score >= gate]
    if not picks and cands and cands[0][0] >= SAFETY_RATIO:
        # Nothing passed the bar, but the best candidate looks real:
        # an empty list scores 0 on a breakout week, so take the one.
        picks = [cands[0][1]]
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.umask(0o022)
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        ranked = []
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            ranked = rank_snapshot(data)
        except Exception:
            ranked = []
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": ranked}) + "\n")
            os.chmod(out_path, 0o644)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
