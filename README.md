# Undervisited Radar: Rank the Next Roblox Breakout

A forecaster that reads a snapshot of Roblox games (total visits, favorites,
average session length, days since release, and the last 14 days of daily
visits) and ranks the under-25,000-visit games most likely to pass 100,000
visits within the next 30 days.

## What it does

For each eligible game it forecasts next-30-days visits from its daily
counts, using a robust trend extrapolation plus staying-power signals:

- **Level**: median of the last 3 daily counts, after winsorizing single-day
  spikes (spikes fade within days and must not set the level).
- **Trend**: Theil-Sen slope of log daily counts over the game's active days
  (zeros before release are dropped). Slopes from only 2–4 days of history
  are capped hard — a 2-day jump says little about whether growth lasts.
- **Staying power**: favorites/visits ratio and average session length,
  which the fitted model uses to weight the forecast.
- **Platform drift**: the log slope of the whole platform's daily visits,
  which separates viral weeks (drift up) from quiet weeks and from weeks
  where nothing breaks out. It sets how many picks to make: extra picks
  past the expected number of breakouts dilute the score, so quiet weeks
  get 2 picks, normal weeks 6, viral weeks 10. On a flat/down platform
  it picks nothing — an empty list is the only passing answer when
  nothing breaks out.
- **New launches** (1–2 days of history) are discounted: their first-day
  level is a lottery ticket, not a forecast.

The forecasting weights were fitted offline by linear regression on the
kit's 12 public practice snapshots (whose 30-day outcomes are published);
they are constants in `main.py`. The program itself is deterministic and
uses only the Python standard library.

## Run it

```sh
python3 main.py
```

It scans every `*.in` file in `/input` (override with
`$MAKEFUN_INPUT_DIR`) and writes `/output/<id>.out` (override with
`$MAKEFUN_OUTPUT_DIR`) as `{"ranked": ["g123", ...]}` — at most 10
eligible game ids, most likely breakout first.
