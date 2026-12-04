# vibration-trend-classifier

A deterministic vibration trend classifier and onset estimator, written in pure Python 3 standard library. For each case it reads one JSON line of timestamps and values and writes one JSON line with a label — sustained_rise, step_stable, spike_recovery, no_change or insufficient_data — plus the estimated onset time. A gap-scan floor split with excursion- and level-split rejection, rolling-median deglitching, binned log-level step and hinge scans, and effect-size/consistency acceptance gates; it scores 8/8 on the bounty's public examples and runs in tens of milliseconds per case.

## Run it

```sh
python3 main.py   # reads cases from $MAKEFUN_INPUT_DIR, writes results to $MAKEFUN_OUTPUT_DIR
```

Entered on [make.fun](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards
