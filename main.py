"""Vibration trend classification and onset estimation.

Reads one JSON object {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the matching
.out file in MAKEFUN_OUTPUT_DIR.  Python standard library only, deterministic.

Method outline (all level comparisons are multiplicative, i.e. in log space):
  1. Split off "inactive" floor readings with a guarded 2-means split on
     log10(values); the remaining readings are the active series.
  2. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data regardless of shape.
  3. Aggregate the deglitched active series into time bins (bin medians).
  4. Look for a spike: a strong excursion whose level afterwards returns to
     near the earlier baseline for the rest of the series.
  5. Otherwise scan for the best persistent two-level split (step) and the
     best constant-then-linear split (rise) under the confirmation constraints
     (>=6 readings spanning >=10 days before onset, >=7 readings spanning
     >=14 days at/after onset).  A post-onset segment that keeps climbing
     well past the transition is a sustained_rise, else a step_stable.
  6. A clear upward departure that exists only at the very end and cannot be
     confirmed (rule C / ambiguous zone) is insufficient_data.
  7. Anything else is no_change.
"""

import json
import math
import os

LN = math.log

# --- small numeric helpers (deterministic, no randomness anywhere) ---------


def median(xs):
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def rolling_median(xs, w):
    """Median of the window of radius w//2 around each point (edges shrink)."""
    n = len(xs)
    r = w // 2
    out = []
    for i in range(n):
        lo = i - r
        if lo < 0:
            lo = 0
        hi = i + r + 1
        if hi > n:
            hi = n
        out.append(median(xs[lo:hi]))
    return out


# --- floor / active split ---------------------------------------------------


def floor_threshold(values):
    """Return a threshold separating inactive floor readings from active
    ones, or None when the series shows no credible floor cluster.

    Scans the gaps between consecutive sorted log10(values): a gap is a
    credible floor split when the low side is tight in absolute terms,
    the two sides' centres are far apart (>= ~3.2x), and neither side is
    a sliver.  Among credible gaps, the one putting the most readings on
    the low side wins (floor creep at the top of the low cluster belongs
    to the floor).  A smooth wide-range rise has no such gap: its low
    side would be diffuse, so it is never mistaken for a floor."""
    logs = sorted(math.log10(v) for v in values)
    n = len(logs)
    if n < 4 or logs[-1] - logs[0] < 0.30:
        return None
    prefix = [0.0] * (n + 1)
    for i, x in enumerate(logs):
        prefix[i + 1] = prefix[i] + x
    best = None  # (low_count, sep, threshold)
    for k in range(n - 1):
        if logs[k + 1] <= logs[k]:
            continue
        n_lo = k + 1
        n_hi = n - n_lo
        if n_hi < max(3, 0.05 * n) or n_lo > 0.92 * n:
            continue
        c_lo = prefix[n_lo] / n_lo
        c_hi = (prefix[n] - prefix[n_lo]) / n_hi
        sep = c_hi - c_lo
        if sep < 0.50:
            continue
        spread_lo = logs[k] - logs[0]
        if spread_lo > 0.40 or spread_lo > 0.6 * sep:
            continue
        cand = (n_lo, sep, 10 ** (0.5 * (logs[k] + logs[k + 1])))
        if best is None or cand[0] > best[0] \
                or (cand[0] == best[0] and cand[1] > best[1]):
            best = cand
    if best is None:
        return None
    return best[2]


# --- binned level curve -----------------------------------------------------


class Bins:
    __slots__ = ("t", "y", "w", "first_idx", "last_idx")


def make_bins(ta, yd, width):
    """Aggregate active readings into time bins; bin value = median of the
    deglitched log-values, bin time = median time, weight = reading count.
    first_idx/last_idx give the raw active-index range each bin covers."""
    bins = Bins()
    bins.t, bins.y, bins.w = [], [], []
    bins.first_idx, bins.last_idx = [], []
    t0 = ta[0]
    cur = []
    cur_key = None
    for i, (t, y) in enumerate(zip(ta, yd)):
        key = int((t - t0) / width)
        if key != cur_key:
            if cur:
                _flush(bins, ta, yd, cur)
            cur = []
            cur_key = key
        cur.append(i)
    if cur:
        _flush(bins, ta, yd, cur)
    return bins


def _flush(bins, ta, yd, idxs):
    bins.t.append(median([ta[i] for i in idxs]))
    bins.y.append(median([yd[i] for i in idxs]))
    bins.w.append(len(idxs))
    bins.first_idx.append(idxs[0])
    bins.last_idx.append(idxs[-1])


# --- weighted prefix sums for O(m) split scans ------------------------------


class Prefix:
    """Weighted prefix sums of 1, t, t^2, y, t*y, y^2 over bins."""

    def __init__(self, bt, by, bw):
        m = len(bt)
        self.W = [0.0] * (m + 1)
        self.T = [0.0] * (m + 1)
        self.T2 = [0.0] * (m + 1)
        self.Y = [0.0] * (m + 1)
        self.TY = [0.0] * (m + 1)
        self.Y2 = [0.0] * (m + 1)
        for i in range(m):
            w = bw[i]
            t = bt[i]
            y = by[i]
            self.W[i + 1] = self.W[i] + w
            self.T[i + 1] = self.T[i] + w * t
            self.T2[i + 1] = self.T2[i] + w * t * t
            self.Y[i + 1] = self.Y[i] + w * y
            self.TY[i + 1] = self.TY[i] + w * t * y
            self.Y2[i + 1] = self.Y2[i] + w * y * y

    def sse_const(self, a, b):
        """Weighted SSE of bins [a, b) around their weighted mean."""
        w = self.W[b] - self.W[a]
        if w <= 0:
            return 0.0
        sy = self.Y[b] - self.Y[a]
        sy2 = self.Y2[b] - self.Y2[a]
        v = sy2 - sy * sy / w
        return v if v > 0.0 else 0.0

    def mean(self, a, b):
        w = self.W[b] - self.W[a]
        return (self.Y[b] - self.Y[a]) / w

    def sse_linear(self, a, b):
        """Weighted SSE of bins [a, b) around their weighted least-squares
        line in t.  Returns (sse, slope, level_at_start, level_at_end)."""
        w = self.W[b] - self.W[a]
        if w <= 0:
            return 0.0, 0.0, 0.0, 0.0
        st = self.T[b] - self.T[a]
        st2 = self.T2[b] - self.T2[a]
        sy = self.Y[b] - self.Y[a]
        sty = self.TY[b] - self.TY[a]
        sy2 = self.Y2[b] - self.Y2[a]
        denom = w * st2 - st * st
        if denom <= 1e-12:
            v = sy2 - sy * sy / w
            mu = sy / w
            return (v if v > 0.0 else 0.0), 0.0, mu, mu
        slope = (w * sty - st * sy) / denom
        icept = (sy - slope * st) / w
        sse = sy2 - 2 * icept * sy - 2 * slope * sty + w * icept * icept \
            + 2 * icept * slope * st + slope * slope * st2
        return (sse if sse > 0.0 else 0.0), slope, icept, slope


def _looks_like_excursion_split(ts, act, n):
    if len(act) < 6 or n < 20:
        return False
    low_before = act[0]
    low_after = n - 1 - act[-1]
    if low_before < 5 or low_after < 5:
        return False
    total_span = ts[-1] - ts[0]
    if total_span <= 0:
        return False
    block_span = ts[act[-1]] - ts[act[0]]
    if block_span < 7.0:  # a sub-week block is a glitch cluster, not a split
        return False
    if block_span / total_span >= 0.40:
        return False
    interleaved = (act[-1] - act[0] + 1) - len(act)
    return interleaved <= max(2, 0.05 * len(act))


# --- classifier -------------------------------------------------------------


def _looks_like_level_split(ts, vs, thr):
    """Reject a split whose two groups are separated in time (all low
    readings before all high ones) when the low group is itself a long,
    stable, non-creeping regime: that is a level change inside the
    series, not a sensor floor.  A genuine floor before switch-on
    creeps toward the active level (floor drift), which keeps the
    split."""
    low_t = sorted(t for t, v in zip(ts, vs) if v <= thr)
    high_t = sorted(t for t, v in zip(ts, vs) if v > thr)
    if len(low_t) < 15 or len(high_t) < 15:
        return False
    # separated in time, allowing a few noise interleavings where a
    # continuous rise crosses the threshold
    if low_t[int(0.9 * (len(low_t) - 1))] >= high_t[int(0.1 * (len(high_t) - 1))]:
        return False  # interleaved or high-first: not this pattern
    if low_t[-1] - low_t[0] < 14.0:
        return False
    # temporal drift of the low group, measured away from the crossing
    # region: median of the first third (by time) vs the 90th percentile
    # of the second half excluding the final approach to the crossing
    low_v = [v for v in vs if v <= thr]  # already in time order
    n_lo = len(low_v)
    first_med = median(low_v[:max(1, n_lo // 3)])
    tail = low_v[n_lo // 2:n_lo - max(1, int(0.15 * n_lo))]
    if not tail:
        return False
    tail_sorted = sorted(tail)
    p90 = tail_sorted[min(len(tail_sorted) - 1, int(0.9 * len(tail_sorted)))]
    return p90 <= first_med * 1.5


def classify(ts, vs):
    n = len(ts)
    thr = floor_threshold(vs)
    if thr is None:
        act = list(range(n))
    else:
        act = [i for i in range(n) if vs[i] > thr]
        if len(act) < 4:  # split ate the series; distrust it
            act = list(range(n))
        elif _looks_like_excursion_split(ts, act, n):
            # The "active" readings form one short contiguous block with
            # floor readings on both sides and the block itself is large
            # enough to confirm as a change: the split has mistaken an
            # excursion for the active series and the baseline for a
            # floor.  Drop the split; the spike scan judges the block.
            act = list(range(n))
        elif _looks_like_level_split(ts, vs, thr):
            # All "floor" readings precede all "active" ones and the low
            # group is a long, stable regime of its own: the split has
            # mistaken the pre-change baseline for a sensor floor.
            # Drop it; the change scans judge the level shift.
            act = list(range(n))
    ta = [ts[i] for i in act]
    va = [vs[i] for i in act]
    n_act = len(act)

    # Rule A / rule B (glitches during active periods count; floor excluded).
    if n_act < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    y = [LN(v) for v in va]
    yd = rolling_median(y, 5)

    span = ta[-1] - ta[0]
    width = span / 500.0
    if width < 0.2:
        width = 0.2
    elif width > 2.0:
        width = 2.0
    bins = make_bins(ta, yd, width)
    m = len(bins.t)
    if m < 4:
        return "no_change", None
    P = Prefix(bins.t, bins.y, bins.w)

    # Robust point noise (log space) from local residuals of the raw series.
    loc = rolling_median(y, 9)
    res = sorted(abs(a - b) for a, b in zip(y, loc))
    sigma = 1.4826 * res[len(res) // 2] if res else 0.05
    if sigma < 0.02:
        sigma = 0.02

    total_const = P.sse_const(0, m)

    def split_ok(s):
        """Confirmation constraints for a change starting at bin s."""
        if s <= 0 or s >= m:
            return False
        pre_n = P.W[s]
        post_n = P.W[m] - P.W[s]
        if pre_n < 6 or post_n < 7:
            return False
        pre_span = bins.t[s - 1] - bins.t[0] if s >= 2 else 0.0
        # use raw active times for spans: pre readings end at bin s-1
        pre_span = ta[bins.last_idx[s - 1]] - ta[0]
        post_span = ta[-1] - ta[bins.first_idx[s]]
        return pre_span >= 10.0 and post_span >= 14.0

    # ---- spike scan ------------------------------------------------------
    # Excursion = contiguous bins far above the local baseline just before
    # them, followed by a return to near that baseline through the end.
    spike = _find_spike(bins, P, sigma)
    masked = None
    if spike is not None:
        s_bin, _peak, end_bin = spike
        if split_ok(s_bin):
            onset = _boundary_time(bins, ta, s_bin)
            return "spike_recovery", onset
        # An unconfirmable excursion is a temporary effect, not a change:
        # mask its bins out so the persistent scans cannot mistake the
        # excursion for a step, then fall through.
        masked = set(range(s_bin, end_bin + 1))

    if masked:
        keep = [i for i in range(m) if i not in masked]
        if len(keep) >= 4:
            bins = _subset_bins(bins, keep)
            m = len(bins.t)
            P = Prefix(bins.t, bins.y, bins.w)
            total_const = P.sse_const(0, m)

    # ---- persistent change scans ----------------------------------------
    best_step = None  # (gain, s, dmean)
    best_hinge = None  # (gain, s, beta)
    hinge_gain = [None] * m
    for s in range(1, m):
        if not split_ok(s):
            continue
        sse2 = P.sse_const(0, s) + P.sse_const(s, m)
        gain = total_const - sse2
        dmean = P.mean(s, m) - P.mean(0, s)
        if best_step is None or gain > best_step[0]:
            best_step = (gain, s, dmean)
        # hinge fit: pre constant mu, post level mu + beta*(t - t_s)
        mu = P.mean(0, s)
        t_s = bins.t[s]
        wp = P.W[m] - P.W[s]
        tp = P.T[m] - P.T[s]
        t2p = P.T2[m] - P.T2[s]
        yp = P.Y[m] - P.Y[s]
        typ = P.TY[m] - P.TY[s]
        a = t2p - 2.0 * t_s * tp + t_s * t_s * wp
        bc = (typ - t_s * yp) - mu * (tp - t_s * wp)
        if a > 1e-9 and bc > 0:
            sse_post_mu = P.sse_const(s, m) + wp * (P.mean(s, m) - mu) ** 2
            g_h = total_const - (P.sse_const(0, s) + sse_post_mu
                                 - bc * bc / a)
            hinge_gain[s] = g_h
            if best_hinge is None or g_h > best_hinge[0]:
                best_hinge = (g_h, s, bc / a)

    def significant(dmean, s):
        if dmean <= 0:
            return False
        pre_n = P.W[s]
        post_n = P.W[m] - P.W[s]
        se = sigma * math.sqrt(1.0 / pre_n + 1.0 / post_n)
        return dmean > max(LN(1.15), 5.0 * se)

    def post_consistent(s, dmean):
        """Every window of the post segment sits clearly above the pre
        level: a genuine persistent change, not alternating operating
        blocks or a bump confined to part of the segment.  Windows are
        max(7 days, a fifth of the post span), stepped by half a window."""
        pre = P.mean(0, s)
        t_a, t_b = bins.t[s], bins.t[m - 1]
        post_span = t_b - t_a
        if post_span <= 0:
            return True
        win = max(7.0, post_span / 5.0)
        if win >= post_span:
            return P.mean(s, m) - pre > 0.30 * dmean
        step = win / 2.0
        start = t_a
        while start + win <= t_b + 1e-9:
            end = start + win
            a = s
            while a < m - 1 and bins.t[a] < start:
                a += 1
            b = a
            while b < m and bins.t[b] <= end:
                b += 1
            if b - a >= 1 and P.W[b] - P.W[a] >= 2:
                if P.mean(a, b) - pre <= max(0.35 * dmean, LN(1.06)):
                    return False
            start += step
        return True

    def pre_recurrent(s, dmean):
        """The pre segment itself keeps returning to a level well above
        its own mean (recurring operating levels): then a split at its
        edge is a cycle boundary, not a change.  A one-off transient
        (a single high window) does not count."""
        pre = P.mean(0, s)
        t_a, t_b = bins.t[0], bins.t[s - 1]
        pre_span = t_b - t_a
        if pre_span < 14.0:
            return False
        win = max(7.0, pre_span / 5.0)
        if win >= pre_span:
            return False
        step = win / 2.0
        high_windows = []
        start = t_a
        wi = 0
        while start + win <= t_b + 1e-9:
            end = start + win
            a = 0
            while a < s - 1 and bins.t[a] < start:
                a += 1
            b = a
            while b < s and bins.t[b] <= end:
                b += 1
            if b - a >= 1 and P.W[b] - P.W[a] >= 2:
                if P.mean(a, b) - pre > 0.5 * dmean:
                    high_windows.append(wi)
            start += step
            wi += 1
        for i in range(len(high_windows)):
            for j in range(i + 1, len(high_windows)):
                if high_windows[j] - high_windows[i] >= 2:
                    return True
        return False

    change = None  # (kind, s)
    if best_step is not None and significant(best_step[2], best_step[1]) \
            and best_step[0] > 0.22 * total_const \
            and post_consistent(best_step[1], best_step[2]) \
            and not pre_recurrent(best_step[1], best_step[2]):
        change = ("step", best_step[1])
    if best_hinge is not None:
        gain_h, s, beta = best_hinge
        pre_mean = P.mean(0, s)
        end_rise = beta * (bins.t[m - 1] - bins.t[s])
        gain_s = best_step[0] if best_step is not None else -1.0
        # the climb must be sustained through the post segment, not a
        # bump at its end: both halves above baseline, second above first
        half = s
        acc = 0.0
        half_w = 0.5 * (P.W[m] - P.W[s])
        while half < m - 1 and acc + bins.w[half] <= half_w:
            acc += bins.w[half]
            half += 1
        halves_ok = False
        if s < half < m:
            h1 = P.mean(s, half) - pre_mean
            h2 = P.mean(half, m) - pre_mean
            halves_ok = h1 > 0.2 * end_rise and h2 > h1
        if end_rise > max(LN(1.30), 5.0 * sigma / math.sqrt(max(1.0, P.W[m] - P.W[s]))) \
                and gain_h > 1.10 * gain_s and gain_h > 0.10 * total_const \
                and halves_ok:
            change = ("rise", s)

    if change is not None:
        kind, s = change
        if kind == "rise":
            onset = _rise_onset(bins, s, ta, va, width, sigma,
                                hinge_gain, best_hinge[0], best_hinge[2])
            return "sustained_rise", onset
        onset = _step_onset(bins, P, s, ta, va)
        return "step_stable", onset

    # ---- tail-only departure: rule C / ambiguous zone --------------------
    if _tail_departure(bins, P, sigma):
        return "insufficient_data", None

    return "no_change", None


def _boundary_time(bins, ta, s):
    """Midpoint between the last raw active reading before bin s and the
    first raw active reading of bin s."""
    prev_t = ta[bins.last_idx[s - 1]]
    next_t = ta[bins.first_idx[s]]
    return 0.5 * (prev_t + next_t)


def _subset_bins(bins, keep):
    out = Bins()
    out.t = [bins.t[i] for i in keep]
    out.y = [bins.y[i] for i in keep]
    out.w = [bins.w[i] for i in keep]
    out.first_idx = [bins.first_idx[i] for i in keep]
    out.last_idx = [bins.last_idx[i] for i in keep]
    return out


def _find_spike(bins, P, sigma):
    """Find an excursion: contiguous bins >= ~1.45x the local baseline just
    before them, peaking >= ~1.6x baseline, after which the level falls back
    to near the baseline (within ~1.38x, and well below the peak) for the
    rest of the series.  Returns (start_bin, peak_log_excess, end_bin) where
    end_bin is the last bin of the elevated region, or None.  A short
    excursion whose maximum is its first bin (a restart transient decaying
    straight back) is not a spike."""
    m = len(bins.t)
    i = 1
    while i < m:
        lo = max(0, i - 15)
        if i - lo < 3:
            i += 1
            continue
        base = median(bins.y[lo:i])
        if bins.y[i] <= base + LN(1.38):
            i += 1
            continue
        # excursion core found at i; extend while above base + ln(1.18)
        j = i
        peak = bins.y[i]
        peak_j = i
        while j + 1 < m and bins.y[j + 1] > base + LN(1.18):
            j += 1
            if bins.y[j] > peak:
                peak = bins.y[j]
                peak_j = j
        if peak > base + LN(1.50):
            # recovery begins at the first bin after the peak that drops
            # below the recovery threshold
            rec_thr = min(peak - LN(1.30), base + LN(1.35))
            k = peak_j
            while k + 1 < m and bins.y[k + 1] > rec_thr:
                k += 1
            if k + 1 < m:
                tail_mean = P.mean(k + 1, m)
                tail_n = P.W[m] - P.W[k + 1]
                run_readings = P.W[k + 1] - P.W[i]
                # a restart transient decays from its first readings: the
                # head of the run sits clearly above the run's later part,
                # over few readings.  A genuine spike plateaus or peaks
                # mid-run instead.
                run_ys = bins.y[i:k + 1]
                head = sum(run_ys[:2]) / len(run_ys[:2])
                rest = run_ys[2:]
                transient = (run_readings <= 10 and len(rest) >= 1
                             and head - (sum(rest) / len(rest)) > LN(1.12))
                if (tail_n >= 5 and not transient
                        and tail_mean < base + LN(1.38)
                        and tail_mean < peak - LN(1.20)):
                    return i, peak - base, k
        i = j + 1
    return None


def _step_onset(bins, P, s, ta, va):
    """Refine a step boundary: walk from the scan split to the first raw
    reading that crosses the geometric mid-level between the pre and post
    levels and stays on the post side (2 of the next 3 readings).  The
    result is kept within 3 days of the scan split's own boundary, which
    is the pooled estimate and stays central across inactive gaps."""
    anchor = _boundary_time(bins, ta, s)
    pre = P.mean(0, s)
    post = P.mean(s, len(bins.t))
    mid = 0.5 * (pre + post)
    start = bins.first_idx[s]
    lo_i = max(1, start - 12)
    hi_i = min(len(ta) - 1, start + 12)
    for i in range(lo_i, hi_i + 1):
        if LN(va[i]) > mid:
            nxt = [LN(va[k]) for k in range(i, min(len(ta), i + 3))]
            if sum(1 for x in nxt if x > pre + 0.3 * (post - pre)) >= 2:
                cand = 0.5 * (ta[i - 1] + ta[i])
                if cand < anchor - 3.0:
                    return anchor - 3.0
                if cand > anchor + 3.0:
                    return anchor + 3.0
                return cand
    return anchor


def _rise_onset(bins, s, ta, va, width, sigma, hinge_gain, best_gain, beta):
    """Localise a rise's onset on a lightly smoothed (window-3) curve.
    Start from the maximal suffix of bins staying above a floor just
    over the head-of-series baseline (the floor is raised when the head
    itself contains a recurring high operating level) and somewhere
    reaching well above it.  The suffix start lags the true onset --
    the level must first climb to the floor, and noise can delay the
    suffix further -- so back-extrapolate along the local trend fit:
    onset = walk - 0.92 * (fitted level at the walk - base) / slope.
    One failure mode remains: the suffix can leak back through a
    recurring high operating level when no reading between the cycle
    and the rise dips under the floor.  A second walk over a higher
    floor (the head's own maximum regime) exposes that case: if it
    starts > 5 days later, the low walk's level is nothing the head
    did not already reach, and the level falls back below the low
    walk's level in between, the high walk is the real departure.
    The pooled hinge split (argmax gain) is the fallback and a floor
    on how far back the correction may reach."""
    fallback = _boundary_time(bins, ta, s)
    hinge = None
    best_s = None
    for cand in range(1, len(hinge_gain)):
        g = hinge_gain[cand]
        if g is not None and g >= best_gain - 1e-12:
            best_s = cand
            break
    if best_s is not None:
        hinge = _boundary_time(bins, ta, best_s)
    y = [LN(v) for v in va]
    yd3 = rolling_median(y, 3)
    b3 = make_bins(ta, yd3, width)
    m3 = len(b3.t)
    if m3 < 4:
        return hinge if hinge is not None else fallback
    head = max(3, (3 * m3) // 10)
    base = median(b3.y[:head])
    # a recurring high operating level in the head of the series raises
    # the floor: the suffix must clear the cycle's own high regime, not
    # just the median baseline, or it leaks back through the cycle
    head40 = sorted(b3.y[:max(3, (4 * m3) // 10)])
    p90 = head40[min(len(head40) - 1, int(0.9 * len(head40)))]
    margin = max(LN(1.07), 1.2 * sigma, 0.8 * (p90 - base))
    floor_thr = base + margin
    clear_thr = base + max(LN(1.25), 3.0 * sigma)
    j = m3
    while j - 1 >= 0 and b3.y[j - 1] > floor_thr:
        j -= 1
    if j <= 0 or j >= m3 or max(b3.y[j:]) <= clear_thr \
            or j < max(1, m3 // 8):
        return hinge if hinge is not None else fallback
    walk = _boundary_time(b3, ta, j)
    # Back-extrapolate from the walk point to the baseline along the
    # local trend: the level at the walk point is already part-way up
    # the rise (the floor crossing lags the onset, and noise can delay
    # the suffix further), so the lag is (fitted level - base) / slope.
    pts = [(b3.t[i], b3.y[i]) for i in range(m3)
           if walk - 2.0 <= b3.t[i] <= walk + 13.0]
    slope = beta
    level_fit = b3.y[j]
    if len(pts) >= 3 and pts[-1][0] - pts[0][0] >= 5.0:
        n_p = len(pts)
        mt = sum(p[0] for p in pts) / n_p
        my = sum(p[1] for p in pts) / n_p
        num = sum((p[0] - mt) * (p[1] - my) for p in pts)
        den = sum((p[0] - mt) ** 2 for p in pts)
        if den > 1e-9 and num > 0:
            slope = num / den
            level_fit = my + slope * (walk - mt)
    onset = walk
    if slope > 1e-6 and level_fit > base:
        # the 0.92 factor guards against systematic overshoot when the
        # rise is concave in log space (linear in value)
        corr = 0.92 * (level_fit - base) / slope
        if corr > 25.0:
            corr = 25.0
        onset = walk - corr
        if hinge is not None and onset < hinge - 2.0:
            onset = hinge - 2.0
        if onset < ta[0]:
            onset = ta[0]
    # Leak check: if the level only departs for good much later -- the
    # suffix over a higher floor (the head's own maximum regime) starts
    # > 5 days after the low walk, and the low walk's level is nothing
    # the head did not already reach -- the low walk leaked through a
    # recurring operating level; the high walk is the real departure.
    head_max = max(b3.y[:head])
    floor2 = head_max + LN(1.03)
    j2 = m3
    while j2 - 1 >= 0 and b3.y[j2 - 1] > floor2:
        j2 -= 1
    if 0 < j2 < m3 and j2 > j:
        walk_hi = _boundary_time(b3, ta, j2)
        # a genuine leak shows the level falling back below the low
        # walk's level on its way to the high walk (the cycle's return
        # toward baseline); a convex rise only climbs in between
        dip = b3.y[j] - min(b3.y[j + 1:j2 + 1])
        if walk_hi - walk > 5.0 and b3.y[j] <= head_max + LN(1.05) \
                and dip > max(0.02, 0.5 * sigma):
            return walk_hi
    return onset


def _tail_departure(bins, P, sigma):
    """A clear upward departure confined to the last few readings: the last
    2..6 bins sit well above the level of everything before them, and no
    confirmed change was found.  Decaying tails (restart transient shape)
    and returns to an earlier high regime do not count."""
    m = len(bins.t)
    if m < 6:
        return False
    for k in range(2, 7):
        if k >= m:
            break
        tail = bins.y[m - k:]
        head_mean = P.mean(0, m - k)
        tail_mean = sum(tail) / len(tail)
        if tail_mean - head_mean > max(LN(1.30), 4.0 * sigma):
            # decaying tail (peak first, then falling) -> transient shape
            if tail[0] == max(tail) and len(tail) >= 2 and tail[-1] < tail[0] - LN(1.15):
                return False
            return True
    return False


# --- entry point ------------------------------------------------------------


def solve(ts, vs):
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        lo, hi = ts[0], ts[-1]
        if onset is None or onset < lo:
            onset = lo
        elif onset > hi:
            onset = hi
        onset = round(float(onset), 4)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.readline())
        ans = solve(data["timestamps"], data["values"])
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
