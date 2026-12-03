#!/usr/bin/env python3
"""
aimlog_analyze.py - analyze anticheat_ticks.csv written by the Xonotic logging patch.

  python3 aimlog_analyze.py features LOG.csv [--window SECONDS | --session] [--rewind SECONDS] [--out feats.csv]
  python3 aimlog_analyze.py score    LOG.csv --baseline LEGIT1.csv [LEGIT2.csv ...] [--window SECONDS | --session]
                                     [--features a,b,c | --exclude a,b]

Input columns (no header), one row per player per physics tick:
  servertime,playerid,bot,pitch,yaw,ox,oy,oz,vx,vy,vz,eye_z,health,fire,team,latency,
  fixangle_recent,frametime,mx,my,name
The trailing quoted name column is optional: older 20-column logs, and files mixing both, still load.
Angles are Quake style: yaw is counter-clockwise from +X, positive pitch looks DOWN.

Client lag: by default each player gets their OWN rewind (how far in the past the enemy is compared
with), estimated from their firing ticks, and the sharpness of that fit is a feature. Pass
--rewind SECONDS to force one fixed value for everybody instead.

Accuracy is measured two extra ways. Normalized: aim error divided by the angular radius of the enemy's
hull at that distance, so near and far shots are comparable. Difficulty-adjusted: each shot's normalized
error divided by what the baseline players typically achieve at a similar distance and similar target
crossing speed (needs --baseline).

Scoring unit: by default consecutive 60-second windows (--window SECONDS changes the length), which gives a
baseline many rows even from a few players and shows WHEN in a session behaviour changes. --session scores each
player's whole session instead (one score per player and server run); that needs a baseline of at least
about 8 legitimate player-sessions, or its spreads are unreliable. Baseline and test are always built the
same way.

Inferred hits: the log has no hit events, so they are reconstructed. A drop in a living player's health
is attributed to the enemy who was firing within a fraction of a second and whose crosshair was on that
player, with the player rewound by the shooter's logged latency (what the server's own lag compensation
does). hit_rate = hit bursts of fire / bursts of fire. A held fire button counts as one burst, so it
over-states accuracy for players who hold the button down. In instagib every hit is a kill.

Output is a SUSPICION SCORE from 0 to 100 per player and time window (or per session with --session). It ranks behaviour against a
baseline of known-legitimate play. It is not a probability; use it to flag players for human review.
Requires numpy and pandas.
"""
import argparse
import contextlib
import io
import csv
import re
import sys

import numpy as np
import pandas as pd

COLS = ["servertime", "playerid", "bot", "pitch", "yaw", "ox", "oy", "oz", "vx", "vy", "vz",
        "eye_z", "health", "fire", "team", "latency", "fixangle_recent", "frametime", "mx", "my"]

TARGET_Z = 10.0          # aim point: hull centre is ~10 units above the origin (hull z -24..45)
MAX_DT = 0.25            # a gap longer than this between ticks is a join, pause or packet loss
REWIND_S = None          # None = estimate per player; a number = fixed rewind in seconds for everybody
REWIND_MAX = 0.30        # largest rewind tried when estimating
REWIND_STEP = 0.02       # rewind step when estimating
MIN_SWEEP_TICKS = 30     # firing ticks with a valid enemy needed to estimate a rewind
SESSION_RESET_S = 1.0     # servertime jumping back by more than this (in file order) starts a new session
MIN_TICKS = 200          # minimum usable ticks for a window to be scored
MIN_FIRE_TICKS = 10      # minimum firing ticks (at 30 Hz, 10 ticks = 0.33 s) for the while-firing features
MIN_SHOTS = 5            # minimum number of separate shots (first tick of a burst) for the per-shot features
MIN_ACTIVE_FRAC = 0.05   # a window where the view moves in fewer than 5% of ticks is idle/AFK and skipped
HIT_RADIUS = 16.0        # player hull half-width in units: the target's angular radius is atan(HIT_RADIUS / distance)
CENTER_FRAC = 0.5        # 'centred' = within this fraction of the hull's angular radius
MIN_DIFFICULTY_SHOTS = 40  # baseline shots needed to build the difficulty adjustment
MIN_SESSION_S = 60.0     # in session mode, a player with less than this much logged time is skipped
DEFAULT_WINDOW_S = 60.0  # default window length, chosen so a window holds enough shots (see --window)
HIT_BEFORE_S = 0.25      # a health drop is attributed to a shot up to this long before it...
HIT_AFTER_S = 0.10       # ...or this long after it (tick alignment)
HIT_MAX_NORM = 3.0       # ...if the shooter's crosshair was within this many hull radii of the victim
HIT_MAX_HEALTH = 250.0   # drops from above this are warm-up / match-start health, not damage

# The six scoring criteria, one equal share each, and the direction in which each is suspicious
# (+1: higher is more suspicious, -1: lower is):
#   p99_speed             fastest 1% of aim movements (deg/s)
#   fire_err_norm_median  median distance of the crosshair from the nearest enemy while firing, in hull radii
#   frac_fire_center      share of firing ticks with the crosshair within CENTER_FRAC of the hull radius
#   frac_shots_center     share of shots (first tick of a burst of fire) starting within CENTER_FRAC of the hull radius
#   shot_err_adj_median   shot error in hull radii relative to baseline shots of similar difficulty (1.0 = typical)
#   hit_rate              INFERRED hits / bursts of fire (see the docstring)
# lock_sharpness and rewind_s are per-player results (one value per player): reported, not scored.
DIRECTION = {
    "p99_speed": +1,
    "fire_err_norm_median": -1,
    "frac_fire_center": +1,
    "frac_shots_center": +1,
    "shot_err_adj_median": -1,
    "hit_rate": +1,
}
FEATURES = list(DIRECTION)
DEFAULT_FEATURES = FEATURES
# Smallest spread that counts as a real difference for each criterion, in the criterion's own units. Without
# it, a criterion that is almost always 0 in the baseline gets a spread of ~0, and any non-zero value scores
# the maximum. Chosen from measurement resolution, not tuned:
MIN_SCALE = {
    "fire_err_norm_median": 0.25,     # quarter of the hull radius
    "shot_err_adj_median": 0.25,
    "frac_fire_center": 0.10,         # about the sampling noise of ~25 firing ticks
    "frac_shots_center": 0.10,        # one shot in ~8-10 per window
    "hit_rate": 0.10,                 # about the sampling noise of ~50 shots
}
ACTIVE = None            # subset of FEATURES to score with (set by --features / --exclude, for ablations)


# ---------------------------------------------------------------- loading
COLOR_CODE = re.compile(r"\^(x[0-9A-Fa-f]{3}|[0-9])")


def clean_name(raw):
    """Strip Xonotic colour codes (^1, ^x1f0). A doubled caret is a literal caret."""
    return COLOR_CODE.sub("", raw.replace("^^", "\x00")).replace("\x00", "^").strip()


def load(path):
    rows, skipped = [], 0
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.reader(fh):
            if len(r) == len(COLS):
                rows.append(r + [""])
            elif len(r) == len(COLS) + 1:
                rows.append(r)
            else:
                skipped += 1          # half-written last line, or something else that is not a row
    if skipped:
        print(f"  skipped {skipped} malformed row(s)", file=sys.stderr)
    df = pd.DataFrame(rows, columns=COLS + ["name"])
    df[COLS] = df[COLS].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=COLS)
    # A server restart or map change appends to the same file with servertime starting again, and players
    # can get different ids. Split there so different people are never merged into one track.
    df["session"] = (df["servertime"].diff() < -SESSION_RESET_S).astype(int).cumsum()
    if df["session"].nunique() > 1:
        print(f"  {df['session'].nunique()} sessions found (servertime restarts); analyzing each separately",
              file=sys.stderr)
    df["name"] = df["name"].map(clean_name)
    df = df.sort_values(["session", "playerid", "servertime"])
    df = df.drop_duplicates(["session", "playerid", "servertime"], keep="last")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- geometry
def view_vec(pitch, yaw):
    p, y = np.radians(pitch), np.radians(yaw)
    return np.stack([np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), -np.sin(p)], axis=-1)


def angle_between(a, b):
    """Angle in degrees between vectors, stable for tiny angles."""
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.einsum("...i,...i->...", a, b)
    return np.degrees(np.arctan2(cross, dot))


class Track:
    """One player's time series."""

    def __init__(self, g):
        self.id = int(g.playerid.iloc[0])
        names = g["name"][g["name"] != ""]
        self.name = names.mode().iloc[0] if len(names) else f"player{self.id}"
        self.t = g.servertime.to_numpy(float)
        self.bot = bool(round(g.bot.mean()))
        self.team = int(g.team.mode().iloc[0])
        self.pos = g[["ox", "oy", "oz"]].to_numpy(float)
        self.vel = g[["vx", "vy", "vz"]].to_numpy(float)
        self.lat = g.latency.to_numpy(float)      # the server's own lag estimate for this player (seconds)
        self.eye = self.pos + np.stack([np.zeros(len(g)), np.zeros(len(g)), g.eye_z.to_numpy(float)], axis=1)
        self.view = view_vec(g.pitch.to_numpy(float), g.yaw.to_numpy(float))
        self.fire = g.fire.to_numpy(float) > 0.5
        self.health = g.health.to_numpy(float)
        self.alive = self.health > 0
        self.fix = g.fixangle_recent.to_numpy(float) > 0.5
        self.speed = self._speed()

    def _speed(self):
        """Angular speed (deg/s) between consecutive ticks; NaN where the step is not trustworthy."""
        n = len(self.t)
        s = np.full(n, np.nan)
        if n < 2:
            return s
        dt = np.diff(self.t)
        ang = angle_between(self.view[:-1], self.view[1:])
        ok = (dt > 1e-4) & (dt <= MAX_DT) & self.alive[1:] & self.alive[:-1] & ~self.fix[1:] & ~self.fix[:-1]
        s[1:] = np.where(ok, ang / np.where(dt > 1e-4, dt, 1), np.nan)
        return s


def nearest_enemy_error(P, others, ffa, rewind=0.0):
    """Per tick of P: smallest angle between P's view and the direction to any enemy aim point.

    The enemy is looked up `rewind` seconds in the past, because a client draws enemies slightly behind.
    """
    best = np.full(len(P.t), np.inf)
    for Q in others:
        if Q.id == P.id or len(Q.t) < 2:
            continue
        if not ffa and Q.team == P.team:
            continue
        tq = P.t - rewind
        idx = np.clip(np.searchsorted(Q.t, tq), 1, len(Q.t) - 1)
        left, right = idx - 1, idx
        pick = np.where(np.abs(Q.t[left] - tq) <= np.abs(Q.t[right] - tq), left, right)
        ok = (np.abs(Q.t[pick] - tq) < 0.1) & Q.alive[pick] & P.alive
        tgt = Q.pos[pick] + np.array([0.0, 0.0, TARGET_Z])
        d = tgt - P.eye
        err = np.where(ok, angle_between(P.view, d), np.inf)
        better = err < best
        best = np.where(better, err, best)
    best[~np.isfinite(best)] = np.nan
    return best


def nearest_enemy_info(P, others, ffa, rewind=0.0):
    """Like nearest_enemy_error, but also returns, for the enemy nearest the crosshair on each tick:
    its distance (units) and how fast it crosses the shooter's view (deg/s, from the logged velocities).

    Returns (error_deg, distance, cross_speed_deg_s); all NaN where there is no valid enemy.
    """
    n = len(P.t)
    best = np.full(n, np.inf)
    dist_b = np.full(n, np.nan)
    ang_b = np.full(n, np.nan)
    for Q in others:
        if Q.id == P.id or len(Q.t) < 2:
            continue
        if not ffa and Q.team == P.team:
            continue
        tq = P.t - rewind
        idx = np.clip(np.searchsorted(Q.t, tq), 1, len(Q.t) - 1)
        left, right = idx - 1, idx
        pick = np.where(np.abs(Q.t[left] - tq) <= np.abs(Q.t[right] - tq), left, right)
        ok = (np.abs(Q.t[pick] - tq) < 0.1) & Q.alive[pick] & P.alive
        d = Q.pos[pick] + np.array([0.0, 0.0, TARGET_Z]) - P.eye
        err = np.where(ok, angle_between(P.view, d), np.inf)
        dist = np.linalg.norm(d, axis=1)
        safe = np.maximum(dist, 1.0)
        los = d / safe[:, None]
        rel = Q.vel[pick] - P.vel                                      # enemy velocity as seen by the shooter
        perp = rel - np.einsum("ij,ij->i", rel, los)[:, None] * los    # the part across the line of sight
        cross = np.degrees(np.linalg.norm(perp, axis=1) / safe)
        better = err < best
        best = np.where(better, err, best)
        dist_b = np.where(better, dist, dist_b)
        ang_b = np.where(better, cross, ang_b)
    bad = ~np.isfinite(best)
    best[bad] = np.nan
    dist_b[bad] = np.nan
    ang_b[bad] = np.nan
    return best, dist_b, ang_b


def estimate_rewind(P, tracks, ffa):
    """Per-player client lag. Returns (best_rewind_s, sharpness).

    Tries rewinds from 0 to REWIND_MAX and takes the median aim error over the player's firing ticks at
    each. The best rewind is the one with the lowest error. Sharpness = 1 - lowest/median(curve): near 1
    when the error collapses at one rewind (a lock-on to what the client draws), near 0 when the curve
    is flat (a human is about as far off at every rewind). Returns (0.0, nan) with too little data.
    """
    offsets = np.arange(0.0, REWIND_MAX + 1e-9, REWIND_STEP)
    curve = []
    for off in offsets:
        e = nearest_enemy_error(P, tracks, ffa, off)
        e = e[P.fire & ~np.isnan(e)]
        curve.append(np.median(e) if len(e) >= MIN_SWEEP_TICKS else np.nan)
    curve = np.array(curve)
    if np.isnan(curve).all():
        return 0.0, float("nan")
    i = int(np.nanargmin(curve))
    typical = float(np.nanmedian(curve))
    sharp = 1.0 - float(curve[i]) / typical if typical > 1e-6 else float("nan")
    return float(offsets[i]), max(0.0, sharp)


# ---------------------------------------------------------------- features
def window_features(P, err, errn, lo, hi, sharp=float("nan"), hits=None):
    m = (P.t >= lo) & (P.t < hi)
    sp = P.speed[m]
    valid = ~np.isnan(sp)
    if valid.sum() < MIN_TICKS:
        return None
    if np.mean(sp[valid] > 2.0) < MIN_ACTIVE_FRAC:      # the view barely moved: idle, dead or spectating
        return None
    f = {"p99_speed": float(np.nanpercentile(sp, 99))}
    if not np.isnan(sharp):
        f["lock_sharpness"] = float(sharp)      # per player (needs many shots), repeated in each window

    e = err[m]
    en = errn[m]
    fire = P.fire[m] & ~np.isnan(e)
    if fire.sum() >= MIN_FIRE_TICKS:
        f["fire_err_norm_median"] = float(np.median(en[fire]))
        f["frac_fire_center"] = float(np.mean(en[fire] < CENTER_FRAC))

    # shot-start features: the first tick of each burst of fire
    good = ~np.isnan(err)
    if good.sum() > 10:
        onset = np.where(P.fire[1:] & ~P.fire[:-1])[0] + 1
        onset = onset[(P.t[onset] >= lo) & (P.t[onset] < hi) & good[onset]]
        if len(onset) >= MIN_SHOTS:
            f["frac_shots_center"] = float(np.mean(errn[onset] < CENTER_FRAC))

    if hits is not None:                           # inferred hits: bursts of fire that landed
        on, landed = hits
        inwin = (P.t[on] >= lo) & (P.t[on] < hi)
        f["n_shots"] = int(inwin.sum())
        f["n_hits"] = int(landed[inwin].sum())
        if f["n_shots"] >= MIN_SHOTS:
            f["hit_rate"] = f["n_hits"] / f["n_shots"]

    return f


def _aim_norm(S, V, idx):
    """Shooter S's aim error toward victim V at S's ticks `idx`, in hull radii, with V rewound by S's logged
    latency (the server's own lag compensation). inf where V has no sample near that time."""
    tq = S.t[idx] - np.clip(S.lat[idx], 0.0, 0.3)
    j = np.clip(np.searchsorted(V.t, tq), 1, len(V.t) - 1)
    pick = np.where(np.abs(V.t[j - 1] - tq) <= np.abs(V.t[j] - tq), j - 1, j)
    ok = np.abs(V.t[pick] - tq) < 0.1
    d = V.pos[pick] + np.array([0.0, 0.0, TARGET_Z]) - S.eye[idx]
    dist = np.maximum(np.linalg.norm(d, axis=1), 1.0)
    radius = np.degrees(np.arctan(HIT_RADIUS / dist))
    return np.where(ok, angle_between(S.view[idx], d) / radius, np.inf)


def infer_hits(tracks, ffa):
    """Reconstruct hits from health drops. Returns {playerid: (burst onset ticks, landed flags)}.

    A burst of fire is a run of ticks with the fire button held, counted from its first tick. For every drop in
    a living player's health (not from warm-up health), look for enemy bursts that were firing within
    HIT_BEFORE_S before to HIT_AFTER_S after it, with the crosshair within HIT_MAX_NORM hull radii of that
    player. The closest one gets the hit. Prints how many drops could be attributed (unattributed drops are
    falls, world damage, a shot the log cannot connect, or a hit with no matching fire tick).
    """
    info = {}
    for P in tracks:
        on = np.r_[False, P.fire[1:] & ~P.fire[:-1]] & P.alive
        info[P.id] = {"onset": np.flatnonzero(on), "bid": np.cumsum(on), "landed": set()}
    events = attributed = 0
    for V in tracks:
        h = V.health
        dt = np.diff(V.t)
        for k in np.flatnonzero((h[:-1] > 0) & (h[:-1] <= HIT_MAX_HEALTH) & (h[1:] < h[:-1]) & (dt <= MAX_DT)) + 1:
            events += 1
            td, best = V.t[k], None
            for S in tracks:
                if S.id == V.id or (not ffa and S.team == V.team):
                    continue
                i0 = np.searchsorted(S.t, td - HIT_BEFORE_S)
                i1 = np.searchsorted(S.t, td + HIT_AFTER_S, side="right")
                idx = np.arange(i0, i1)
                idx = idx[S.fire[idx] & S.alive[idx]] if len(idx) else idx
                if len(idx) == 0:
                    continue
                e = _aim_norm(S, V, idx)
                m = int(np.argmin(e))
                if e[m] <= HIT_MAX_NORM and (best is None or e[m] < best[0]):
                    best = (e[m], S.id, int(info[S.id]["bid"][idx[m]]))
            if best is not None and best[2] > 0:
                info[best[1]]["landed"].add(best[2])
                attributed += 1
    if events:
        print(f"  hit inference: {events} health drops, {attributed} attributed to a shooter "
              f"({100 * attributed / events:.0f}%)", file=sys.stderr)
    return {pid: (d["onset"], np.array([(b + 1) in d["landed"] for b in range(len(d["onset"]))], dtype=bool))
            for pid, d in info.items()}


def is_ffa(tracks):
    """Team game only if at least two team values each have two or more players; otherwise free-for-all.

    One player with an odd team value (seen in real logs) must not turn a free-for-all into a team game.
    """
    counts = pd.Series([tr.team for tr in tracks]).value_counts()
    return int((counts >= 2).sum()) < 2


def extract(df, window, include_bots=False):
    """Returns (features, shot table): one feature row per player and session, or per window if `window` is
    given. The shot table has one row per shot with its normalized error, distance and target crossing speed,
    for the difficulty adjustment."""
    rows, shots = [], []
    for sid, sdf in df.groupby("session"):
        r, sh = _extract_session(sid, sdf, window, include_bots)
        rows += r
        shots += sh
    return pd.DataFrame(rows), pd.DataFrame(shots)


def _extract_session(sid, df, window, include_bots):
    tracks = [Track(g) for _, g in df.groupby("playerid") if len(g) > 2]
    ffa = is_ffa(tracks)
    hits = infer_hits(tracks, ffa)
    rows, shots = [], []
    for P in tracks:
        if P.bot and not include_bots:
            continue
        if window is None and P.t[-1] - P.t[0] < MIN_SESSION_S:
            print(f"  session {sid} {P.name}: only {P.t[-1] - P.t[0]:.0f} s logged, skipped in session mode",
                  file=sys.stderr)
            continue
        if REWIND_S is None:
            rewind, sharp = estimate_rewind(P, tracks, ffa)
        else:
            rewind, sharp = REWIND_S, float("nan")
        print(f"  session {sid} {P.name}: rewind {rewind * 1000:.0f} ms, sharpness {sharp:.2f}", file=sys.stderr)
        err = nearest_enemy_error(P, tracks, ffa, rewind)
        _, dist, cross = nearest_enemy_info(P, tracks, ffa, rewind)
        radius = np.degrees(np.arctan(HIT_RADIUS / np.maximum(dist, 1.0)))     # angular radius of the target's hull
        errn = err / radius
        t0 = P.t[0]
        if window is None:
            spans = [(0, t0, P.t[-1] + 1e-6)]                                  # the whole session
        else:
            spans = [(w, t0 + w * window, t0 + (w + 1) * window) for w in range(int((P.t[-1] - t0) // window) + 1)]
        onset = np.where(P.fire[1:] & ~P.fire[:-1])[0] + 1
        for k in onset[~np.isnan(errn[onset])]:
            shots.append({"session": sid, "playerid": P.id,
                          "window": 0 if window is None else int((P.t[k] - t0) // window),
                          "err_norm": float(errn[k]), "dist": float(dist[k]), "angspeed": float(cross[k])})
        for w, lo, hi in spans:
            f = window_features(P, err, errn, lo, hi, sharp, hits[P.id])
            if f:
                rows.append({"session": sid, "playerid": P.id, "name": P.name, "window": w, "t_start": lo, "rewind_s": rewind, **f})
    return rows, shots


def describe(df):
    """Print a data-quality summary so sparse or odd logs are obvious before any scoring."""
    for (sid, pid), g in df.groupby(["session", "playerid"]):
        dt = np.diff(g.servertime.to_numpy())
        hz = 1.0 / np.median(dt) if len(dt) else float("nan")
        shots = int(((g.fire.to_numpy() > 0.5)[1:] & ~(g.fire.to_numpy() > 0.5)[:-1]).sum())
        names = g["name"][g["name"] != ""]
        label = f' "{names.mode().iloc[0]}"' if len(names) else ""
        print(f"  session {int(sid)} player {int(pid)}{label}: {len(g)} rows, ~{hz:.0f} ticks/s, {int((g.fire > 0.5).sum())} firing rows, "
              f"{shots} shots, {100 * (g.health > 0).mean():.0f}% alive, bot={int(round(g.bot.mean()))}",
              file=sys.stderr)
        if shots < 20:
            print(f"    note: only {shots} shots. Aim-error features need combat; record sessions with more fighting.",
                  file=sys.stderr)


def fit_difficulty(shots):
    """Typical normalized shot error for each difficulty bin, from the baseline players' shots.

    Difficulty = how far the target is and how fast it crosses the shooter's view. Each is split at the
    baseline median, giving four bins (near/far x slow/fast). A bin with fewer than 10 shots uses the overall
    median. Returns None when there are too few baseline shots.
    """
    if shots.empty:
        return None
    s = shots.dropna(subset=["err_norm", "dist", "angspeed"])
    if len(s) < MIN_DIFFICULTY_SHOTS:
        return None
    d_cut, w_cut = float(s.dist.median()), float(s.angspeed.median())
    overall = float(s.err_norm.median())
    table = {}
    for far in (0, 1):
        for fast in (0, 1):
            sub = s[((s.dist >= d_cut).astype(int) == far) & ((s.angspeed >= w_cut).astype(int) == fast)]
            table[(far, fast)] = float(sub.err_norm.median()) if len(sub) >= 10 else overall
    return {"d_cut": d_cut, "w_cut": w_cut, "table": table}


def add_adjusted(feats, shots, model):
    """Adds shot_err_adj_median: per window, the median of (shot error / typical error for its difficulty)."""
    if model is None or feats.empty or shots.empty:
        return feats
    s = shots.dropna(subset=["err_norm", "dist", "angspeed"]).copy()
    far = (s.dist >= model["d_cut"]).astype(int).to_numpy()
    fast = (s.angspeed >= model["w_cut"]).astype(int).to_numpy()
    expected = np.array([max(model["table"][(a, b)], 0.1) for a, b in zip(far, fast)])
    s["err_adj"] = s.err_norm.to_numpy() / expected
    agg = s.groupby(["session", "playerid", "window"])["err_adj"].agg(["median", "size"]).reset_index()
    agg = agg[agg["size"] >= MIN_SHOTS].rename(columns={"median": "shot_err_adj_median"}).drop(columns="size")
    return feats.merge(agg, on=["session", "playerid", "window"], how="left")


# ---------------------------------------------------------------- scoring
def fit_baseline(feats):
    """Robust centre and spread (median and MAD) of each criterion over legitimate windows.

    The spread never goes below MIN_SCALE for that criterion (see above).
    """
    base = {}
    for k in (ACTIVE or FEATURES):
        x = feats[k].dropna().to_numpy(float) if k in feats else np.array([])
        if len(x) < 5:
            continue
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med))) * 1.4826
        base[k] = (med, max(mad, 0.05 * abs(med), MIN_SCALE.get(k, 0.0), 1e-6))
    return base


def score(feats, base):
    out = feats.copy()
    contrib = {}
    for k, (med, sc) in base.items():
        if k in out:
            contrib[k] = np.clip(DIRECTION[k] * (out[k] - med) / sc, -3, 6)
    zdf = pd.DataFrame(contrib)
    raw = zdf.mean(axis=1, skipna=True)
    out["raw"] = raw
    out["suspicion"] = 100 / (1 + np.exp(-1.5 * (raw - 2.0)))     # raw 0 -> ~5, raw 2 -> 50, raw 4 -> ~95
    out["top_reasons"] = [", ".join(f"{k}={out.loc[i, k]:.2f}(z{zdf.loc[i, k]:+.1f})"
                                    for k in zdf.loc[i].dropna().sort_values(ascending=False).index[:3])
                          for i in out.index]
    return out


def common_reasons(tops, n=3):
    """The criteria that most often appear among a player's per-window top three, as 'name k/N' (N = windows)."""
    keys = [item.split("=")[0] for t in tops if isinstance(t, str) and t for item in t.split(", ")]
    counts = pd.Series(keys).value_counts()
    return ", ".join(f"{k} {c}/{len(tops)}" for k, c in counts.head(n).items())


def summarize(scored, by_window=False):
    g = scored.groupby(["session", "playerid"])
    if by_window:
        return pd.DataFrame({
            "name": g["name"].first(),
            "windows": g.size(),
            "median_score": g.suspicion.median().round(1),
            "max_score": g.suspicion.max().round(1),
            "share_over_50": g.suspicion.apply(lambda s: (s > 50).mean()).round(2),
            "rewind_ms": (g["rewind_s"].first() * 1000).round(0),
            "lock_sharpness": g["lock_sharpness"].first().round(2) if "lock_sharpness" in scored else np.nan,
            "hit_rate": g["n_hits"].sum() / g["n_shots"].sum().clip(lower=1) if "n_hits" in scored else np.nan,
            "common_reasons": g["top_reasons"].apply(common_reasons),
        }).sort_values("max_score", ascending=False)
    out = pd.DataFrame({
        "name": g["name"].first(),
        "score": g.suspicion.first().round(1),
        "shots": g["n_shots"].first() if "n_shots" in scored else np.nan,
        "hits": g["n_hits"].first() if "n_hits" in scored else np.nan,
        "hit_rate": g["hit_rate"].first().round(2) if "hit_rate" in scored else np.nan,
        "rewind_ms": (g["rewind_s"].first() * 1000).round(0),
        "lock_sharpness": g["lock_sharpness"].first().round(2) if "lock_sharpness" in scored else np.nan,
        "top_reasons": g["top_reasons"].first(),
    })
    return out.sort_values("score", ascending=False)


# ---------------------------------------------------------------- command line
def main():
    global REWIND_S, ACTIVE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["features", "score"])
    ap.add_argument("log", help="anticheat_ticks.csv from the server")
    ap.add_argument("--baseline", nargs="+", help="logs of known-legitimate play")
    ap.add_argument("--window", type=float, default=None,
                    help="window length in seconds (default: %g)" % DEFAULT_WINDOW_S)
    ap.add_argument("--session", action="store_true",
                    help="score each player's whole session instead of windows (needs about 8+ baseline player-sessions)")
    ap.add_argument("--include-bots", action="store_true", help="also analyze bot clients as subjects")
    ap.add_argument("--out")
    ap.add_argument("--rewind", type=float, default=None,
                    help="force one fixed rewind (seconds) for everybody; default estimates one per player")
    ap.add_argument("--features", help="comma-separated criteria to score with, for ablations (default: all six: %s)"
                                       % ",".join(FEATURES))
    ap.add_argument("--exclude", help="comma-separated criteria to leave out of the score")
    ap.add_argument("--show-baseline", action="store_true",
                    help="also print the baseline summary (baseline log processing, difficulty bins, median/spread "
                         "table); by default it is hidden, and warnings and notes are still shown")
    a = ap.parse_args()
    a.quiet_baseline = not a.show_baseline
    if a.session and a.window is not None:
        ap.error("use either --window or --session, not both")
    a.window = None if a.session else (a.window if a.window is not None else DEFAULT_WINDOW_S)
    chosen = [x for x in (a.features or ",".join(DEFAULT_FEATURES)).split(",") if x]
    chosen = [x for x in chosen if x not in (a.exclude or "").split(",")]
    unknown = [x for x in chosen + [y for y in (a.exclude or "").split(",") if y] if x not in FEATURES]
    if unknown:
        ap.error("unknown feature(s) %s; choose from %s" % (", ".join(unknown), ", ".join(FEATURES)))
    if not chosen:
        ap.error("no features left to score with")
    ACTIVE = chosen
    REWIND_S = a.rewind

    data = load(a.log)
    print("data summary:", file=sys.stderr)
    describe(data)
    print("scoring unit: " + ("whole sessions" if a.window is None else f"{a.window:g}-second windows"), file=sys.stderr)
    feats, shots = extract(data, a.window, a.include_bots)
    if feats.empty:
        sys.exit("no scoreable windows: need players with at least %d usable ticks per window" % MIN_TICKS)
    base_feats = None
    if a.baseline:
        with contextlib.redirect_stderr(io.StringIO()) if a.quiet_baseline else contextlib.nullcontext():
            parts = [extract(load(p), a.window, a.include_bots) for p in a.baseline]
        model = fit_difficulty(pd.concat([sh for _, sh in parts], ignore_index=True))
        if model is None:
            print("  note: too few baseline shots for the difficulty adjustment; shot_err_adj_median unavailable",
                  file=sys.stderr)
        elif not a.quiet_baseline:
            print("difficulty bins (split at baseline medians: distance %.0f units, target crossing %.1f deg/s):"
                  % (model["d_cut"], model["w_cut"]), file=sys.stderr)
            for (far, fast), v in sorted(model["table"].items()):
                print(f"  {'far' if far else 'near'}, {'fast' if fast else 'slow'} target: typical error {v:.2f} hull radii",
                      file=sys.stderr)
        feats = add_adjusted(feats, shots, model)
        base_feats = pd.concat([add_adjusted(f, sh, model) for f, sh in parts], ignore_index=True)
    if a.cmd == "features":
        feats.to_csv(a.out, index=False) if a.out else print(feats.round(3).to_string(index=False))
        return
    if not a.baseline:
        ap.error("score needs --baseline LOG [LOG ...] of known-legitimate play")
    base = fit_baseline(base_feats)
    if a.window is None and len(base_feats) < 8:
        print(f"  warning: the baseline has only {len(base_feats)} player-sessions; whole-session spreads are unreliable "
              "below about 8 (a tiny spread makes ordinary values look extreme). Add baseline logs or use --window.",
              file=sys.stderr)
    if not a.quiet_baseline:
        print("baseline (median, spread):", file=sys.stderr)
        for k, (med, sc) in base.items():
            print(f"  {k:24s} {med:10.3f} {sc:10.3f}", file=sys.stderr)
    if not base:
        sys.exit("baseline too small: need at least 5 scoreable %s per criterion"
                 % ("player-sessions" if a.window is None else "windows"))
    missing = [k for k in ACTIVE if k not in base]
    if missing:
        print("  note: not scored (baseline had too little data): " + ", ".join(missing), file=sys.stderr)
    scored = score(feats, base)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(summarize(scored, by_window=a.window is not None).to_string())
    if a.out:
        scored.to_csv(a.out, index=False)

if __name__ == "__main__":
    main()
