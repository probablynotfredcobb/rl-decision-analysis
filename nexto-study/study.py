"""
The study: take real 1v1 or 2v2 moments, play each one on with Nexto in every car, compare with what really happened.

  python study.py extract games.json replays/ data/1v1 --mode 1v1      real moments, 4 a second (about 1.5 s per game per core)
  python study.py facts   data/1v1                                     readable facts and zones for each moment, from both sides
  python study.py zones   data/1v1      chance of conceding per zone at five hand gaps, next to what the real players conceded
  python study.py change  data/1v1      the same dangerous moments with one thing changed: hands, or where the last man is
  python study.py position data/1v1     slower hands but a better-placed last man: does position win it back?
  python study.py rewind  data/1v1      real goals rewound: when did each stop being saveable?
  python study.py grip    data/1v1      how long a moment keeps deciding who scores (the same moment played 10 times)
  python study.py report  results/1v1   print the tables (also works on data/1v1)

Every command after `facts` replays the stored starting moments if the folder already has them and makes new ones if not.
Add --share 0.1 to any of them for a quick look on a tenth of the plays.

A moment is stored once and used twice, once from each side: rows 0..n-1 are blue's view, n..2n-1 are orange's with the
field turned around. "You" are always blue, attacking +y, with your net at -y. Drawn with +y up, +x is on the LEFT.
"""
import argparse, json, os, sys, time, warnings
import numpy as np

GAPS = (-4, -2, 0, 2, 4)                        # 67 ms steps; + = your hands faster than theirs, - = slower
BACK = (6, 5, 4, 3, 2.5, 2, 1.5, 1, .5)         # rewind steps, seconds before the goal
HZ, STEPS = 12, 72                              # ball path: 12 a second for 6 s
ZONES = {0: "beaten, ball carried down the middle", 1: "ball going in, out of reach, not back", 2: "ball going in, out of reach, back", 3: "ball going in, reachable, not back", 4: "ball going in, reachable, back",
         5: "they could score in 3.5 s, not back", 6: "they could score in 3.5 s, back", 7: "everything else"}

# ------------------------------------------------------------------ 1. real moments out of replays

def _car_row(c):
    p = c.physics
    return np.concatenate([p.position, p.linear_velocity, p.angular_velocity, p.rotation_mtx.reshape(9), [c.boost_amount, c.on_ground], np.array(c.wheels_with_contact, float),      # 0:18 pose, 18 boost, 19 on ground, 20:24 wheels
        [c.supersonic_time, c.boost_active_time, c.handbrake, c.has_jumped, c.is_holding_jump, c.is_jumping, c.jump_time, c.has_flipped, c.is_flipping, c.has_double_jumped, c.air_time_since_jump, c.flip_time],       # 24:36
        np.asarray(c.flip_torque, float), [c.is_autoflipping, c.autoflip_timer, c.autoflip_direction, c.is_demoed, c.demo_respawn_timer, c.hitbox_type]]).astype(np.float32)          # 36:39, 39:42, 42 demoed, 43 respawn timer, 44 hitbox

def _read(a):
    n, path, teams = a
    warnings.filterwarnings("ignore")
    from rlgym_tools.rocket_league.replays.convert import replay_to_rlgym
    from rlgym_tools.rocket_league.replays.parsed_replay import ParsedReplay
    B, C, P, A, M = [], [], [], [], []; last, stretch, live = -9, 0, False
    try:
        for f in replay_to_rlgym(ParsedReplay.load(path)):
            s = f.state; t = s.tick_count / 120; b = s.ball
            if t < last - 1 or t > last + 3: live = False
            if not live and np.linalg.norm(b.linear_velocity) > 50: live = True; stretch += 1          # the ball has moved: kickoff is over
            if live and t - last >= .25 and not s.goal_scored:
                ids = sorted(s.cars, key=lambda u: s.cars[u].team_num)
                if [s.cars[u].team_num for u in ids] == teams:                                       # skip any part where someone has left
                    w = f.next_scoring_team; B.append(np.concatenate([b.position, b.linear_velocity, b.angular_velocity])); C.append(np.stack([_car_row(s.cars[u]) for u in ids]))
                    P.append(np.array(s.boost_pad_timers)); A.append(np.stack([np.asarray(f.actions[u], float).reshape(-1)[:8] for u in ids])); M.append((n, stretch, t, 0 if w is None else (1 if w == 0 else -1), f.episode_seconds_remaining))
            if t - last >= .25 or t < last: last = t
            if f.scoreboard.go_to_kickoff or s.goal_scored: live = False
        err = None
    except Exception as e: err = f"{type(e).__name__}: {str(e)[:80]}"
    return n, err, *(np.array(v, np.float32) for v in (B, C, P, A)), np.array(M, np.float64)

def extract(games, replays, out, mode):
    """games.json rows need n, mode, repo, path (and optionally held_out). For your own replays: any list of {"n", "mode", "file"}."""
    import multiprocessing as mp
    g = [x for x in json.load(open(games)) if x["mode"] == mode]; teams = {"1v1": [0, 1], "2v2": [0, 0, 1, 1]}[mode]; os.makedirs(out, exist_ok=True); t0 = time.time()
    where = lambda x: x.get("file") or os.path.join(replays, x["repo"].replace("/", "__"), x["path"])
    with mp.get_context("spawn").Pool(os.cpu_count()) as P: res = P.map(_read, [(x["n"], where(x), teams) for x in g], chunksize=1)
    for r in res:
        if r[1]: print("skipped game", r[0], r[1])
    ok = [r for r in res if not r[1] and len(r[2])]; ball, car, pad, act, meta = (np.concatenate([r[k] for r in ok]) for k in range(2, 7))
    np.savez_compressed(f"{out}/moments.npz", ball=ball, car=car, pad=pad, act=act, meta=meta); json.dump(g, open(f"{out}/games.json", "w"))
    print(f"{len(ball)} moments from {len(ok)} games ({len(ball) / 240:.0f} minutes of play) in {time.time() - t0:.0f} s")

def _pad_opposites():
    from rlgym.rocket_league.common_values import BOOST_LOCATIONS as BL
    BL = np.array(BL)[:, :2]; return np.array([((BL + b) ** 2).sum(1).argmin() for b in BL])

def both_sides(d):
    """Every moment from blue's side, then from orange's with the field turned around."""
    m = np.load(f"{d}/moments.npz"); S = {k: m[k].astype(np.float32) for k in ("ball", "car", "pad", "act")}; k = S["car"].shape[1] // 2; o = np.r_[k:2 * k, 0:k]; f = np.array([-1, -1, 1], np.float32)
    b, c = S["ball"].copy(), S["car"][:, o].copy()
    for j in range(3): b[:, 3 * j:3 * j + 3] *= f; c[..., 3 * j:3 * j + 3] *= f
    c[..., 9:15] *= -1; T = dict(ball=b, car=c, pad=S["pad"][:, _pad_opposites()], act=S["act"][:, o])
    return {q: np.concatenate([S[q], T[q]]) for q in S}, m["meta"]

# ------------------------------------------------------------------ 2. facts and zones

def drive_table():
    """Distance covered driving straight: start speed (0..2300 by 100) x boost (0..100 by 10) x time."""
    v0, b0 = np.meshgrid(np.arange(0, 2301, 100.), np.arange(0, 101, 10.), indexing="ij"); v, b, x = v0.copy(), b0.copy(), np.zeros_like(v0); out = [x.copy()]; dt = 1 / 120
    for t in range(1, STEPS * 10 + 1):
        thr = np.where(v < 1400, 1600 - 1440 * v / 1400, np.where(v < 1410, 160 * (1410 - v) / 10, 0)); flips = np.where((b <= 0) & (v >= 1200), 350, 0)
        v = np.minimum(v + (thr + np.where(b > 0, 991.7, 0) + flips) * dt, np.where(b0 > 0, 2300, 2150)); b = np.maximum(b - 33.3 * dt, 0); x = x + v * dt
        if t % 10 == 0: out.append(x.copy())
    return np.stack(out, -1)

def _paths(ball, secs=10):
    """Leave the ball alone: its path for 6 s, which net it ends in (+1 theirs, -1 yours, 0 none) and when."""
    import RocketSim as rs, rlgym.rocket_league.sim as sim
    try: rs.init(os.path.join(list(sim.__path__)[0], "collision_meshes"))
    except Exception: pass                                                                           # already loaded in this process
    A = rs.Arena(rs.GameMode.SOCCAR); n = len(ball); path = np.empty((n, STEPS + 1, 3), np.float32); side, when = np.zeros(n, np.int8), np.full(n, 99., np.float32)
    for i, q in enumerate(ball.tolist()):
        s = rs.BallState(); s.pos, s.vel, s.ang_vel = rs.Vec(*q[:3]), rs.Vec(*q[3:6]), rs.Vec(*q[6:9]); A.ball.set_state(s); path[i, 0] = q[:3]
        for k in range(1, secs * HZ + 1):
            A.step(10); b = A.ball.get_state(); p = b.pos
            if k <= STEPS: path[i, k] = (p.x, p.y, p.z)
            if abs(p.y) > 5211: side[i], when[i] = (1 if p.y > 0 else -1), k / HZ
            if abs(p.y) > 5211 or abs(b.vel.x) + abs(b.vel.y) + abs(b.vel.z) < 40:
                if k < STEPS: path[i, k + 1:] = (p.x, p.y, p.z)
                break
    return path, side, when

def reach(path, car, D):
    """Rough seconds until each car can meet the ball on its path, capped at 6: recover, turn, drive, climb. Median error about 0.2 s against Nexto's own first touches."""
    n, P = car.shape[:2]; best = np.full((n, P), 6.0, np.float32); t = np.arange(STEPS + 1) / HZ
    for k in range(P):
        c = car[:, k]; R = c[:, 9:18].reshape(-1, 3, 3); fw = np.arctan2(R[:, 1, 0], R[:, 0, 0]); dead = c[:, 42] > 0
        air = (c[:, 19] == 0) & ~dead; h = np.maximum(c[:, 2] - 17, 0); land = np.where(air, (c[:, 5] + np.sqrt(np.maximum(c[:, 5] ** 2 + 4 * 325 * h, 0))) / 650, 0)
        dx, dy = path[..., 0] - c[:, None, 0], path[..., 1] - c[:, None, 1]; d = np.maximum(np.hypot(dx, dy) - 160, 0); off = np.abs((np.arctan2(dy, dx) - fw[:, None] + np.pi) % (2 * np.pi) - np.pi)
        off = np.where(np.hypot(dx, dy) < 160, 0, off); off = np.where(off > 2.4, .6 * (np.pi - off) + 1.0, off)                                          # facing away: a half-flip beats a wide turn
        u = np.maximum((c[:, None, 3] * dx + c[:, None, 4] * dy) / np.maximum(np.hypot(dx, dy), 1), 0)
        climb = np.maximum(path[..., 2] - 220, 0) / 900; near_air = air[:, None] & (d < 500) & (np.abs(path[..., 2] - c[:, None, 2]) < 400)
        wait = np.where(dead, c[:, 43] + .3, 0)[:, None] + np.where(near_air, 0, np.maximum(off / 2.9, land[:, None] * .6) + climb)
        go = np.clip((t[None] - wait) * HZ, 0, STEPS); gi = go.astype(int); vi, bi = np.clip(u / 100, 0, 23).round().astype(int), np.broadcast_to(np.clip(c[:, 18] / 10, 0, 10).round().astype(int)[:, None], u.shape)
        lo, hi = D[vi, bi, gi], D[vi, bi, np.minimum(gi + 1, STEPS)]; ok = (lo + (hi - lo) * (go - gi) >= d) & (t[None] >= wait)
        best[:, k] = np.where(ok.any(1), t[ok.argmax(1)], 6.0)
    return best

def facts(S, path, side, when, D):
    """One row per moment, "you" = blue. The zones use own_goal_in, spare, cover and threat; the rest is there for models."""
    ball, car = S["ball"], S["car"]; k = car.shape[1] // 2; E = reach(path, car, D); n = len(ball); I = np.arange(n); alive = car[..., 42] == 0
    you, them = E[:, :k].min(1), E[:, k:].min(1); bx = np.abs(ball[:, 0]); own = np.where(side == -1, when, 12.); their = np.where(side == 1, when, 12.)
    home = lambda x, y: np.hypot(np.maximum(np.abs(x) - 700, 0), y + 5120); net = np.where(alive[:, :k], home(car[:, :k, 0], car[:, :k, 1]), 9999); bn = home(ball[:, 0], ball[:, 1])
    p = path[I, np.clip((np.minimum(them, 6) * HZ).round().astype(int), 0, STEPS)]; shot = np.minimum(them, 6) + np.hypot(np.maximum(np.abs(p[:, 0]) - 800, 0), p[:, 1] + 5120) / 2600
    far = np.hypot(ball[:, 0], ball[:, 1] + 5120); sx = np.where(ball[:, 0] < 0, -1, 1); dist = np.where(alive, np.linalg.norm(car[..., :3] - ball[:, None, :3], axis=-1), 9999)
    F = dict(own_goal_in=own,                                   # seconds until an untouched ball is in your net (12 = it isn't going in)
             spare=own - you,                                   # that, minus how soon your quickest car can be on the ball
             cover=(bn - net.min(1)) / 1800,                    # how much nearer your net your best-placed car is than the ball, in seconds at 1800 u/s; > 0 means someone is "back"
             threat=np.minimum(own, shot),                      # seconds until they could have it in your net: reach the ball, then a 2600 u/s shot
             race=them - you, you=you, them=them, their_goal_in=their, behind=((car[:, :k, 1] < ball[:, None, 1] - 50) & alive[:, :k]).sum(1),
             ball_x=bx, ball_y=ball[:, 1], ball_z=ball[:, 2], ball_vside=ball[:, 3] * sx, ball_vy=ball[:, 4], ball_vz=ball[:, 5], ball_to_net=bn,
             speed_in=-(ball[:, 3] * ball[:, 0] + ball[:, 4] * (ball[:, 1] + 5120)) / np.maximum(far, 1), near=dist[:, :k].min(1), t_near=dist[:, k:].min(1),
             boost=np.where(alive, car[..., 18], 0)[:, :k].sum(1), t_boost=np.where(alive, car[..., 18], 0)[:, k:].sum(1), last_home=net.min(1), first_home=np.where(net > 9000, 0, net).max(1), air=((car[:, :k, 19] == 0) & alive[:, :k]).sum(1))
    return {q: np.asarray(v, np.float32) for q, v in F.items()}

def zone(F):
    """Thresholds were set once, on simulated 2v2 plays from 22 games (a small tree, rounded), and never refitted."""
    g, s, c, t = F["own_goal_in"] < 10, F["spare"], F["cover"], F["threat"]
    return np.select([g & (s <= 0) & (c <= 0), g & (s <= 0), g & (c <= 0), g, (t <= 3.5) & (c <= 0), t <= 3.5], [1, 2, 3, 4, 5, 6], 7).astype(np.uint8)

def carried(F):
    """The "triangle": they have the ball in the middle and are coming at your net, and none of you is goal side."""
    return (F["own_goal_in"] >= 10) & (F["cover"] <= 0) & (F["behind"] == 0) & (F["them"] <= .6) & (F["speed_in"] > 500) & (F["ball_x"] < 2500) & (F["ball_y"] < 1500) & (F["race"] < -.3)

def make_facts(d):
    import multiprocessing as mp
    S, meta = both_sides(d); n = len(meta); t0 = time.time(); D = drive_table()
    with mp.get_context("spawn").Pool(os.cpu_count()) as P: r = P.map(_paths, np.array_split(S["ball"][:n], max(8, n // 4000)), chunksize=1)
    path, side, when = (np.concatenate([x[j] for x in r]) for j in range(3)); out = []
    for v in (0, 1):                                                                                 # blue's side, then orange's
        for i in range(0, n, 20000):
            j = slice(i, min(i + 20000, n)); p = path[j].copy(); p[..., :2] *= -1 if v else 1; w = {q: x[v * n + j.start:v * n + j.stop] for q, x in S.items()}; out.append(facts(w, p, -side[j] if v else side[j], when[j], D))
    F = {q: np.concatenate([o[q] for o in out]) for q in out[0]}; held = {x["n"] for x in json.load(open(f"{d}/games.json")) if x.get("held_out")}; game = meta[:, 0].astype(int)
    np.savez_compressed(f"{d}/facts.npz", **F)
    np.savez_compressed(f"{d}/index.npz", game=np.r_[game, game].astype(np.int16), goal=np.tile(game * 1000 + meta[:, 1].astype(int), 2).astype(np.int32), t=np.tile(meta[:, 2], 2).astype(np.float32), sec=np.tile(meta[:, 4], 2).astype(np.float32),
        concede=np.r_[meta[:, 3] == -1, meta[:, 3] == 1], zone=zone(F), carried=carried(F), cover=F["cover"].astype(np.float16), held=np.isin(np.r_[game, game], list(held)))
    print(f"{2 * n} rows in {time.time() - t0:.0f} s")

# ------------------------------------------------------------------ 3. the four experiments

def _pool(d, x):
    """Moments an experiment may start from: the held-out games if some were set aside, and in 1v1 only the games with a known rank."""
    k = x["held"] if x["held"].any() else np.ones(len(x["game"]), bool); g = json.load(open(f"{d}/games.json")) if os.path.exists(f"{d}/games.json") else []; ranked = {q["n"] for q in g if q.get("rank")}
    return k & np.isin(x["game"], list(ranked)) if ranked and ranked != {q["n"] for q in g} else k

def _some(a, share): return a if share >= 1 else a[np.sort(np.random.default_rng(1).choice(len(a), max(1, int(len(a) * share)), replace=False))]

def run_zones(d, share=1, starts=500, plays=2, seed=71):
    from sim import play
    f = f"{d}/zones.npz"; x = np.load(f"{d}/index.npz"); rng = np.random.default_rng(3)
    if os.path.exists(f): z = np.load(f); u = np.unique(np.column_stack([z["zone"], z["ix"]]), axis=0); picks = u
    else: ok = _pool(d, x); picks = np.concatenate([np.column_stack([np.full(len(q), z), q]) for z in range(8) for k in [np.flatnonzero(ok & (x["carried"] if z == 0 else x["zone"] == z))] if len(k) for q in [rng.choice(k, min(starts, len(k)), replace=False)]])
    picks = _some(picks, share); S, _ = both_sides(d); ix, tag = np.tile(np.repeat(picks[:, 1], plays), 5), np.tile(np.repeat(picks[:, 0], plays), 5); gap = np.repeat(GAPS, plays * len(picks)); t = time.time()
    who, when, touch = play(S, ix, gap, seed=seed); print(f"{len(ix)} plays in {time.time() - t:.0f} s"); np.savez_compressed(f if share >= 1 else f"{d}/zones_quick.npz", ix=ix, gap=gap, who=who, when=when, zone=tag)

def _risk(d, z):
    """Chance of conceding within 6 s at equal hands, for every moment: a model of the simulated plays only."""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    X = np.column_stack(list(np.load(f"{d}/facts.npz").values())); m = H(max_iter=300, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=5, monotonic_cst=[0] * X.shape[1] + [-1])
    return m.fit(np.column_stack([X[z["ix"]], z["gap"]]), z["who"] == -1).predict_proba(np.column_stack([X, np.zeros(len(X))]))[:, 1]

CHANGES = ["equal hands", "hands 133 ms faster", "hands 267 ms faster", "hands 133 ms slower", "hands 267 ms slower", "last man 1,000 deeper", "last man 2,000 deeper", "last man in goal", "full boost", "last man 1,000 further up"]
def _changed(S, ix, v):
    T = {q: S[q][ix].copy() for q in S}; c = T["car"]; k = c.shape[1] // 2; I = np.arange(len(ix)); d = np.where(c[:, :k, 42] > 0, 99999, np.hypot(c[:, :k, 0], c[:, :k, 1] + 5120)); j = d.argmin(1)       # last man = nearest your net
    by = {5: 1000., 6: 2000., 7: 99999., 9: -1000.}.get(v)
    if by: p = c[I, j, :2]; to = np.array([0, -4950.]) - p; L = np.maximum(np.linalg.norm(to, axis=1), 1); q = p + to / L[:, None] * np.minimum(by, L)[:, None]; c[I, j, :2] = np.clip(q, [-3900, -4950], [3900, 4950])
    if v == 8: c[:, :k, 18] = 100
    return T, {1: 2, 2: 4, 3: -2, 4: -4}.get(v, 0)

def run_change(d, share=1, starts=700, plays=6, seed=81):
    from sim import play
    f = f"{d}/change.npz"; S, _ = both_sides(d)
    if os.path.exists(f): p = np.load(f)["ix"]
    else:
        x = np.load(f"{d}/index.npz"); r = _risk(d, np.load(f"{d}/zones.npz")); k = S["car"].shape[1] // 2; c = S["car"]; ok = _pool(d, x) & (r > .1) & (r < .8) & (c[..., 42] == 0).all(1) & (c[:, :k, 19] > 0).all(1) & (c[:, :k, 2] < 40).all(1)
        q = np.flatnonzero(ok); p = np.random.default_rng(9).choice(q, min(starts, len(q)), replace=False)
    p = _some(p, share); T, lag = zip(*[_changed(S, p, v) for v in range(len(CHANGES))]); A = {q: np.concatenate([t[q] for t in T]) for q in S}; lag = np.repeat(lag, len(p)); j = np.repeat(np.arange(len(lag)), plays); t = time.time()
    who, _, _ = play(A, j, lag[j], seed=seed); print(f"{len(j)} plays in {time.time() - t:.0f} s"); np.savez_compressed(f if share >= 1 else f"{d}/change_quick.npz", ix=p, who=who.reshape(len(CHANGES), len(p), plays), names=np.array(CHANGES))

SPOTS = ["where they were", "2,000 deeper", "in goal", "a quarter of the way out to the ball", "halfway to the ball", "three quarters of the way to the ball"]
def _placed(S, ix, v):
    """The same moments with your last man somewhere else. Spots 3-5 are on the line from your net to the ball, facing it and rolling toward it."""
    T, _ = _changed(S, ix, {1: 6, 2: 7}.get(v, 0))
    if v < 3: return T
    c = T["car"]; k = c.shape[1] // 2; I = np.arange(len(ix)); j = np.where(c[:, :k, 42] > 0, 99999, np.hypot(c[:, :k, 0], c[:, :k, 1] + 5120)).argmin(1); net = np.array([0, -4950.]); b = T["ball"][:, :2]
    q = np.clip(net + (b - net) * (v - 2) / 4, [-3900, -4950], [3900, 4950]); gap = np.linalg.norm(c[:, :, :2] - q[:, None], axis=-1); gap[I, j] = 9999; free = gap.min(1) > 200                # leave him where he was if a car is already there
    a = np.arctan2(b[:, 1] - q[:, 1], b[:, 0] - q[:, 0]); x, y = np.cos(a), np.sin(a); w = np.zeros((len(ix), 45), np.float32); w[:, :2] = q; w[:, 2] = 17; w[:, 3], w[:, 4] = 600 * x, 600 * y
    w[:, 9], w[:, 12], w[:, 10], w[:, 13], w[:, 17] = x, y, -y, x, 1; w[:, 18] = c[I, j, 18]; w[:, 19:24] = 1; w[:, 44] = c[I, j, 44]; c[I[free], j[free]] = w[free]; T["act"][I[free], j[free]] = [1, 0, 0, 0, 0, 0, 0, 0]
    return T

def run_position(d, share=1, starts=350, plays=10, seed=84):
    """Slower hands, better position: can being in the right place win back what slow hands lose?"""
    from sim import play
    f = f"{d}/position.npz"; S, _ = both_sides(d); p = np.load(f)["ix"] if os.path.exists(f) else np.sort(np.random.default_rng(10).choice(np.load(f"{d}/change.npz")["ix"], starts, replace=False)); p = _some(p, share)
    T = [_placed(S, p, v) for v in range(len(SPOTS))]; A = {q: np.concatenate([t[q] for t in T]) for q in S}; n = len(SPOTS) * len(p); j = np.tile(np.repeat(np.arange(n), plays), 3); t = time.time()
    who, _, _ = play(A, j, np.repeat([0, -2, -4], n * plays), seed=seed); print(f"{len(j)} plays in {time.time() - t:.0f} s"); np.savez_compressed(f if share >= 1 else f"{d}/position_quick.npz", ix=p, who=who.reshape(3, len(SPOTS), len(p), plays), names=np.array(SPOTS))

def run_rewind(d, share=1, goals=400, plays=10, seed=82):
    from sim import play
    f = f"{d}/rewind.npz"; x = np.load(f"{d}/index.npz")
    if os.path.exists(f): z = np.load(f); rows, gl, bk = z["row"], z["goal"], z["back"]
    else:
        ok = x["concede"] & (_pool(d, x) if not x["held"].any() else True); u = np.unique(x["goal"][ok]); u = np.random.default_rng(9).choice(u, min(goals, len(u)), replace=False); rows, gl, bk = [], [], []
        for g in u:
            k = np.flatnonzero(x["concede"] & (x["goal"] == g))
            for b in BACK:
                i = k[np.abs(x["sec"][k] - b).argmin()]
                if abs(x["sec"][i] - b) < .18: rows.append(i); gl.append(g); bk.append(b)
        rows, gl, bk = map(np.array, (rows, gl, bk))
    if share < 1: keep = np.isin(gl, _some(np.unique(gl), share)); rows, gl, bk = rows[keep], gl[keep], bk[keep]
    S, _ = both_sides(d); ix = np.tile(np.repeat(rows, plays), 2); t = time.time(); who, _, _ = play(S, ix, np.repeat([0, 4], len(rows) * plays), seed=seed); print(f"{len(ix)} plays in {time.time() - t:.0f} s")
    np.savez_compressed(f if share >= 1 else f"{d}/rewind_quick.npz", row=rows, goal=gl, back=bk, who=who.reshape(2, len(rows), plays))

def run_grip(d, share=1, starts=3000, plays=10, seed=83):
    from sim import play
    f = f"{d}/grip.npz"; x = np.load(f"{d}/index.npz"); n = len(x["game"]) // 2; k = np.flatnonzero((_pool(d, x) if not x["held"].any() else np.ones(2 * n, bool))[:n])
    p = _some(np.load(f)["pick"] if os.path.exists(f) else np.random.default_rng(9).choice(k, min(starts, len(k)), replace=False), share); S, _ = both_sides(d); t = time.time()
    who, when, _ = play(S, np.repeat(p, plays), np.zeros(len(p) * plays, int), seconds=15, seed=seed); print(f"{len(who)} plays in {time.time() - t:.0f} s"); np.savez_compressed(f if share >= 1 else f"{d}/grip_quick.npz", pick=p, who=who.reshape(-1, plays), when=when.reshape(-1, plays))

# ------------------------------------------------------------------ 4. tables

def _ci(v, game, k=1000):
    """95% range, resampling whole games: moments from one game are not independent."""
    u, i = np.unique(game, return_inverse=True); s, n = np.bincount(i, v), np.bincount(i); j = np.random.default_rng(0).integers(len(u), size=(k, len(u))); return np.quantile(s[j].sum(1) / n[j].sum(1), [.025, .975])

def _grip(y, ok):
    """Share of the yes/no variation that belongs to the starting moment (one-way ANOVA, unequal counts)."""
    m = ok.sum(1); k = m >= 2; y, ok, m = y[k], ok[k], m[k]; p = (y * ok).sum(1) / m; g = (y * ok).sum() / m.sum(); N = len(m); n0 = (m.sum() - (m ** 2).sum() / m.sum()) / (N - 1)
    b = (m * (p - g) ** 2).sum() / (N - 1); w = (m * p * (1 - p)).sum() / (m.sum() - N); return (b - w) / (b + (n0 - 1) * w)

def report(d, quick=False):
    q = "_quick" if quick else ""; x = np.load(f"{d}/index.npz"); within = x["concede"] & (x["sec"] <= 6); ok = _pool(d, x); have = lambda f: os.path.exists(f"{d}/{f}{q}.npz"); T = {}; pc = lambda v: f"{100 * v:.0f}"
    real = _pool(d, x) if not x["held"].any() else np.ones(len(ok), bool)                                     # the zones came from simulated plays only, so every game counts for the real rates
    if have("zones"):
        z = np.load(f"{d}/zones{q}.npz"); L = z["who"] == -1; print("\nChance of conceding within 6 s, %\n\n| Zone | Share of play | Hands 267 slower | 133 slower | Equal | 133 faster | 267 faster | Real players |\n|---|---|---|---|---|---|---|---|")
        for k in list(range(1, 8)) + [0]:
            m = z["zone"] == k; r = real & (x["carried"] if k == 0 else x["zone"] == k)
            if not m.any(): continue
            s = [L[m & (z["gap"] == g)].mean() for g in GAPS]; e = m & (z["gap"] == 0); a, b = _ci(L[e].astype(float), x["game"][z["ix"][e]]); c, f = _ci(within[r].astype(float), x["game"][r]); T[f"zone {k}"] = dict(name=ZONES[k], share=float(r.sum() / real.sum()), sim=[float(v) for v in s], real=float(within[r].mean()), real_range=[float(c), float(f)], goals=int(len(np.unique(x["goal"][r & within]))))
            print(f"| {ZONES[k]} | {100 * r.sum() / real.sum():.1f}% | {pc(s[0])} | {pc(s[1])} | {pc(s[2])} ({pc(a)}-{pc(b)}) | {pc(s[3])} | {pc(s[4])} | {pc(within[r].mean())} ({pc(c)}-{pc(f)}), {T[f'zone {k}']['goals']} goals |")
        if all((z["zone"] == k).any() for k in range(1, 8)):
            sh = {k: (x["zone"][real] == k).mean() for k in range(1, 8)}; r = {(k, g): L[(z["zone"] == k) & (z["gap"] == g)].mean() for k in range(1, 8) for g in GAPS}; swap = {1: 2, 3: 4, 5: 6}      # an estimate: every "not back" moment gets the odds of its "back" twin
            all_, back_ = ({g: sum(sh[k] * r[(m.get(k, k), g)] for k in sh) for g in GAPS} for m in ({}, swap)); T["any 6 s"] = {str(g): [float(all_[g]), float(back_[g])] for g in GAPS}
            print("\nAny 6 seconds of play, zones weighted by how often they happen: chance of conceding, %\n\n| Hands | positioned as these players were | never caught upfield (estimate) |\n|---|---|---|"); [print(f"| {n} | {100 * all_[g]:.1f} | {100 * back_[g]:.1f} |") for g, n in ((0, "equal"), (-2, "133 ms slower"), (-4, "267 ms slower"))]
    if have("change"):
        z = np.load(f"{d}/change{q}.npz"); W = (z["who"] == -1).mean(-1); back = x["cover"][z["ix"]] > 0; g = x["game"][z["ix"]]; print(f"\nOne thing changed, {len(back)} dangerous moments: chance of conceding within 6 s, %, and the change with its 95% range\n\n| Change | Nobody back ({(~back).sum()}) | Someone back ({back.sum()}) |\n|---|---|---|")
        for v, nm in enumerate(z["names"]):
            o = []
            for k in (~back, back): a, b = _ci((W[v] - W[0])[k], g[k]) if v else (0, 0); o.append(f"{100 * W[v][k].mean():.0f}" + (f" ({100 * (W[v] - W[0])[k].mean():+.0f}, {100 * a:+.0f} to {100 * b:+.0f})" if v else "")); T.setdefault(f"change {nm}", []).append(float(W[v][k].mean()))
            print(f"| {nm} | {o[0]} | {o[1]} |")
    if have("position"):
        z = np.load(f"{d}/position{q}.npz"); L = (z["who"] == -1).astype(float); g = x["game"][z["ix"]]; back = x["cover"][z["ix"]] > 0; h = L.shape[-1] // 2; A, B = L[..., :h].mean(-1), L[..., h:].mean(-1); I = np.arange(L.shape[2]); base = L[0, 0].mean(-1); names = [str(n) for n in z["names"]]
        best = lambda k: (B[k][A[k].argmin(0), I] + A[k][B[k].argmin(0), I]) / 2                         # choose the spot on half the plays, score it on the other half
        for nm, k in (("All of them", np.ones(len(I), bool)), ("Nobody back", ~back), ("Someone back", back)):
            print(f"\nYour last man moved, {nm.lower()} ({k.sum()} moments): chance of conceding within 6 s, %. In brackets: change from equal hands where they were, 95% range\n\n| Hands | " + " | ".join(names) + " | best of the six |\n|---|" + "---|" * (len(names) + 1))
            for v, hn in enumerate(("equal", "133 ms slower", "267 ms slower")):
                o = []
                for r in [L[v, j].mean(-1) for j in range(len(names))] + [best(v)]: a, b = _ci((r - base)[k], g[k]); o.append(f"{100 * r[k].mean():.0f} ({100 * (r - base)[k].mean():+.0f}, {100 * a:+.0f} to {100 * b:+.0f})")
                print(f"| {hn} | " + " | ".join(o) + " |"); T[f"position {nm}, {hn}"] = [float(L[v, j].mean(-1)[k].mean()) for j in range(len(names))] + [float(best(v)[k].mean())]
    if have("rewind"):
        z = np.load(f"{d}/rewind{q}.npz"); P = (z["who"] == -1).mean(-1); G, B = np.unique(z["goal"]), list(BACK); M = np.full((2, len(G), len(B)), np.nan); M[:, np.searchsorted(G, z["goal"]), [B.index(b) for b in z["back"]]] = P
        print(f"\nReal goals rewound ({len(G)}): average chance of conceding within 6 s, %\n\n| Seconds before the goal | " + " | ".join(f"{b:g}" for b in B) + " |\n|---|" + "---|" * len(B))
        for h, nm in ((0, "Equal hands"), (1, "Conceding side 267 ms faster")): v = np.nanmean(M[h], 0); T[f"rewind {nm}"] = [float(a) for a in v]; print(f"| {nm} | " + " | ".join(pc(a) for a in v) + " |")
        f = ~np.isnan(M[0, :, B.index(3):]).any(1); A = M[0][f]; gone = np.array([next((B[k] for k in range(len(B)) if not np.isnan(r[k]) and (np.nan_to_num(r[k:], nan=1) >= .7).all()), 0) for r in A]); T["gone by"] = {str(b): float((gone >= b).mean()) for b in B}
        print("| Lost for good by then (70%+ from there on) | " + " | ".join(pc((gone >= b).mean()) for b in B) + " |"); print(f"\nStill under 50% one second out: {pc((A[:, B.index(1)] < .5).mean())}% of goals")
    if have("grip"):
        z = np.load(f"{d}/grip{q}.npz"); w, t = z["who"].astype(int), z["when"]; W, U = np.concatenate([w, -w]), np.concatenate([t, t]); print(f"\nHow much of who concedes is set by the starting moment ({len(w)} moments, {w.shape[1]} plays each)\n\n| Window | Share due to the moment |\n|---|---|")
        for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 9), (9, 15)):
            k = (W == 0) | (U > lo); y = ((W == -1) & (U <= hi) & k).astype(float); n = len(w); r = np.random.default_rng(0); o = [_grip(y[j], k[j]) for _ in range(200) for i in [r.integers(n, size=n)] for j in [np.r_[i, i + n]]]; v = _grip(y, k); T[f"grip {lo}-{hi}"] = float(v); print(f"| {lo}-{hi} s | {100 * v:.1f}% ({100 * np.quantile(o, .025):.1f} to {100 * np.quantile(o, .975):.1f}) |")
    json.dump(T, open(f"{d}/tables{q}.json", "w"), indent=1)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("what", choices="extract facts zones change position rewind grip report".split()); a.add_argument("paths", nargs="+"); a.add_argument("--mode", default="1v1", choices=("1v1", "2v2")); a.add_argument("--share", type=float, default=1); a.add_argument("--quick", action="store_true", help="report on the --share runs"); o = a.parse_args()
    if o.what == "extract": extract(*o.paths, o.mode)
    elif o.what == "facts": make_facts(o.paths[0])
    elif o.what == "report": report(o.paths[0], o.quick)
    else: {"zones": run_zones, "change": run_change, "position": run_position, "rewind": run_rewind, "grip": run_grip}[o.what](o.paths[0], o.share)
