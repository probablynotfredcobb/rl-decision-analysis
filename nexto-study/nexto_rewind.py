"""
nexto_rewind.py - for every goal in your 1v1, 2v2 or 3v3 replays: when did it stop being saveable?

It rewinds each goal, drops Nexto into every car at that exact moment (position, spin, speed, boost,
jumps used, pads), plays it out many times, and counts how often the same side concedes within 6 seconds.

Setup (no Rocket League install, no GPU needed; setup.sh does the same with exact versions):
  pip install "numpy>=2" rocketsim "torch==2.7.1" pandas pyarrow           # newer torch dropped the loader Nexto's file needs
  pip install --no-deps rlgym rlgym-api rlgym-rocket-league rlgym-tools    # they ask for numpy<2 but run fine on 2
  git clone https://github.com/Rolv-Arild/Necto                      # model is rlbot-support/Nexto/nexto-model.pt
Nexto is licensed CC BY-NC-SA 4.0: fine for research, not for a paid product.

Run:
  python nexto_rewind.py Necto/rlbot-support/Nexto/nexto-model.pt my_replays/ goals.csv [plays per moment, default 24]

goals.csv has one row per goal per rewind step:
  even         chance of conceding within 6 s with everyone's hands equal
  better_267   the same with the conceding side reacting 267 ms faster than the other side
  goal_side    how many of the conceding side's cars were nearer their net than the ball was
  mode         1, 2 or 3 a side

In your own code: S = moments(path)[0]; who, when = play(S, ix, lag, model).
who is +1 if blue scored first, -1 if orange did, 0 if nobody did in time.

Limits: every car is treated as an Octane, and "worse hands" only means slower reactions.
"""
import csv, glob, multiprocessing as mp, os, sys, warnings
import numpy as np

GOAL_Y = 5120 + 91.25                                  # ball fully past the line
REWIND = (6, 5, 4, 3.5, 3, 2.5, 2, 1.5, 1, .5)         # seconds before the goal
FLIP = np.array([-1, -1, 1], np.float32)
PADS = np.array([
    (0, -4240, 70), (-1792, -4184, 70), (1792, -4184, 70), (-3072, -4096, 73), (3072, -4096, 73),
    (-940, -3308, 70), (940, -3308, 70), (0, -2816, 70), (-3584, -2484, 70), (3584, -2484, 70),
    (-1788, -2300, 70), (1788, -2300, 70), (-2048, -1036, 70), (0, -1024, 70), (2048, -1036, 70),
    (-3584, 0, 73), (-1024, 0, 70), (1024, 0, 70), (3584, 0, 73), (-2048, 1036, 70), (0, 1024, 70),
    (2048, 1036, 70), (-1788, 2300, 70), (1788, 2300, 70), (-3584, 2484, 70), (3584, 2484, 70),
    (0, 2816, 70), (-940, 3310, 70), (940, 3308, 70), (-3072, 4096, 73), (3072, 4096, 73),
    (-1792, 4184, 70), (1792, 4184, 70), (0, 4240, 70)], np.float32)


def _actions():
    a = []
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for hb in (0, 1):
                    if boost and throttle != 1: continue
                    a.append([throttle or boost, steer, 0, steer, 0, 0, boost, hb])
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump and yaw: continue
                        if pitch == roll == jump == 0: continue
                        a.append([boost, yaw, pitch, yaw, roll, jump, boost, jump == 1 and bool(pitch or yaw or roll)])
    return np.array(a, np.float32)                     # throttle steer pitch yaw roll jump boost handbrake


TABLE = _actions()


# ---------------------------------------------------------------- reading replays

def _car_row(c):
    p = c.physics
    return np.concatenate([p.position, p.linear_velocity, p.angular_velocity, p.rotation_mtx.reshape(9), [c.boost_amount, c.on_ground],
        np.array(c.wheels_with_contact, float), [c.supersonic_time, c.boost_active_time, c.handbrake, c.has_jumped, c.is_holding_jump,
        c.is_jumping, c.jump_time, c.has_flipped, c.is_flipping, c.has_double_jumped, c.air_time_since_jump, c.flip_time],
        np.asarray(c.flip_torque, float), [c.is_autoflipping, c.autoflip_timer, c.autoflip_direction, c.is_demoed, c.demo_respawn_timer]]).astype(np.float32)


def moments(path, before=REWIND):
    """The moments `before` seconds ahead of every goal. Returns (states, info) with info = (goal number, +1 blue / -1 orange scored, seconds before)."""
    from rlgym_tools.rocket_league.replays.convert import replay_to_rlgym
    from rlgym_tools.rocket_league.replays.parsed_replay import ParsedReplay
    stretches, now, size = [], [], 0
    for f in replay_to_rlgym(ParsedReplay.load(path)):
        s = f.state; ids = sorted(s.cars, key=lambda u: s.cars[u].team_num)
        teams = [s.cars[u].team_num for u in ids]; even = teams in ([0, 1], [0, 0, 1, 1], [0, 0, 0, 1, 1, 1])
        size = size or even * len(ids)                 # a stretch where somebody has left is ignored
        if even and len(ids) == size and f.next_scoring_team is not None and f.episode_seconds_remaining < max(before) + .3:
            now.append((f.episode_seconds_remaining, np.concatenate([s.ball.position, s.ball.linear_velocity, s.ball.angular_velocity]).astype(np.float32),
                        np.stack([_car_row(s.cars[u]) for u in ids]), np.array(s.boost_pad_timers, np.float32),
                        np.stack([np.asarray(f.actions[u], np.float32).reshape(-1)[:8] for u in ids]), 1 if f.next_scoring_team == 0 else -1))
        if s.goal_scored or f.scoreboard.go_to_kickoff:
            if now: stretches.append(now)
            now = []
    rows, info = [], []
    for n, g in enumerate(stretches):
        t = np.array([r[0] for r in g])
        for b in before:
            i = int(np.abs(t - b).argmin())
            if abs(t[i] - b) < .15: rows.append(g[i]); info.append((n + 1, g[i][5], b))
    if not rows: return None, []
    return {k: np.stack([r[j] for r in rows]) for j, k in enumerate(("ball", "car", "pad", "act"), 1)}, info


# ---------------------------------------------------------------- playing them out

def _inputs(pads, ball, car, prev):
    """What Nexto sees, one row per car. Matches its own nexto_obs.py to 4e-6 on real 2v2 states."""
    n, P = car.shape[:2]; E = P + 35
    kv = np.zeros((n, P, E, 24), np.float32)
    for me in range(P):
        s = FLIP if me >= P // 2 else np.ones(3, np.float32); v = kv[:, me]               # orange sees the field turned around
        for p in range(P):
            v[:, p, 1 if (p >= P // 2) == (me >= P // 2) else 2] = 1
            for j in range(5): v[:, p, 5 + 3 * j:8 + 3 * j] = car[:, p, 3 * j:3 * j + 3] * s
            v[:, p, 20:24] = car[:, p, 15:19]
        v[:, me, 0] = 1; v[:, P, 3] = 1; v[:, P + 1:, 4] = 1
        v[:, P, 5:8], v[:, P, 8:11], v[:, P, 17:20] = ball[:, :3] * s, ball[:, 3:6] * s, ball[:, 6:9] * s
        v[:, P + 1:, 5:8] = PADS * s; v[:, P + 1:, 20] = 0.12 + 0.88 * (PADS[:, 2] > 72); v[:, P + 1:, 21] = pads
    kv[..., 5:11] /= 2300; kv[..., 17:20] /= 5.5
    q = np.concatenate([kv[:, np.arange(P), np.arange(P)], prev], -1)[:, :, None]
    kv[..., 5:8] -= q[..., 5:8]
    th = np.arctan2(q[..., 11], q[..., 12])[..., None]; c, s = np.cos(th), np.sin(th)
    x, y = kv[..., 5:20:3].copy(), kv[..., 6:20:3].copy()
    kv[..., 5:20:3], kv[..., 6:20:3] = c * x - s * y, s * x + c * y
    return q.reshape(n * P, 1, 32), kv.reshape(n * P, E, 24)


def _car_state(rs, v):
    c = rs.CarState(); f = list(map(float, v)); dead = f[42] > 0
    R = np.eye(3) if dead else np.asarray(v[9:18], float).reshape(3, 3)
    c.pos, c.vel, c.ang_vel, c.rot_mat = rs.Vec(*f[0:3]), rs.Vec(*f[3:6]), rs.Vec(*f[6:9]), rs.RotMat(*map(float, R.T.flatten()))
    c.boost, c.is_on_ground, c.wheels_with_contact = f[18], f[19] > 0, tuple(x > 0 for x in f[20:24])
    c.supersonic_time, c.time_spent_boosting, c.handbrake_val = f[24], f[25], f[26]
    c.has_jumped, c.last_controls.jump, c.is_jumping, c.jump_time = f[27] > 0, f[28] > 0, f[29] > 0, f[30]
    c.has_flipped, c.is_flipping, c.has_double_jumped, c.air_time_since_jump, c.flip_time = f[31] > 0, f[32] > 0, f[33] > 0, f[34], f[35]
    c.flip_rel_torque = rs.Vec(*f[36:39]); c.is_auto_flipping, c.auto_flip_timer, c.auto_flip_torque_scale = f[39] > 0, f[40], f[41]
    c.is_demoed, c.demo_respawn_timer = dead, max(f[43], .01) if dead else 0.
    return c


def _worker(a):
    ball, car, pad, act0, lag, model, slots, seconds, beta, seed = a
    import torch, RocketSim as rs, rlgym.rocket_league.sim as sim
    torch.set_num_threads(1); rs.init(os.path.join(list(sim.__path__)[0], "collision_meshes"))
    net = torch.jit.load(model, map_location="cpu").eval(); rng = np.random.default_rng(seed)
    J, P = car.shape[:2]; n, T, M = min(slots, J), int(seconds * 15), int(lag.max()) + 1          # Nexto picks a new action every 67 ms
    A = [rs.Arena(rs.GameMode.SOCCAR, rs.MemoryWeightMode.LIGHT) for _ in range(n)]
    cars = [[x.add_car(rs.Team.BLUE if k < P // 2 else rs.Team.ORANGE) for k in range(P)] for x in A]; pads = [x.get_boost_pads() for x in A]
    where = np.array([(p.get_pos().x, p.get_pos().y) for p in pads[0]]); pix = np.array([((where - b[:2]) ** 2).sum(1).argmin() for b in PADS])
    who, when = np.zeros(J, np.int8), np.full(J, seconds, np.float32); job, step, live = np.full(n, -1), np.zeros(n, int), np.ones(n, bool)
    prev, hist = np.zeros((n, P, 8), np.float32), np.zeros((n, P, M, 8), np.float32); I, K = np.meshgrid(np.arange(n), np.arange(P), indexing="ij")
    rp, rb, rc, fl = np.zeros((n, 34), np.float32), np.zeros((n, 25), np.float32), np.zeros((n, P, 36), np.float32), np.zeros((n, P), np.float32); nxt = 0

    def load(i, j):
        b = rs.BallState(); q = list(map(float, ball[j])); b.pos, b.vel, b.ang_vel = rs.Vec(*q[:3]), rs.Vec(*q[3:6]), rs.Vec(*q[6:]); A[i].ball.set_state(b)
        for k in range(P): cars[i][k].set_state(_car_state(rs, car[j, k]))
        for p, t in zip(pads[i], pad[j].tolist()):
            s = rs.BoostPadState(); s.cooldown = t; s.is_active = t <= 0; p.set_state(s)
        job[i], step[i], prev[i], hist[i] = j, 0, act0[j], act0[j][:, None]                      # a slow car keeps doing what the player was doing

    def look(i):
        nonlocal nxt
        _, p, b, *cs = A[i].get_gym_state(); y = b[0][1]
        if live[i] and (abs(y) > GOAL_Y or step[i] >= T):
            if abs(y) > GOAL_Y: who[job[i]], when[job[i]] = (1 if y > 0 else -1), step[i] / 15
            if nxt < J: load(i, nxt); nxt += 1; _, p, b, *cs = A[i].get_gym_state()
            else: live[i] = False
        rp[i], rb[i] = p[0], b[0]
        for k in range(P): rc[i, k] = cs[k][0]; fl[i, k] = cars[i][k].get_state().has_flip_or_jump()

    for i in range(n): load(i, nxt); nxt += 1
    for i in range(n): look(i)
    cols, ctl = np.r_[11:14, 18:21, 24:27, 30:33, 21:24, 10, 7, 8], rs.CarControls()
    while live.any():
        C = np.concatenate([rc[..., cols], fl[..., None]], -1); C[..., 15] /= 100
        q, kv = _inputs(rp[:, pix], rb[:, np.r_[0:3, 7:10, 10:13]], C, prev)
        with torch.inference_mode(): L = net((torch.from_numpy(q), torch.from_numpy(kv), torch.zeros(len(q), P + 35)))[0].reshape(n * P, -1).numpy()
        if beta < 1:                                   # Nexto's own dial: 1 = best action, 0.5 = sample as it was trained
            L = L * np.log((beta + 1) / (1 - beta)) / np.log(3) - np.log(-np.log(rng.random(L.shape) + 1e-12) + 1e-12)
        prev[:] = TABLE[L.argmax(-1)].reshape(n, P, 8)
        hist[:, :, 1:] = hist[:, :, :-1].copy(); hist[:, :, 0] = prev; out = hist[I, K, lag[job]].tolist()
        for i in np.flatnonzero(live).tolist():
            for k in range(P):
                o = out[i][k]; ctl.throttle, ctl.steer, ctl.pitch, ctl.yaw, ctl.roll = o[:5]; ctl.jump, ctl.boost, ctl.handbrake = o[5] > 0, o[6] > 0, o[7] > 0
                cars[i][k].set_controls(ctl)
            A[i].step(8); step[i] += 1; look(i)
    return who, when


def play(S, ix, lag, model, seconds=6, beta=.5, procs=None, slots=24, seed=0):
    """Play moment ix[j] of S once with lag[j]: + = orange that many 67 ms steps slower, - = blue slower. Repeat an index to get odds."""
    procs = procs or os.cpu_count(); ix, lag = np.asarray(ix), np.asarray(lag, int); P = S["car"].shape[1]
    lags = np.concatenate([np.repeat(np.maximum(-lag, 0)[:, None], P // 2, 1), np.repeat(np.maximum(lag, 0)[:, None], P // 2, 1)], 1)
    parts = [p for p in np.array_split(np.random.default_rng(seed).permutation(len(ix)), procs) if len(p)]
    jobs = [(*(S[k][ix[p]] for k in ("ball", "car", "pad", "act")), lags[p], os.path.abspath(model), slots, seconds, beta, 97 * seed + i + 1) for i, p in enumerate(parts)]
    with mp.get_context("spawn").Pool(len(jobs)) as pool: res = pool.map(_worker, jobs, chunksize=1)
    who, when = np.zeros(len(ix), np.int8), np.zeros(len(ix), np.float32)
    for p, (w, t) in zip(parts, res): who[p], when[p] = w, t
    return who, when


def main(model, folder, out, plays=24):
    warnings.filterwarnings("ignore")
    files = [folder] if folder.endswith(".replay") else sorted(glob.glob(os.path.join(folder, "**", "*.replay"), recursive=True)); parts, info = [], []
    for f in files:
        try: S, inf = moments(f)
        except Exception as e: print(f"skipped {os.path.basename(f)}: {e or type(e).__name__}"); continue
        if inf: parts.append(S); info += [(os.path.basename(f), *x) for x in inf]
    if not info: sys.exit("no goals found")
    n = len(info); side = np.array([x[2] for x in info]); odds, goal_side, size = np.zeros((2, n)), np.zeros(n, int), np.concatenate([np.full(len(p["ball"]), p["car"].shape[1] // 2) for p in parts])
    print(f"{len(parts)} replays, {len({x[:2] for x in info})} goals, {n} moments, {2 * n * plays} plays...")
    for k in np.unique(size):                          # one team size at a time
        S = {q: np.concatenate([p[q] for p in parts if p["car"].shape[1] == 2 * k]) for q in parts[0]}; at = np.flatnonzero(size == k); s1, m = side[at], len(at)      # s1: side that scored
        ix = np.tile(np.repeat(np.arange(m), plays), 2); lag = np.repeat([0, 1], m * plays) * -4 * s1[ix]                    # second half: the scoring side is 267 ms slower
        who, _ = play(S, ix, lag, model); odds[:, at] = (who == s1[ix]).reshape(2, m, plays).mean(-1)
        home = lambda p, y: np.hypot(np.maximum(np.abs(p[..., 0]) - 700, 0), p[..., 1] - y); y = 5120. * s1
        mine = np.where(s1[:, None, None] == 1, S["car"][:, k:, :2], S["car"][:, :k, :2]); goal_side[at] = (home(mine, y[:, None]) < home(S["ball"], y)[:, None]).sum(1)
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["replay", "goal", "scored_by", "seconds_before", "even", "better_267", "goal_side", "mode"])
        for i, (name, g, s, b) in enumerate(info): w.writerow([name, g, "blue" if s == 1 else "orange", b, round(odds[0, i], 3), round(odds[1, i], 3), goal_side[i], size[i]])
    last = None
    for i, (name, g, s, b) in enumerate(info):
        if (name, g) == last: continue
        last = (name, g); k = [j for j in range(n) if info[j][:2] == last]; e = odds[0, k]; t = [info[j][3] for j in k]
        gone = next((t[j] for j in range(len(k)) if (e[j:] >= .7).all()), None); j = int(np.diff(e).argmax()) if len(e) > 1 else 0
        print(f"{name}  goal {g} by {'blue' if s == 1 else 'orange'}: " + "  ".join(f"{a:g}s {100 * x:.0f}%" for a, x in zip(t, e))
              + (f"  | biggest jump {t[j]:g}s to {t[j + 1]:g}s out" if len(e) > 1 else "") + (f", gone by {gone:g}s" if gone else ", never above 70% for good"))
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 24)
