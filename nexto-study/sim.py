"""
Plays saved moments on, with Nexto in every car. Same rules as nexto_rewind.py; this one also records first
touches and uses fastnet.c (about 6x faster than torch) when the CPU has AMX. Without AMX it falls back to torch.

who, when, touch = play(S, ix, lag)
  S      dict of ball (n,9), car (n,P,45), pad (n,34), act (n,P,8) - see study.py extract
  ix     which moment each play starts from (repeat an index to get odds)
  lag    one number per play, in 67 ms steps: + means orange's hands are slower, - means blue's are
  who    +1 blue scored first, -1 orange did, 0 nobody in time;  when: seconds;  touch: each car's first touch (99 = never)
"""
import ctypes, multiprocessing as mp, os, subprocess
import numpy as np
from nexto_rewind import GOAL_Y, PADS, TABLE, _car_state, _inputs

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("NEXTO_MODEL", os.path.join(HERE, "Necto/rlbot-support/Nexto/nexto-model.pt"))


class TorchNet:
    def __init__(self, path):
        import torch
        torch.set_num_threads(1); self.t = torch; self.net = torch.jit.load(path, map_location="cpu").eval()
    def obs(self, pads, ball, car, prev): return _inputs(pads, ball, car, prev)
    def run(self, q, kv):
        t = self.t
        with t.inference_mode(): return self.net((t.from_numpy(q), t.from_numpy(kv), t.zeros(len(q), kv.shape[1])))[0].reshape(len(q), -1).numpy()


class FastNet:
    """Nexto's own weights in fastnet.c. On 1,024 real inputs: same best action 98-99% of the time, mean KL under 5e-4 (bf16 rounding)."""
    def __init__(self, path):
        import torch
        torch.set_num_threads(1); F = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"); i = ctypes.c_int; self.pads = PADS.astype(np.float32).copy()
        self.c = c = ctypes.CDLL(os.path.join(HERE, "fastnet.so")); c.add_linear.argtypes = [F, F, i, i]; c.set_norm.argtypes = [i, F, F]; c.set_out.argtypes = [F, F, F]
        c.net_run.argtypes = [F, F, i, i, F]; c.obs.argtypes = [F, F, F, F, F, i, i, F, F]
        if c.net_init(): raise OSError("the kernel won't allow AMX")
        net = torch.jit.load(path, map_location="cpu").eval(); P = {k: np.ascontiguousarray(v.detach().numpy(), np.float32) for k, v in net.named_parameters()}
        lin = lambda w, b: c.add_linear(np.ascontiguousarray(w), np.ascontiguousarray(b), w.shape[1], w.shape[0]); E = "net.earl."
        for k in ("query_preprocess.0", "query_preprocess.2", "key_value_preprocess.0", "key_value_preprocess.2"): lin(P[E + k + ".weight"], P[E + k + ".bias"])
        for n in (0, 1):
            B = f"{E}blocks.{n}."; W, b = P[B + "attention.in_proj_weight"], P[B + "attention.in_proj_bias"]; lin(W[:128], b[:128]); lin(W[128:], b[128:])
            for k in ("attention.out_proj", "linear1", "linear2"): lin(P[B + k + ".weight"], P[B + k + ".bias"])
            for j in range(3): c.set_norm(3 * n + j, P[f"{B}norm{j + 1}.weight"], P[f"{B}norm{j + 1}.bias"])
        with torch.inference_mode(): act = net.net.output.net(torch.from_numpy(TABLE)).numpy()
        c.set_out(np.ascontiguousarray(act), P["net.output.emb_convertor.weight"], P["net.output.emb_convertor.bias"])
    def obs(self, pads, ball, car, prev):
        n, P = car.shape[:2]; q, kv = np.empty((n * P, 32), np.float32), np.empty((n * P, P + 35, 24), np.float32); self.c.obs(pads, self.pads, ball, car, prev, n, P, q, kv); return q, kv
    def run(self, q, kv):
        out = np.empty((len(q), 90), np.float32); self.c.net_run(q, kv, len(q), kv.shape[1], out); return out


def fast_ready():
    """Build fastnet.so once if this CPU can use it. Set NEXTO_NET=torch to skip it."""
    if os.environ.get("NEXTO_NET") == "torch": return False
    try: flags = open("/proc/cpuinfo").read()
    except OSError: return False
    if "amx_bf16" not in flags or "avx512_bf16" not in flags: return False
    so, src = os.path.join(HERE, "fastnet.so"), os.path.join(HERE, "fastnet.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        try: subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", so, src, "-lm"], check=True)
        except (OSError, subprocess.CalledProcessError): return False
    return True


def _worker(a):
    ball, car, pad, act0, lag, slots, seconds, beta, seed, fast = a
    import RocketSim as rs, rlgym.rocket_league.sim as sim
    rs.init(os.path.join(list(sim.__path__)[0], "collision_meshes")); net = (FastNet if fast else TorchNet)(MODEL); rng = np.random.default_rng(seed)
    J, P = car.shape[:2]; n, T, M = min(slots, J), int(seconds * 15), int(lag.max()) + 1                # Nexto acts 15 times a second
    A = [rs.Arena(rs.GameMode.SOCCAR, rs.MemoryWeightMode.LIGHT) for _ in range(n)]
    cars = [[x.add_car(rs.Team.BLUE if k < P // 2 else rs.Team.ORANGE) for k in range(P)] for x in A]; pads = [x.get_boost_pads() for x in A]
    where = np.array([(p.get_pos().x, p.get_pos().y) for p in pads[0]]); pix = np.array([((where - b[:2]) ** 2).sum(1).argmin() for b in PADS])        # the simulator lists pads in another order than Nexto
    who, when, touch = np.zeros(J, np.int8), np.full(J, seconds, np.float32), np.full((J, P), 99, np.float32); job, step, live = np.full(n, -1), np.zeros(n, int), np.ones(n, bool)
    prev, hist = np.zeros((n, P, 8), np.float32), np.zeros((n, P, M, 8), np.float32); I, K = np.meshgrid(np.arange(n), np.arange(P), indexing="ij"); nxt = 0
    rp, rb, rc, fl = np.zeros((n, 34), np.float32), np.zeros((n, 25), np.float32), np.zeros((n, P, 36), np.float32), np.zeros((n, P), np.float32)

    def load(i, j):
        b = rs.BallState(); q = list(map(float, ball[j])); b.pos, b.vel, b.ang_vel = rs.Vec(*q[:3]), rs.Vec(*q[3:6]), rs.Vec(*q[6:9]); A[i].ball.set_state(b)
        for k in range(P): cars[i][k].set_state(_car_state(rs, car[j, k]))
        for p, t in zip(pads[i], pad[j].tolist()):
            s = rs.BoostPadState(); s.cooldown = t; s.is_active = t <= 0; p.set_state(s)
        job[i], step[i], prev[i], hist[i] = j, 0, act0[j], act0[j][:, None]                              # a slow car keeps doing what the player was doing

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
    ctl, k_beta = rs.CarControls(), np.log((beta + 1) / (1 - beta)) / np.log(3) if beta < 1 else None
    cols, bc = np.r_[11:14, 18:21, 24:27, 30:33, 21:24, 10, 7, 8], np.r_[0:3, 7:10, 10:13]              # where things sit in the simulator's state vectors
    while live.any():
        hit = (rc[..., 9] > 0) & live[:, None] & (step[:, None] > 0)                                     # the touch flag is stale right after loading a state
        if hit.any(): a_, k_ = np.nonzero(hit); touch[job[a_], k_] = np.minimum(touch[job[a_], k_], step[a_] / 15)
        C = np.ascontiguousarray(np.concatenate([rc[..., cols], fl[..., None]], -1), np.float32); C[..., 15] /= 100
        L = net.run(*net.obs(rp[:, pix].copy(), rb[:, bc].copy(), C, prev))
        if beta >= 1: pick = L.argmax(-1)
        else: L = L * k_beta; L -= L.max(-1, keepdims=True); cs = np.cumsum(np.exp(L), -1); pick = (cs < rng.random((n * P, 1), np.float32) * cs[:, -1:]).sum(-1).clip(0, 89)
        prev[:] = TABLE[pick].reshape(n, P, 8)
        if M > 1: hist[:, :, 1:] = hist[:, :, :-1].copy()
        hist[:, :, 0] = prev; out = hist[I, K, lag[job]].tolist()
        for i in np.flatnonzero(live).tolist():
            for k in range(P):
                o = out[i][k]; ctl.throttle, ctl.steer, ctl.pitch, ctl.yaw, ctl.roll = o[:5]; ctl.jump, ctl.boost, ctl.handbrake = o[5] > 0, o[6] > 0, o[7] > 0
                cars[i][k].set_controls(ctl)
            A[i].step(8); step[i] += 1; look(i)
    return who, when, touch


def play(S, ix, lag, seconds=6, beta=.5, slots=24, seed=0, procs=None):
    ix, lag = np.asarray(ix), np.asarray(lag, int); P = S["car"].shape[1]; procs = procs or os.cpu_count(); fast = fast_ready()
    lags = np.concatenate([np.repeat(np.maximum(-lag, 0)[:, None], P // 2, 1), np.repeat(np.maximum(lag, 0)[:, None], P // 2, 1)], 1)
    parts = [p for p in np.array_split(np.random.default_rng(seed).permutation(len(ix)), procs) if len(p)]
    jobs = [(*(S[k][ix[p]] for k in ("ball", "car", "pad", "act")), lags[p], slots, seconds, beta, seed * 97 + i + 1, fast) for i, p in enumerate(parts)]
    with mp.get_context("spawn").Pool(len(jobs)) as pool: res = pool.map(_worker, jobs, chunksize=1)
    who, when, touch = np.zeros(len(ix), np.int8), np.zeros(len(ix), np.float32), np.zeros((len(ix), P), np.float32)
    for p, (w, t, h) in zip(parts, res): who[p], when[p], touch[p] = w, t, h
    return who, when, touch
