"""
TEB2103 Modelling and Simulation
Discrete-Event Simulation (DES) of the base station in the litter-collection swarm  (single file)

The ABM (litter_swarm.py) models robot motion step by step and lets every robot charge at the
same time. This DES looks at the same system as a chain of events

    leave base -> search -> pickup -> travel to base -> queue for dock -> unload -> charge -> leave base

with the base station as a shared resource that has a limited number of docks.
It answers: how many docks does the base need, and how does that change with fleet size
and unloading time?

Input models (search rate by litter left, return-time histograms, battery limit) were fitted
from 60 traced ABM runs (30 seeds with signalling ON, 30 with OFF) and are embedded below.
The ABM finish times used for validation are embedded too, so this file needs no other file.

Run:
    python litter_swarm_des.py            full run: validation + 3 experiments, one combined figure
    python litter_swarm_des.py quick      same with fewer replications (about 1/5 of the time)
Output: tables printed to the console and the figure des_results.png
Requires: simpy, numpy, scipy, matplotlib
"""
import math
import sys
from dataclasses import dataclass

import numpy as np
import simpy

# ---------------------------------------------------------------------------------
# Input models fitted from the ABM traces
# ---------------------------------------------------------------------------------
INPUTS = {
    "ON": dict(
        # search-rate table: (litter remaining R, pickups per robot-step)
        hazard=[(1.0, 0.00172), (2.0, 0.00216), (3.5, 0.00507), (6.0, 0.00549), (9.5, 0.00808), (13.5, 0.01173), (18.0, 0.01457), (23.0, 0.01264), (28.0, 0.01602), (33.0, 0.0152), (38.0, 0.01645), (43.0, 0.01682), (48.0, 0.04011), (53.5, 0.02546)],
        # histogram counts (2-step bins) of base-return time after a pickup
        ret_hist=[0, 6, 31, 53, 81, 77, 86, 101, 117, 141, 170, 131, 156, 133, 99, 67, 69, 40, 31, 30, 13, 8, 3, 2, 0, 0, 0, 0, 1, 0, 0, 1],
        # histogram counts (2-step bins) of base-return time after a battery-forced early return
        ret_early_hist=[0, 0, 0, 0, 3, 1, 2, 2, 1, 1, 1, 6, 3, 2, 2, 7, 6, 3, 2, 4, 2, 4, 0, 1],
    ),
    "OFF": dict(
        # search-rate table: (litter remaining R, pickups per robot-step)
        hazard=[(1.0, 0.00111), (2.0, 0.00181), (3.5, 0.00207), (6.0, 0.00222), (9.5, 0.00283), (13.5, 0.0048), (18.0, 0.00582), (23.0, 0.00821), (28.0, 0.00821), (33.0, 0.01131), (38.0, 0.01627), (43.0, 0.01869), (48.0, 0.0247), (53.6, 0.03269)],
        # histogram counts (2-step bins) of base-return time after a pickup
        ret_hist=[0, 6, 42, 77, 80, 98, 91, 100, 137, 138, 160, 134, 114, 105, 97, 71, 57, 45, 31, 35, 16, 7, 2, 1, 1],
        # histogram counts (2-step bins) of base-return time after a battery-forced early return
        ret_early_hist=[0, 3, 3, 7, 4, 4, 12, 9, 8, 13, 9, 7, 13, 9, 13, 31, 20, 17, 19, 8, 11, 9, 4, 0, 2, 0, 0, 0, 0, 1],
    ),
}


# ---------------------------------------------------------------------------------
# ABM finish times (steps to clear all litter), seeds 0-29, signalling ON / OFF.
# Seed 23 never finished in the ABM (a robot became stranded) so it is left out.
# ---------------------------------------------------------------------------------
ABM_FINISH = {
    "ON": [757, 1016, 793, 849, 735, 959, 803, 700, 829, 1126, 668, 1075, 1012, 919, 847, 787, 725, 1548, 735, 1060, 805, 815, 862, 1019, 959, 966, 665, 783, 1017],
    "OFF": [1094, 1615, 2235, 1501, 1846, 716, 837, 1160, 1422, 1322, 1251, 1741, 1970, 1920, 2069, 1357, 1057, 2161, 946, 1808, 1295, 1629, 2131, 1574, 2279, 1063, 1195, 1088, 1217],
}

HIST_BIN = 2          # width of the histogram bins (time steps)


@dataclass
class DESConfig:
    # fleet and litter (same values as the ABM Config)
    n_robots: int = 8
    n_litter: int = 56               # 3 clusters x 12 + 20 scattered
    signaling: bool = True           # selects the ON or OFF input set
    # base station (the new thing the DES can vary)
    n_docks: int = 8                 # 8 docks for 8 robots reproduces the ABM (no queueing)
    unload_time: float = 0.0         # steps to unload at a dock (the ABM unloads instantly)
    recharge_rate: float = 10.0      # battery units gained per step (ABM value)
    # battery behaviour (ABM values)
    battery_max: float = 500.0
    search_cap: float = 440.0        # longest search before a battery-forced early return
    max_time: float = 6000.0         # safety stop
    seed: int = 1


class Base:
    """Base station = a resource with `n_docks` docks, plus time-weighted statistics."""

    def __init__(self, env, n_docks):
        self.env = env
        self.res = simpy.Resource(env, capacity=n_docks)
        self.capacity = n_docks
        self.waits = []
        self._last = 0.0
        self.area_queue = 0.0
        self.area_busy = 0.0
        self.max_queue = 0

    def _tick(self):
        now = self.env.now
        dt = now - self._last
        self.area_queue += dt * len(self.res.queue)
        self.area_busy += dt * self.res.count
        self._last = now
        self.max_queue = max(self.max_queue, len(self.res.queue))

    def request(self):
        self._tick()
        req = self.res.request()
        return req

    def after_change(self):
        self._tick()

    def release(self, req):
        self._tick()
        self.res.release(req)
        self._tick()


class SwarmDES:
    def __init__(self, cfg: DESConfig):
        self.cfg = cfg
        self.env = simpy.Environment()
        self.inp = INPUTS["ON" if cfg.signaling else "OFF"]
        self.hz_R = np.array([p[0] for p in self.inp["hazard"]])
        self.hz_l = np.array([p[1] for p in self.inp["hazard"]])
        self.base = Base(self.env, cfg.n_docks)
        self.remaining = cfg.n_litter        # litter still on the map
        self.delivered = 0
        self.early_returns = 0
        self.finish_time = None
        self.all_done = self.env.event()
        self.rate_changed = self.env.event()    # fires whenever the litter count changes
        # time budget per robot (for the utilisation breakdown)
        self.t_search = self.t_travel = self.t_wait = self.t_service = 0.0
        # one random stream per robot => common random numbers across experiments
        self.rng = [np.random.default_rng([cfg.seed, i]) for i in range(cfg.n_robots)]
        self.procs = [self.env.process(self.robot(i)) for i in range(cfg.n_robots)]

    # ---- input-model samplers ----------------------------------------------------------------
    def search_rate(self, R):
        """pickups per step for one searching robot when R items remain (interpolated table)."""
        return float(np.interp(R, self.hz_R, self.hz_l))

    @staticmethod
    def sample_hist(rng, counts):
        p = np.array(counts, float)
        p /= p.sum()
        b = rng.choice(len(p), p=p)
        return (b + rng.random()) * HIST_BIN

    # ---- the robot process (event chain) ------------------------------------------------------
    def robot(self, i):
        cfg, rng, env, base = self.cfg, self.rng[i], self.env, self.base
        while self.remaining > 0:
            # EVENT: leave base / start searching. Pickups form a Poisson process whose rate depends
            # on the litter still on the map. When anyone picks up an item the rate changes, so every
            # searching robot re-samples its waiting time (exact for exponential times).
            elapsed = 0.0
            outcome = None
            while outcome is None:
                if self.remaining <= 0:
                    return
                lam = self.search_rate(self.remaining)
                s = rng.exponential(1.0 / lam)
                left = cfg.search_cap - elapsed
                t0 = env.now
                timer = env.timeout(min(s, left))
                got = yield timer | self.rate_changed
                dt = env.now - t0
                elapsed += dt
                self.t_search += dt
                if timer in got:
                    outcome = "pickup" if s <= left else "early"
            if self.remaining <= 0:
                return
            if outcome == "pickup":
                # EVENT: pickup (changes the rate seen by the other searchers)
                self.remaining -= 1
                ev, self.rate_changed = self.rate_changed, env.event()
                ev.succeed()
                carrying = 1
                trav = self.sample_hist(rng, self.inp["ret_hist"])
            else:
                carrying = 0
                self.early_returns += 1
                trav = self.sample_hist(rng, self.inp["ret_early_hist"])
            s = elapsed
            # EVENT: travel to base
            yield env.timeout(trav)
            self.t_travel += trav
            used = s + trav                       # battery drains 1 unit per moving step
            # EVENT: arrive at base -> queue for a dock
            t_req = env.now
            req = base.request()
            yield req
            base.after_change()
            wait = env.now - t_req
            base.waits.append(wait)
            self.t_wait += wait
            # EVENT: unload (delivery counted when unloading ends)
            if carrying:
                yield env.timeout(cfg.unload_time)
                self.delivered += 1
                if self.delivered == cfg.n_litter and not self.all_done.triggered:
                    self.finish_time = env.now
                    self.all_done.succeed()
            # EVENT: charge, in whole steps like the ABM, then free the dock
            charge = math.ceil(used / cfg.recharge_rate)
            yield env.timeout(charge)
            self.t_service += charge + (cfg.unload_time if carrying else 0)
            base.release(req)

    def run(self):
        self.env.run(until=simpy.events.AnyOf(self.env, [self.all_done, self.env.timeout(self.cfg.max_time)]))
        T = self.finish_time if self.finish_time is not None else self.env.now
        self.base._tick()
        return dict(
            finished=self.finish_time is not None,
            makespan=T,
            mean_wait=float(np.mean(self.base.waits)) if self.base.waits else 0.0,
            max_wait=float(np.max(self.base.waits)) if self.base.waits else 0.0,
            prob_wait=float(np.mean(np.array(self.base.waits) > 1e-9)) if self.base.waits else 0.0,
            avg_queue=self.base.area_queue / T if T else 0.0,
            max_queue=self.base.max_queue,
            dock_util=self.base.area_busy / (T * self.base.capacity) if T else 0.0,
            early_returns=self.early_returns,
            visits=len(self.base.waits),
            frac_search=self.t_search / (T * self.cfg.n_robots),
            frac_travel=self.t_travel / (T * self.cfg.n_robots),
            frac_wait=self.t_wait / (T * self.cfg.n_robots),
        )


def replicate(n_reps=100, seed0=1000, **kw):
    out = []
    for r in range(n_reps):
        out.append(SwarmDES(DESConfig(seed=seed0 + r, **kw)).run())
    return out


def summarise(rows, key):
    x = np.array([r[key] for r in rows], float)
    h = 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0
    return x.mean(), h




# =================================================================================
# Experiments and the single combined figure
# =================================================================================
def run_all(quick=False):
    import matplotlib
    import matplotlib.pyplot as plt
    from scipy import stats

    k = 0.2 if quick else 1.0
    n_val, n_dock, n_unl, n_fleet = (max(20, int(x * k)) for x in (300, 200, 150, 100))
    COL = {"ON": "#1f77b4", "OFF": "#e07b00"}

    # ---- 1. validation against the ABM (8 docks for 8 robots = no queueing, like the ABM) ----
    print("\n=== 1. VALIDATION: DES (8 docks) vs ABM ===")
    val = {}
    for key in ("ON", "OFF"):
        abm = np.array(ABM_FINISH[key], float)
        rows = replicate(n_val, signaling=(key == "ON"), n_docks=8)
        des = np.array([r["makespan"] for r in rows], float)
        welch = stats.ttest_ind(abm, des, equal_var=False).pvalue
        ks = stats.ks_2samp(abm, des).pvalue
        val[key] = (abm, des)
        print(f"signalling {key:3s}: ABM mean {abm.mean():7.1f} (n={len(abm)}, sd {abm.std(ddof=1):5.1f})   "
              f"DES mean {des.mean():7.1f} (n={len(des)}, sd {des.std(ddof=1):5.1f})   "
              f"diff {100 * (des.mean() - abm.mean()) / abm.mean():+.1f}%   Welch p={welch:.2f}  KS p={ks:.2f}")

    # ---- 2. number of docks (8 robots, unload time 0) ----
    print("\n=== 2. EXPERIMENT 1: number of docks (8 robots) ===")
    docks = [1, 2, 3, 4, 8]
    sweep = {}
    print(f"{'signal':6s} {'docks':>5s} {'time to clear (mean +/- CI)':>29s} {'mean wait':>10s} {'visits wait %':>14s} {'queue len':>10s} {'dock use %':>11s}")
    for key in ("ON", "OFF"):
        sweep[key] = {}
        for c in docks:
            rows = replicate(n_dock, seed0=5000, signaling=(key == "ON"), n_docks=c)
            s = {m: summarise(rows, m) for m in ("makespan", "mean_wait", "prob_wait", "avg_queue", "dock_util")}
            sweep[key][c] = s
            print(f"{key:6s} {c:5d} {s['makespan'][0]:18.0f} +/- {s['makespan'][1]:4.0f} {s['mean_wait'][0]:10.2f} "
                  f"{100 * s['prob_wait'][0]:14.0f} {s['avg_queue'][0]:10.2f} {100 * s['dock_util'][0]:11.0f}")

    # ---- 3. unloading time (signalling ON) ----
    print("\n=== 3. EXPERIMENT 2: unloading time (signalling ON, 8 robots) ===")
    unl = {}
    print("time to clear in steps (mean wait per visit in brackets)")
    print(f"{'unload':>8s} " + " ".join(f"{str(c) + ' dock(s)':>14s}" for c in (1, 2, 3, 4)))
    for u in (0, 2, 5):
        unl[u] = {}
        for c in (1, 2, 3, 4):
            rows = replicate(n_unl, seed0=7000, signaling=True, n_docks=c, unload_time=u)
            unl[u][c] = {m: summarise(rows, m) for m in ("makespan", "mean_wait")}
        print(f"{u:8d} " + " ".join(f"{unl[u][c]['makespan'][0]:7.0f} ({unl[u][c]['mean_wait'][0]:4.1f})" for c in (1, 2, 3, 4)))

    # ---- 4. fleet size (signalling ON, unload time 0) ----
    print("\n=== 4. EXPERIMENT 3: fleet size (signalling ON) ===")
    fleet = [4, 6, 8, 12, 16, 24]
    fd = [1, 2, 3, "ref"]          # "ref" = one dock per robot (no queue)
    fs = {}
    print("time to clear in steps; ref = one dock per robot")
    print(f"{'robots':>7s} " + " ".join(f"{('ref' if c == 'ref' else str(c) + ' dock(s)'):>10s}" for c in fd) + f" {'1 dock vs ref':>14s}")
    for n in fleet:
        fs[n] = {}
        for c in fd:
            rows = replicate(max(20, int(n_fleet)), seed0=9000, signaling=True, n_robots=n, n_docks=n if c == "ref" else c)
            fs[n][c] = {m: summarise(rows, m) for m in ("makespan", "mean_wait")}
        ref = fs[n]["ref"]["makespan"][0]
        print(f"{n:7d} " + " ".join(f"{fs[n][c]['makespan'][0]:10.0f}" for c in fd)
              + f" {100 * (fs[n][1]['makespan'][0] - ref) / ref:13.0f}%")

    # ---- one combined figure: 2 x 3 panels ----
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "legend.fontsize": 7.5})
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))

    for a, key in zip((ax[0, 0], ax[0, 1]), ("ON", "OFF")):            # (a),(b) validation
        abm, des = val[key]
        for x, lab, c, ls in ((np.sort(abm), f"ABM (n={len(abm)})", "k", "-"),
                              (np.sort(des), f"DES (n={len(des)})", COL[key], "--")):
            a.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=lab, color=c, ls=ls, lw=1.8)
        a.set_title(f"({'a' if key == 'ON' else 'b'}) Validation, signalling {key}")
        a.set_xlabel("Time to clear all litter (steps)"); a.set_ylabel("Cumulative proportion of runs"); a.legend(loc="lower right")

    a = ax[0, 2]                                                        # (c) cleanup time vs docks
    for key in ("ON", "OFF"):
        m = [sweep[key][c]["makespan"][0] for c in docks]; h = [sweep[key][c]["makespan"][1] for c in docks]
        a.errorbar(docks, m, yerr=h, marker="o", capsize=3, color=COL[key], label=f"Signalling {key}")
    a.set_title("(c) Exp. 1: cleanup time vs number of docks (8 robots)")
    a.set_xlabel("Number of docks"); a.set_ylabel("Time to clear all litter (steps)"); a.set_xticks(docks); a.legend()

    a = ax[1, 0]                                                        # (d) waiting + utilisation vs docks
    for key in ("ON", "OFF"):
        a.plot(docks, [sweep[key][c]["mean_wait"][0] for c in docks], marker="o", color=COL[key], label=f"Mean wait, {key}")
    a.set_title("(d) Exp. 1: queueing delay and dock use")
    a.set_xlabel("Number of docks"); a.set_ylabel("Mean wait per base visit (steps)"); a.set_xticks(docks)
    a2 = a.twinx(); a2.grid(False); a2.spines["right"].set_visible(True)
    for key in ("ON", "OFF"):
        a2.plot(docks, [100 * sweep[key][c]["dock_util"][0] for c in docks], marker="s", ls=":", color=COL[key], alpha=0.8,
                label=f"Dock use, {key}")
    a2.set_ylabel("Dock utilisation (%)")
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper right")

    a = ax[1, 1]                                                        # (e) unloading time
    for u, c_, mk in ((0, "#2ca02c", "o"), (2, "#ff7f0e", "s"), (5, "#d62728", "^")):
        a.errorbar([1, 2, 3, 4], [unl[u][c]["makespan"][0] for c in (1, 2, 3, 4)],
                   yerr=[unl[u][c]["makespan"][1] for c in (1, 2, 3, 4)], marker=mk, capsize=3, color=c_,
                   label=f"unload {u} step{'s' if u != 1 else ''}" + (" (ABM)" if u == 0 else ""))
    a.set_title("(e) Exp. 2: effect of unloading time (signalling ON)")
    a.set_xlabel("Number of docks"); a.set_ylabel("Time to clear all litter (steps)"); a.set_xticks([1, 2, 3, 4]); a.legend()

    a = ax[1, 2]                                                        # (f) fleet size
    cmap = {1: "#d62728", 2: "#ff7f0e", 3: "#2ca02c", "ref": "k"}
    for c in fd:
        a.plot(fleet, [fs[n][c]["makespan"][0] for n in fleet], marker="o", color=cmap[c],
               ls="--" if c == "ref" else "-", label="one dock per robot" if c == "ref" else f"{c} dock{'s' if c > 1 else ''}")
    a.set_title("(f) Exp. 3: fleet size (signalling ON)")
    a.set_xlabel("Number of robots"); a.set_ylabel("Time to clear all litter (steps)"); a.set_xticks(fleet); a.legend()

    fig.suptitle("DES of the litter-swarm base station: validation and experiments", fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig("des_results.png", dpi=200)
    print("\nFigure saved: des_results.png")
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo"):
        plt.show()


if __name__ == "__main__":
    run_all(quick=(len(sys.argv) > 1 and sys.argv[1].lower() == "quick"))
