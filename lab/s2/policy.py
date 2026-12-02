"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Queue-based autoscaler accounting for capacity, cold_s, starting workers, and hold-down."""
    prev_w = mem.get("prev_waiting", 0)
    prev_t = mem.get("prev_t", obs.t)
    dt = max(1.0, obs.t - prev_t)

    # Estimate arrival rate over the last decision interval
    if obs.t == 0:
        inst_rate = float(obs.running)
    else:
        inst_rate = max(0.0, float(obs.running) + (obs.waiting - prev_w) / dt)

    ema_rate = mem.get("ema_rate", inst_rate)
    ema_rate = 0.65 * inst_rate + 0.35 * ema_rate
    mem["prev_waiting"] = obs.waiting
    mem["prev_t"] = obs.t
    mem["ema_rate"] = ema_rate

    cap = max(1e-6, obs.capacity)
    # Drain backlog over a window proportional to cold_s so transient bursts don't over-scale
    drain_s = max(float(DECIDE_EVERY), 0.5 * obs.cold_s)
    demand_rate = max(ema_rate, inst_rate) + obs.waiting / drain_s
    raw_want = math.ceil(demand_rate / cap) if demand_rate > 0 else MIN_WORKERS

    # Do not drop workers while queue still has backlog
    if obs.waiting > 0:
        raw_want = max(raw_want, obs.ready + obs.starting)

    current = obs.ready + obs.starting
    hold_s = max(10.0, min(25.0, obs.cold_s))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, raw_want))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= hold_s]

    if raw_want < current:
        desired = max(d for _, d in hist)
    else:
        desired = raw_want
    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
