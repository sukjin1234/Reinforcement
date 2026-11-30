"""Reproducible 3xA10G Qwen3-8B-AWQ vLLM simulator benchmark and offline warm-start trainer.

Directly exercises production `vllm_rl.FactoredAttentionRL` and `workload.estimate_server_workload`
against Round-Robin, Least-Inflight, Shortest-Predicted, and 14D LinUCB.
"""
import argparse
import copy
import json
import math
import random
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vllm_rl import FactoredAttentionRL
from workload import estimate_server_workload


@dataclass
class SimRequest:
    req_id: int
    arrival_time: float
    input_tokens: int
    actual_output_tokens: int
    predicted_output_tokens: int
    category: str
    bucket: int


@dataclass
class RunningJob:
    req: SimRequest
    server_id: str
    dispatch_time: float
    queue_seconds: float
    prefill_remaining: float
    decode_remaining: float
    generated_tokens: float = 0.0
    preemption_count: int = 0
    first_token_time: float | None = None
    work_id: str = ''
    decision_ctx: dict = field(default_factory=dict)


class VLLMServerSim:
    """Calibrated A10G Qwen3-8B-AWQ continuous-batching vLLM server simulator."""

    def __init__(self, server_id, base_prefill_tps=2200.0, base_decode_tps=92.0,
                 kv_capacity_tokens=11000.0, max_num_seqs=4, slowdown_fn=None):
        self.server_id = server_id
        self.base_prefill_tps = base_prefill_tps
        self.base_decode_tps = base_decode_tps
        self.kv_capacity_tokens = kv_capacity_tokens
        self.max_num_seqs = max_num_seqs
        self.slowdown_fn = slowdown_fn or (lambda t: 1.0)

        self.running: list[RunningJob] = []
        self.waiting: list[RunningJob] = []
        self.cum_prefill_tokens = 0.0
        self.cum_prefill_seconds = 0.0
        self.cum_decode_tokens = 0.0
        self.cum_decode_seconds = 0.0
        self.polled_snapshot = None
        self._prev_poll_cum = (0.0, 0.0, 0.0, 0.0)
        self.ewma_decode_tps = base_decode_tps
        self.ewma_prefill_tps = base_prefill_tps

    def speed_factor(self, now):
        return max(0.18, float(self.slowdown_fn(now)))

    def active_kv_tokens(self):
        return sum(max(0.0, j.req.input_tokens - j.prefill_remaining) + j.generated_tokens for j in self.running)

    def kv_usage(self):
        return min(1.0, self.active_kv_tokens() / self.kv_capacity_tokens)

    def admit(self, job: RunningJob):
        if len(self.running) < self.max_num_seqs and (self.active_kv_tokens() + job.req.input_tokens) < self.kv_capacity_tokens * 0.92:
            self.running.append(job)
        else:
            self.waiting.append(job)

    def step(self, now, dt):
        if dt <= 0:
            return []
        sf = self.speed_factor(now)

        while self.waiting and len(self.running) < self.max_num_seqs:
            nxt = self.waiting[0]
            needed = nxt.req.input_tokens + nxt.generated_tokens + 256
            if len(self.running) == 0 or (self.active_kv_tokens() + needed < self.kv_capacity_tokens * 0.84):
                self.running.append(self.waiting.pop(0))
            else:
                break

        if not self.running:
            return []

        while len(self.running) > 1 and self.active_kv_tokens() > self.kv_capacity_tokens * 0.96:
            victim = self.running.pop()
            victim.preemption_count += 1
            victim.prefill_remaining = float(victim.req.input_tokens) + victim.generated_tokens
            self.waiting.insert(0, victim)

        prefilling = [j for j in self.running if j.prefill_remaining > 1e-6]
        decoding = [j for j in self.running if j.prefill_remaining <= 1e-6]

        prefill_load_fraction = 0.0
        if prefilling:
            pjob = prefilling[0]
            eff_prefill_tps = self.base_prefill_tps * sf / (1.0 + 0.10 * len(decoding))
            tokens_done = min(pjob.prefill_remaining, eff_prefill_tps * dt)
            time_used = tokens_done / max(eff_prefill_tps, 1e-6)
            pjob.prefill_remaining -= tokens_done
            self.cum_prefill_tokens += tokens_done
            self.cum_prefill_seconds += time_used
            prefill_load_fraction = min(1.0, time_used / dt)
            if pjob.prefill_remaining <= 1e-6:
                pjob.prefill_remaining = 0.0
                if pjob.first_token_time is None:
                    pjob.first_token_time = now + time_used
                decoding.append(pjob)

        completed = []
        if decoding:
            batch_size = len(decoding)
            kv = self.kv_usage()
            batch_penalty = 1.0 + 0.22 * (batch_size - 1) + 0.06 * ((batch_size - 1) ** 2)
            kv_penalty = 1.0 + 1.6 * (max(0.0, kv - 0.55) ** 2)
            prefill_interference = 1.0 - 0.65 * prefill_load_fraction
            eff_decode_tps = max(5.0, (self.base_decode_tps * sf * prefill_interference) / (batch_penalty * kv_penalty))

            still_running = []
            for job in self.running:
                if job in decoding:
                    toks = min(job.decode_remaining, eff_decode_tps * dt)
                    job.decode_remaining -= toks
                    job.generated_tokens += toks
                    self.cum_decode_tokens += toks
                    self.cum_decode_seconds += dt
                    if job.decode_remaining <= 1e-6:
                        job.decode_remaining = 0.0
                        completed.append(job)
                        continue
                still_running.append(job)
            self.running = still_running

        return completed

    def poll(self, now):
        sf = self.speed_factor(now)
        running_n = len(self.running)
        waiting_n = len(self.waiting)
        kv = self.kv_usage()
        bg_gpu = max(0.0, (1.0 - sf) * 85.0)
        gpu_util = min(100.0, bg_gpu + (32.0 + 17.0 * running_n if running_n > 0 else 4.0))
        cpu_pct = min(100.0, 12.0 + 9.0 * running_n + bg_gpu * 0.4)
        mem_pct = min(100.0, 35.0 + 4.0 * running_n)
        gpu_mem_used = min(23000.0, 7800.0 + kv * 12500.0)

        d_pt = self.cum_prefill_tokens - self._prev_poll_cum[0]
        d_ps = self.cum_prefill_seconds - self._prev_poll_cum[1]
        d_dt = self.cum_decode_tokens - self._prev_poll_cum[2]
        d_ds = self.cum_decode_seconds - self._prev_poll_cum[3]
        self._prev_poll_cum = (
            self.cum_prefill_tokens, self.cum_prefill_seconds,
            self.cum_decode_tokens, self.cum_decode_seconds,
        )
        delta_in = (d_pt / d_ps) if (d_pt >= 32 and d_ps > 0.01) else None
        delta_out = (d_dt / d_ds) if (d_dt >= 8 and d_ds > 0.05) else None
        if delta_in is not None:
            self.ewma_prefill_tps = 0.55 * delta_in + 0.45 * self.ewma_prefill_tps
        if delta_out is not None:
            self.ewma_decode_tps = 0.55 * delta_out + 0.45 * self.ewma_decode_tps

        cum_in = (self.cum_prefill_tokens / self.cum_prefill_seconds) if (self.cum_prefill_tokens >= 32 and self.cum_prefill_seconds > 0) else None
        cum_out = (self.cum_decode_tokens / self.cum_decode_seconds) if (self.cum_decode_tokens >= 1 and self.cum_decode_seconds > 0) else None

        self.polled_snapshot = {
            'server_id': self.server_id,
            'healthy': True,
            'checked_at': now,
            'metrics': {
                'cpu_pct': cpu_pct,
                'memory_pct': mem_pct,
                'gpus': [{'utilization_pct': gpu_util, 'memory_used_mib': gpu_mem_used, 'memory_total_mib': 24576.0}],
            },
            'vllm': {
                'num_requests_running': float(running_n),
                'num_requests_waiting': float(waiting_n),
                'kv_cache_usage_perc': kv,
            },
            'vllm_performance': {
                'uncached_input_tokens_per_second': cum_in,
                'input_tokens_per_second': cum_in,
                'output_tokens_per_second': cum_out,
                'delta_input_tokens_per_second': delta_in,
                'delta_output_tokens_per_second': delta_out,
                'ewma_input_tokens_per_second': self.ewma_prefill_tps if self.cum_prefill_tokens >= 32 else None,
                'ewma_output_tokens_per_second': self.ewma_decode_tps if self.cum_decode_tokens >= 8 else None,
            },
        }
        return self.polled_snapshot


def generate_workload(scenario, n_requests=220, seed=42):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    requests = []
    t = 0.0
    for i in range(n_requests):
        if scenario == 'mixed_heavy_burst':
            rate = 1.40 if (i % 18) < 9 else 0.30
            t += rng.expovariate(rate)
            p = rng.random()
            if p < 0.58:
                in_tok, out_tok, bucket, cat = int(rng.uniform(40, 300)), int(rng.uniform(35, 190)), 0, 'short_qa'
            elif p < 0.78:
                in_tok, out_tok, bucket, cat = int(rng.uniform(400, 1400)), int(rng.uniform(350, 900)), 1, 'explain'
            else:
                in_tok, out_tok, bucket, cat = int(rng.uniform(1400, 4800)), int(rng.uniform(1600, 3600)), 3, 'code_long'
        elif scenario == 'kv_pressure':
            rate = 1.25 if (i % 16) < 8 else 0.30
            t += rng.expovariate(rate)
            p = rng.random()
            if p < 0.60:
                in_tok, out_tok, bucket, cat = int(rng.uniform(50, 260)), int(rng.uniform(40, 170)), 0, 'short_qa'
            elif p < 0.78:
                in_tok, out_tok, bucket, cat = int(rng.uniform(3200, 6400)), int(rng.uniform(400, 950)), 2, 'rag_summary'
            else:
                in_tok, out_tok, bucket, cat = int(rng.uniform(4500, 8200)), int(rng.uniform(1400, 2800)), 3, 'rag_long'
        elif scenario == 'dynamic_slowdown':
            rate = 1.15 if (i % 18) < 9 else 0.30
            t += rng.expovariate(rate)
            p = rng.random()
            if p < 0.56:
                in_tok, out_tok, bucket, cat = int(rng.uniform(50, 320)), int(rng.uniform(45, 220)), 0, 'short_qa'
            elif p < 0.80:
                in_tok, out_tok, bucket, cat = int(rng.uniform(400, 1500)), int(rng.uniform(400, 1000)), 1, 'explain'
            else:
                in_tok, out_tok, bucket, cat = int(rng.uniform(1200, 3800)), int(rng.uniform(1500, 3000)), 3, 'code_long'
        else:  # 'realistic_prod' or 'realistic_prod_biased'
            rate = 1.25 if (i % 18) < 9 else 0.28
            t += rng.expovariate(rate)
            p = rng.random()
            if p < 0.58:
                in_tok, out_tok, bucket, cat = int(rng.uniform(50, 300)), int(rng.uniform(40, 200)), 0, 'short_qa'
            elif p < 0.78:
                in_tok, out_tok, bucket, cat = int(rng.uniform(600, 2600)), int(rng.uniform(400, 950)), 2, 'explain'
            else:
                in_tok, out_tok, bucket, cat = int(rng.uniform(2200, 6400)), int(rng.uniform(1400, 3200)), 3, 'code_long'
        if scenario == 'realistic_prod_biased':
            # Simulates Q4_K_M -> AWQ systematic domain shift + heavy prediction noise
            bias_map = {'short_qa': 1.85, 'explain': 1.25, 'code_long': 0.62}
            pred_out = int(max(20, min(4096, round(out_tok * bias_map.get(cat, 1.0) * float(np_rng.lognormal(0.0, 0.45)) + float(np_rng.normal(0.0, 120.0))))))
        else:
            pred_out = int(max(20, min(4096, round(out_tok * float(np_rng.lognormal(0.0, 0.28))))))
        requests.append(SimRequest(i, t, in_tok, out_tok, pred_out, cat, bucket))
    return requests


def make_servers(scenario):
    if scenario == 'dynamic_slowdown':
        return [
            VLLMServerSim('ai', base_decode_tps=88.0, slowdown_fn=lambda t: 0.30 if (30 <= t <= 220) else 0.84),
            VLLMServerSim('ai1', base_decode_tps=95.0, slowdown_fn=lambda t: 1.0),
            VLLMServerSim('ai2', base_decode_tps=92.0, slowdown_fn=lambda t: 0.28 if (230 <= t <= 440) else 0.96),
        ]
    if scenario in ('realistic_prod', 'realistic_prod_biased'):
        return [
            VLLMServerSim('ai', base_decode_tps=86.0, kv_capacity_tokens=10200.0,
                          slowdown_fn=lambda t: 0.34 if (40 <= t <= 220) else 0.85),
            VLLMServerSim('ai1', base_decode_tps=95.0, kv_capacity_tokens=11200.0, slowdown_fn=lambda t: 1.0),
            VLLMServerSim('ai2', base_decode_tps=92.0, kv_capacity_tokens=10800.0,
                          slowdown_fn=lambda t: 0.32 if (240 <= t <= 450) else 0.96),
        ]
    if scenario == 'kv_pressure':
        return [VLLMServerSim(sid, base_decode_tps=92.0, kv_capacity_tokens=9600.0) for sid in ('ai', 'ai1', 'ai2')]
    return [VLLMServerSim(sid, base_decode_tps=92.0, kv_capacity_tokens=11000.0) for sid in ('ai', 'ai1', 'ai2')]


class _LegacyLinUCB:
    """In-memory equivalent of 14-dim vllm_bandit.LinUCB for fast simulation."""

    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.A, self.b = {}, {}

    def select(self, elig, req, snapshots, active_work):
        best = (-1e18, elig[0], None)
        for sid in elig:
            if sid not in self.A:
                self.A[sid], self.b[sid] = np.eye(14), np.zeros(14)
            snap = snapshots[sid]
            m, v, perf = snap['metrics'], snap['vllm'], snap['vllm_performance']
            gpu_util = max(g['utilization_pct'] for g in m['gpus']) / 100.0
            gpu_mem = max(g['memory_used_mib'] / g['memory_total_mib'] for g in m['gpus'])
            in_r, out_r = perf.get('input_tokens_per_second'), perf.get('output_tokens_per_second')
            x = np.array([
                1.0, m['cpu_pct'] / 100.0, m['memory_pct'] / 100.0, gpu_util, gpu_mem,
                min(req.input_tokens / 4096.0, 2.0),
                min(req.predicted_output_tokens / 4096.0, 2.0) + min(len(active_work[sid]), 10),
                min(in_r / 1000.0, 2.0) if in_r is not None else 0.0,
                min(out_r / 100.0, 2.0) if out_r is not None else 0.0,
                float(in_r is not None), float(out_r is not None),
                min(v.get('num_requests_running', 0) / 10.0, 2.0),
                min(v.get('num_requests_waiting', 0) / 10.0, 2.0),
                v.get('kv_cache_usage_perc', 0.0),
            ], dtype=float)
            inv_x = np.linalg.solve(self.A[sid], x)
            sc = float(self.b[sid] @ inv_x + self.alpha * math.sqrt(max(0.0, float(x @ inv_x))))
            if sc > best[0]:
                best = (sc, sid, x)
        return best[1], {'x': best[2]}

    def update(self, sid, ctx, total_lat):
        r = -min(math.log1p(max(total_lat, 0.0) / 10.0), 5.0)
        x = ctx['x']
        self.A[sid] += np.outer(x, x)
        self.b[sid] += r * x


def run_episode(policy_kind, scenario, requests, max_inflight=4, queue_strategy='fifo',
                kv_guard=False, rl_agent=None, dt=0.05, poll_seconds=3.0, online_learn=True):
    servers = {s.server_id: s for s in make_servers(scenario)}
    all_sids = list(servers.keys())
    for s in servers.values():
        s.poll(0.0)

    snapshots = {sid: s.polled_snapshot for sid, s in servers.items()}
    active_work = {sid: [] for sid in all_sids}
    rr_idx = 0
    legacy_bandit = _LegacyLinUCB(0.5) if policy_kind == 'linucb' else None

    wait_queue: list[SimRequest] = []
    req_idx = 0
    completed = []
    now = 0.0
    next_poll = poll_seconds

    def build_items(allowed_set):
        return [{
            'server_id': sid,
            'snapshot': snapshots[sid],
            'active_works': active_work[sid],
            'performance': snapshots[sid]['vllm_performance'],
            'max_inflight': max_inflight,
            'eligible': sid in allowed_set,
        } for sid in all_sids]

    def eff_pred(req):
        if policy_kind == 'rl_attn' and rl_agent is not None:
            return rl_agent.calibrate_prediction(req.predicted_output_tokens, category=req.category)
        return req.predicted_output_tokens

    def kv_safe(base_elig, req, pred_out):
        safe = []
        for sid in base_elig:
            if not active_work[sid]:
                safe.append(sid)
                continue
            snap = snapshots[sid]
            w = estimate_server_workload(
                req.input_tokens, pred_out, snap['vllm_performance'],
                active_work[sid], now=now, speed_ratio=rl_agent.speed_ratio(sid) if rl_agent else 1.0,
                kv_polled=float(snap['vllm']['kv_cache_usage_perc']),
                engine_waiting=float(snap['vllm']['num_requests_waiting']),
            )
            if w['est_kv_after'] <= 0.88:
                safe.append(sid)
        return safe

    while len(completed) < len(requests) and now < 2500.0:
        while req_idx < len(requests) and requests[req_idx].arrival_time <= now:
            wait_queue.append(requests[req_idx])
            req_idx += 1

        if now >= next_poll:
            for sid, srv in servers.items():
                snapshots[sid] = srv.poll(now)
            next_poll += poll_seconds

        while wait_queue:
            base_elig = [sid for sid in all_sids if len(active_work[sid]) < max_inflight]
            if not base_elig:
                break

            if queue_strategy == 'rl_smart' and len(wait_queue) > 1 and rl_agent is not None:
                window = min(len(wait_queue), 12)
                best_pos, best_allowed, best_util = None, None, -1e18
                for pos in range(window):
                    cand = wait_queue[pos]
                    waited = now - cand.arrival_time
                    c_pred = eff_pred(cand)
                    if kv_guard and waited < 15.0:
                        safe = kv_safe(base_elig, cand, c_pred)
                        if not safe:
                            continue
                        allowed = set(safe)
                    else:
                        allowed = set(base_elig)
                    q_vals, _, _, mask, works, _ = rl_agent.evaluate_cluster(
                        build_items(allowed), cand.input_tokens, c_pred, len(wait_queue), now
                    )
                    elig_idx = [i for i, ok in enumerate(mask) if ok]
                    bi = max(elig_idx, key=lambda i: float(q_vals[i]))
                    aging = 0.08 * waited + 0.008 * (waited * waited)
                    util = -(works[bi]['est_completion'] / 8.5) + 1.15 * float(q_vals[bi]) + aging
                    if util > best_util:
                        best_util, best_pos, best_allowed = util, pos, allowed
                if best_pos is None:
                    break
                req = wait_queue[best_pos]
                allowed_set = best_allowed
            else:
                best_pos = 0
                req = wait_queue[0]
                waited = now - req.arrival_time
                allowed_set = set(base_elig)
                if kv_guard and waited < 12.0:
                    safe = kv_safe(base_elig, req, eff_pred(req))
                    if not safe:
                        break
                    allowed_set = set(safe)

            waited_sec = now - req.arrival_time
            pred_used = eff_pred(req)
            ctx = {}
            if policy_kind == 'rl_attn':
                sid, ctx = rl_agent.select_server(
                    build_items(allowed_set), req.input_tokens, pred_used,
                    len(wait_queue), now=now, training_enabled=online_learn,
                )
            elif policy_kind == 'round_robin':
                for off in range(len(all_sids)):
                    k = (rr_idx + off) % len(all_sids)
                    if all_sids[k] in allowed_set:
                        sid = all_sids[k]
                        rr_idx = (k + 1) % len(all_sids)
                        break
            elif policy_kind == 'least_inflight':
                sid = min(allowed_set, key=lambda s: (len(active_work[s]), snapshots[s]['vllm']['kv_cache_usage_perc'], s))
            elif policy_kind == 'shortest_predicted':
                scores = []
                fallback = False
                for s in sorted(allowed_set):
                    perf = snapshots[s]['vllm_performance']
                    in_r, out_r = perf.get('uncached_input_tokens_per_second'), perf.get('output_tokens_per_second')
                    if not in_r or not out_r:
                        fallback = True
                        break
                    own = req.input_tokens / in_r + req.predicted_output_tokens / out_r
                    rem = sum(max(0.0, w['input_tokens'] / in_r + w['predicted_output_tokens'] / out_r - (now - w['start']))
                              for w in active_work[s])
                    scores.append((own + rem, s))
                if fallback:
                    for off in range(len(all_sids)):
                        k = (rr_idx + off) % len(all_sids)
                        if all_sids[k] in allowed_set:
                            sid = all_sids[k]
                            rr_idx = (k + 1) % len(all_sids)
                            break
                else:
                    sid = min(scores)[1]
            else:
                sid, ctx = legacy_bandit.select(sorted(allowed_set), req, snapshots, active_work)

            wait_queue.pop(best_pos)
            wid = f'w{req.req_id}'
            active_work[sid].append({
                'work_id': wid, 'start': now,
                'input_tokens': req.input_tokens, 'predicted_output_tokens': pred_used,
            })
            servers[sid].admit(RunningJob(
                req=req, server_id=sid, dispatch_time=now, queue_seconds=waited_sec,
                prefill_remaining=float(req.input_tokens), decode_remaining=float(req.actual_output_tokens),
                work_id=wid, decision_ctx=ctx,
            ))

        for sid, srv in servers.items():
            for job in srv.step(now, dt):
                end_t = now + dt
                service_sec = end_t - job.dispatch_time
                total_lat = service_sec + job.queue_seconds
                active_work[sid] = [w for w in active_work[sid] if w['work_id'] != job.work_id]
                if policy_kind == 'rl_attn':
                    rl_agent.observe_complete(
                        sid, job.decision_ctx, service_sec, True,
                        actual_input_tokens=job.req.input_tokens,
                        actual_output_tokens=job.req.actual_output_tokens,
                        predicted_output_tokens=job.req.predicted_output_tokens,
                        category=job.req.category,
                        preemptions=job.preemption_count, learn=online_learn,
                    )
                elif policy_kind == 'linucb' and online_learn:
                    legacy_bandit.update(sid, job.decision_ctx, total_lat)
                completed.append({
                    'bucket': job.req.bucket, 'total_latency': total_lat,
                    'service': service_sec, 'queue': job.queue_seconds,
                    'preemptions': job.preemption_count,
                })
        now += dt

    lats = [r['total_latency'] for r in completed]
    short_lats = [r['total_latency'] for r in completed if r['bucket'] == 0]
    return {
        'completed': len(completed),
        'mean_latency_seconds': statistics.mean(lats),
        'p95_latency_seconds': float(np.percentile(lats, 95)),
        'short_mean_latency_seconds': statistics.mean(short_lats) if short_lats else 0.0,
        'mean_queue_seconds': statistics.mean(r['queue'] for r in completed),
        'preemptions': sum(r['preemptions'] for r in completed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-inflight', type=int, default=4)
    parser.add_argument('--train-episodes', type=int, default=8)
    parser.add_argument('--requests', type=int, default=220)
    parser.add_argument('--seeds', nargs='+', type=int, default=[101, 202, 303])
    parser.add_argument('--output', default='reports/rl_architecture_benchmark.json')
    parser.add_argument('--export-db', default=None, help='Optional SQLite DB path to save warm-started RL weights')
    args = parser.parse_args()

    scenarios = ['mixed_heavy_burst', 'kv_pressure', 'dynamic_slowdown', 'realistic_prod', 'realistic_prod_biased']
    t0 = time.monotonic()
    warm_agent = FactoredAttentionRL(db_path=args.export_db, seed=42)
    for ep in range(args.train_episodes):
        sc = scenarios[ep % 4]
        reqs = generate_workload(sc, n_requests=180, seed=10 + ep)
        # Reset transient per-episode runtime trackers between episodes
        warm_agent.speed_ratios.clear()
        warm_agent.last_server_tr.clear()
        warm_agent.active_trs.clear()
        qstrat = 'fifo' if ep % 2 == 0 else 'rl_smart'
        run_episode('rl_attn', sc, reqs, max_inflight=args.max_inflight,
                    queue_strategy=qstrat, kv_guard=(qstrat == 'rl_smart'),
                    rl_agent=warm_agent, online_learn=True)
    warm_agent.speed_ratios.clear()
    warm_agent.last_server_tr.clear()
    warm_agent.active_trs.clear()
    warm_agent.calibrator = type(warm_agent.calibrator)()
    if args.export_db:
        warm_agent.save()
    train_sec = time.monotonic() - t0
    print(f'Warm-start pre-training ({args.train_episodes} episodes) finished in {train_sec:.1f}s (updates={warm_agent.updates})', flush=True)

    # Detach db before cloning for isolated evaluation runs
    warm_db = warm_agent.db
    warm_agent.db = None

    report = {
        'config': {
            'max_inflight': args.max_inflight,
            'train_episodes': args.train_episodes,
            'requests_per_run': args.requests,
            'eval_seeds': args.seeds,
            'rl_architecture': 'factored_cross_server_attention_rl',
        },
        'scenarios': {},
    }

    configs = [
        ('round_robin', 'round_robin', 'fifo', False),
        ('least_inflight', 'least_inflight', 'fifo', False),
        ('shortest_predicted', 'shortest_predicted', 'fifo', False),
        ('linucb_14d', 'linucb', 'fifo', False),
        ('rl_attn_fifo', 'rl_attn', 'fifo', False),
        ('rl_attn_smart', 'rl_attn', 'rl_smart', True),
    ]

    for sc in scenarios:
        print(f'\n=== Scenario: {sc} (max_inflight={args.max_inflight}) ===')
        print(f'{"Policy":<22} {"MeanLat(s)":>10} {"vs RR(s)":>10} {"P95(s)":>9} {"Short(s)":>9} {"Queue(s)":>9} {"Preempt":>8}')
        print('-' * 82)
        sc_res = {}
        for label, pkind, qstrat, kvg in configs:
            runs = []
            for sd in args.seeds:
                reqs = generate_workload(sc, n_requests=args.requests, seed=sd)
                agent = copy.deepcopy(warm_agent) if pkind == 'rl_attn' else None
                runs.append(run_episode(pkind, sc, reqs, max_inflight=args.max_inflight,
                                        queue_strategy=qstrat, kv_guard=kvg, rl_agent=agent, online_learn=True))
            sc_res[label] = {k: round(statistics.mean(r[k] for r in runs), 3) for k in runs[0]}
        rr_lat = sc_res['round_robin']['mean_latency_seconds']
        for label, m in sc_res.items():
            diff = rr_lat - m['mean_latency_seconds']
            m['improvement_vs_rr_seconds'] = round(diff, 3)
            print(f'{label:<22} {m["mean_latency_seconds"]:10.2f} {diff:+10.2f} {m["p95_latency_seconds"]:9.2f} '
                  f'{m["short_mean_latency_seconds"]:9.2f} {m["mean_queue_seconds"]:9.2f} {m["preemptions"]:8.1f}', flush=True)
        report['scenarios'][sc] = sc_res

    avg_rr = statistics.mean(report['scenarios'][s]['round_robin']['mean_latency_seconds'] for s in scenarios)
    avg_fifo = statistics.mean(report['scenarios'][s]['rl_attn_fifo']['mean_latency_seconds'] for s in scenarios)
    avg_smart = statistics.mean(report['scenarios'][s]['rl_attn_smart']['mean_latency_seconds'] for s in scenarios)
    report['overall_average'] = {
        'round_robin_seconds': round(avg_rr, 3),
        'rl_attn_fifo_seconds': round(avg_fifo, 3),
        'rl_attn_fifo_gain_seconds': round(avg_rr - avg_fifo, 3),
        'rl_attn_smart_seconds': round(avg_smart, 3),
        'rl_attn_smart_gain_seconds': round(avg_rr - avg_smart, 3),
    }
    print(f'\n>>> OVERALL AVERAGE ({len(scenarios)} scenarios, max_inflight={args.max_inflight}):')
    print(f'    Round-Robin: {avg_rr:.2f}s | RL (FIFO): {avg_fifo:.2f}s ({avg_rr - avg_fifo:+.2f}s) | '
          f'RL (Smart+Guard): {avg_smart:.2f}s ({avg_rr - avg_smart:+.2f}s)')

    if warm_db is not None:
        warm_db.close()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved benchmark report to {out_path}')


if __name__ == '__main__':
    main()
