"""Bounded FIFO / RL-Smart admission and atomic server reservation with single-leader caching."""
import asyncio
import time
import uuid
from collections import deque
from dataclasses import dataclass

from fastapi import HTTPException

from bandit import features
from workload import estimate_seconds, estimate_server_workload, snapshot as work_snapshot


@dataclass(eq=False)
class _Waiter:
    input_tokens: int
    predicted: int
    arrived_at: float
    category: str | None = None


class Dispatcher:
    def __init__(self, state):
        self.state = state
        self.condition = asyncio.Condition(state.lock)
        self.waiters = deque()
        self.rejected = 0
        self.timed_out = 0
        self.next_server = 0
        # Single-leader smart-pick cache prevents Thundering Herd redundant RL forward passes
        self._pick_cache = None  # (cache_key, timestamp, chosen_waiter, allowed_ids)
        self.smart_eval_count = 0

    def _effective_predicted(self, predicted, category):
        rl = getattr(self.state, 'rl', None)
        if rl is not None and hasattr(rl, 'calibrate_prediction') and self.state.config.get('policy') == 'rl_attn':
            return rl.calibrate_prediction(predicted, category=category)
        return predicted

    def _healthy_servers(self, now_wall):
        state = self.state
        max_age = state.config['max_metric_age_seconds']
        healthy = []
        for server in state.config['servers']:
            sid = server['id']
            snap = state.status.get(sid, {})
            if not snap.get('healthy') or now_wall - snap['checked_at'] > max_age:
                continue
            healthy.append((server, snap))
        return healthy

    def _build_rl_items(self, healthy, allowed_ids):
        state = self.state
        items = []
        for server, snap in healthy:
            sid = server['id']
            perf = state.bandit.recent_performance(sid)
            if state.config.get('backend') == 'vllm':
                perf = {**perf, **snap.get('vllm_performance', {})}
            items.append({
                'server_id': sid,
                'server': server,
                'snapshot': snap,
                'active_works': list(state.active_work[sid].values()),
                'performance': perf,
                'max_inflight': server.get('max_inflight', 1),
                'eligible': sid in allowed_ids,
            })
        return items

    def _kv_safe_ids(self, healthy, base_eligible_ids, input_tokens, predicted, now_mono):
        state = self.state
        threshold = float(state.config.get('kv_admission_threshold', 0.88))
        rl = getattr(state, 'rl', None)
        kv_cap = getattr(rl, 'kv_capacity_tokens', 11000.0) if rl is not None else 11000.0
        max_seqs = getattr(rl, 'max_num_seqs', 4) if rl is not None else 4
        safe = []
        for server, snap in healthy:
            sid = server['id']
            if sid not in base_eligible_ids:
                continue
            works = list(state.active_work[sid].values())
            if not works:
                safe.append(sid)
                continue
            perf = state.bandit.recent_performance(sid)
            if state.config.get('backend') == 'vllm':
                perf = {**perf, **snap.get('vllm_performance', {})}
            engine = snap.get('vllm') or {}
            speed_ratio = rl.speed_ratio(sid) if rl is not None else 1.0
            w = estimate_server_workload(
                input_tokens, predicted, perf, works, now=now_mono,
                speed_ratio=speed_ratio,
                kv_polled=float(engine.get('kv_cache_usage_perc', 0.0)),
                engine_waiting=float(engine.get('num_requests_waiting', 0.0)),
                kv_capacity_tokens=kv_cap, max_num_seqs=max_seqs,
            )
            if w['est_kv_after'] <= threshold:
                safe.append(sid)
        return safe

    def _state_cache_key(self, healthy, base_eligible_ids):
        state = self.state
        active_sig = tuple((s['id'], state.active[s['id']], snap.get('checked_at', 0)) for s, snap in healthy)
        waiter_sig = tuple(id(w) for w in list(self.waiters)[:int(state.config.get('smart_queue_window', 12))])
        return (active_sig, tuple(base_eligible_ids), waiter_sig)

    def _pick_smart_waiter(self, healthy, base_eligible_ids, now_mono):
        """Select best queued request via Smooth Quadratic Aging + KV-Fit + RL score (cached per state wave)."""
        state = self.state
        cache_key = self._state_cache_key(healthy, base_eligible_ids)
        if self._pick_cache is not None:
            prev_key, prev_t, prev_waiter, prev_allowed = self._pick_cache
            if prev_key == cache_key and (now_mono - prev_t) < 0.15:
                return prev_waiter, prev_allowed

        self.smart_eval_count += 1
        rl = getattr(state, 'rl', None)
        use_kv_guard = bool(state.config.get('kv_admission_guard', True))
        window = min(len(self.waiters), int(state.config.get('smart_queue_window', 12)))
        best_waiter = None
        best_allowed = None
        best_util = -1e18

        for idx in range(window):
            cand = self.waiters[idx]
            waited = max(0.0, now_mono - cand.arrived_at)
            eff_pred = self._effective_predicted(cand.predicted, cand.category)
            if use_kv_guard and waited < 15.0:
                safe = self._kv_safe_ids(healthy, base_eligible_ids, cand.input_tokens, eff_pred, now_mono)
                if not safe:
                    continue
                allowed = set(safe)
            else:
                allowed = set(base_eligible_ids)

            if rl is not None and state.config.get('backend') == 'vllm':
                items = self._build_rl_items(healthy, allowed)
                q_vals, _, _, mask, works, _ = rl.evaluate_cluster(
                    items, cand.input_tokens, eff_pred, len(self.waiters), now_mono
                )
                elig_idx = [i for i, ok in enumerate(mask) if ok]
                bi = max(elig_idx, key=lambda i: float(q_vals[i]))
                est_comp = works[bi]['est_completion']
                rl_score = float(q_vals[bi])
            else:
                est_comp = cand.input_tokens / 2100.0 + eff_pred / 90.0
                rl_score = 0.0

            aging = 0.08 * waited + 0.008 * (waited * waited)
            util = -(est_comp / 8.5) + 1.15 * rl_score + aging
            if util > best_util:
                best_util = util
                best_waiter = cand
                best_allowed = allowed

        self._pick_cache = (cache_key, now_mono, best_waiter, best_allowed)
        return best_waiter, best_allowed

    def _build_legacy_context(self, server, snap, input_tokens, predicted, perf):
        state = self.state
        sid = server['id']
        if state.config.get('backend') == 'vllm':
            from vllm_bandit import features as vllm_features
            return vllm_features(snap['metrics'], input_tokens, predicted, state.active[sid], perf, snap['vllm'])
        return features(snap['metrics'], input_tokens, predicted, state.active[sid], perf)

    async def reserve(self, input_tokens, predicted, category=None):
        state = self.state
        started = time.monotonic()
        marker = _Waiter(input_tokens=input_tokens, predicted=predicted, arrived_at=started, category=category)
        deadline = started + state.config.get('queue_wait_seconds', 60)
        queue_strategy = state.config.get('queue_strategy', 'fifo')
        policy = state.config.get('policy', 'linucb')

        async with self.condition:
            if len(self.waiters) >= state.config.get('queue_max_size', 100):
                self.rejected += 1
                raise HTTPException(503, 'Request queue is full')
            self.waiters.append(marker)
            self._pick_cache = None
            try:
                while True:
                    now_wall = time.time()
                    now_mono = time.monotonic()
                    healthy = self._healthy_servers(now_wall)
                    base_eligible_ids = [
                        server['id'] for server, _ in healthy
                        if state.active[server['id']] < server.get('max_inflight', 1)
                    ]

                    can_dispatch = False
                    allowed_ids = set(base_eligible_ids)
                    eff_pred = self._effective_predicted(predicted, category)

                    if base_eligible_ids:
                        if queue_strategy == 'rl_smart' and len(self.waiters) > 1:
                            chosen_waiter, chosen_allowed = self._pick_smart_waiter(healthy, base_eligible_ids, now_mono)
                            if chosen_waiter is marker and chosen_allowed:
                                can_dispatch = True
                                allowed_ids = chosen_allowed
                        elif self.waiters[0] is marker:
                            if queue_strategy == 'rl_smart' and bool(state.config.get('kv_admission_guard', True)):
                                waited = max(0.0, now_mono - marker.arrived_at)
                                if waited < 12.0:
                                    safe = self._kv_safe_ids(healthy, base_eligible_ids, input_tokens, eff_pred, now_mono)
                                    if safe:
                                        can_dispatch = True
                                        allowed_ids = set(safe)
                                else:
                                    can_dispatch = True
                            else:
                                can_dispatch = True

                    if can_dispatch:
                        rl_ctx = None
                        rl = getattr(state, 'rl', None)
                        if policy == 'rl_attn' and rl is not None and state.config.get('backend') == 'vllm':
                            items = self._build_rl_items(healthy, allowed_ids)
                            sid, rl_ctx = rl.select_server(
                                items, input_tokens, eff_pred, len(self.waiters),
                                now=now_mono, training_enabled=state.config.get('training_enabled', True),
                            )
                            chosen_item = next(it for it in items if it['server_id'] == sid)
                            server = chosen_item['server']
                            x = self._build_legacy_context(server, chosen_item['snapshot'], input_tokens, predicted, chosen_item['performance'])
                            own = rl_ctx['work']['est_completion']
                        else:
                            eligible = []
                            for server, snap in healthy:
                                sid = server['id']
                                if sid not in allowed_ids:
                                    continue
                                perf = state.bandit.recent_performance(sid)
                                if state.config.get('backend') == 'vllm':
                                    perf = {**perf, **snap.get('vllm_performance', {})}
                                x = self._build_legacy_context(server, snap, input_tokens, predicted, perf)
                                own = estimate_seconds(input_tokens, predicted, perf)
                                existing = [work_snapshot(w)['estimated_remaining_seconds'] for w in state.active_work[sid].values()]
                                estimate = own + sum(existing) if own is not None and all(v is not None for v in existing) else None
                                eligible.append((state.bandit.score(sid, x), server, x, estimate, own, snap))

                            if policy == 'round_robin' or (policy == 'shortest_predicted' and any(item[3] is None for item in eligible)):
                                ordered = state.config['servers']
                                eligible_ids_map = {item[1]['id']: item for item in eligible}
                                for offset in range(len(ordered)):
                                    index = (self.next_server + offset) % len(ordered)
                                    if ordered[index]['id'] in eligible_ids_map:
                                        _, server, x, _, own, _ = eligible_ids_map[ordered[index]['id']]
                                        self.next_server = (index + 1) % len(ordered)
                                        break
                            elif policy == 'least_inflight':
                                _, server, x, _, own, _ = min(
                                    eligible,
                                    key=lambda item: (
                                        state.active[item[1]['id']],
                                        (item[5].get('vllm') or {}).get('kv_cache_usage_perc', 0.0),
                                        item[1]['id'],
                                    ),
                                )
                            elif policy == 'shortest_predicted':
                                _, server, x, _, own, _ = min(eligible, key=lambda item: (item[3], item[1]['id']))
                            else:
                                _, server, x, _, own, _ = max(eligible, key=lambda item: (item[0], item[1]['id']))

                        state.active[server['id']] += 1
                        work_id = uuid.uuid4().hex
                        state.active_work[server['id']][work_id] = {
                            'start': now_mono,
                            'input_tokens': input_tokens,
                            'predicted_output_tokens': eff_pred,
                            'estimated_service_seconds': own,
                        }
                        if rl_ctx is not None and hasattr(state, 'rl_contexts'):
                            state.rl_contexts[work_id] = rl_ctx
                        self.waiters.remove(marker)
                        self._pick_cache = None
                        self.condition.notify_all()
                        return server, x, now_mono - started, work_id

                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.timed_out += 1
                        raise HTTPException(503, 'Timed out waiting for a healthy server')
                    wait_timeout = min(remaining, 0.5) if queue_strategy == 'rl_smart' else remaining
                    try:
                        await asyncio.wait_for(self.condition.wait(), wait_timeout)
                    except asyncio.TimeoutError:
                        if time.monotonic() >= deadline:
                            self.timed_out += 1
                            raise HTTPException(503, 'Timed out waiting for a healthy server')
            finally:
                if marker in self.waiters:
                    self.waiters.remove(marker)
                    self._pick_cache = None
                    self.condition.notify_all()
