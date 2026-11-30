"""Factored Cross-Server Attention RL load balancer (pure NumPy, SQLite persistent).

Architecture:
- Permutation-equivariant per-server residual encoder (24 real-time workload/KV/host/speed features)
- Scaled dot-product Cross-Server Self-Attention + Mean/Max cluster pooling
- Bounded residual Q-network on top of continuous-batching excess-cost physics prior
- Factored per-server Post-Decision MDP TD updates (Whittle-index decomposition)
  with co-runner externality credit assignment & Prioritized Experience Replay (PER)
- Dual-timescale online adaptation: fast per-server speed-ratio EWMA + neural residual updates
- Shrinkage Online Output-Token Calibrator to correct predictor domain shift (e.g. Q4_K_M -> AWQ)
"""
import json
import math
import sqlite3
import time
from collections import deque

import numpy as np

from workload import (
    DEFAULT_DECODE_TPS,
    DEFAULT_KV_CAPACITY_TOKENS,
    DEFAULT_PREFILL_TPS,
    estimate_server_workload,
)

RL_FEATURE_DIM = 24
RL_GLOBAL_DIM = 4
RL_MODEL_KEY = 'factored_attn_rl_v1'


class OnlineTokenCalibrator:
    """Empirical-Bayes shrinkage EWMA calibrator for predicted -> actual output tokens.

    Corrects systematic bias (such as Q4_K_M predictor running on AWQ/vLLM) per category
    while staying close to 1.0 (dead-zone shrinkage) when predictions are unbiased.
    """

    def __init__(self, alpha=0.14, dead_zone=0.10):
        self.alpha = alpha
        self.dead_zone = dead_zone
        self.global_ratio = 1.0
        self.global_count = 0
        self.cat_ratios = {}
        self.cat_counts = {}

    def effective_ratio(self, category=None):
        g_w = min(0.85, self.global_count / (self.global_count + 8.0))
        g_shrunk = g_w * self.global_ratio + (1.0 - g_w) * 1.0
        if category and category in self.cat_ratios and self.cat_counts.get(category, 0) >= 4:
            c_n = self.cat_counts[category]
            c_w = min(0.75, c_n / (c_n + 6.0))
            raw = c_w * self.cat_ratios[category] + (1.0 - c_w) * g_shrunk
        else:
            raw = g_shrunk
        # Dead-zone around 1.0 prevents chasing pure sampling noise on unbiased predictors
        if abs(raw - 1.0) <= self.dead_zone:
            return 1.0
        if raw > 1.0:
            return 1.0 + (raw - 1.0 - self.dead_zone)
        return 1.0 - (1.0 - raw - self.dead_zone)

    def calibrate(self, predicted_tokens, category=None):
        pred = max(16.0, float(predicted_tokens))
        ratio = max(0.30, min(3.0, self.effective_ratio(category)))
        return int(max(16, min(4096, round(pred * ratio))))

    def observe(self, predicted_tokens, actual_tokens, category=None):
        if (not isinstance(predicted_tokens, (int, float)) or not isinstance(actual_tokens, (int, float))
                or predicted_tokens <= 0 or actual_tokens <= 0):
            return
        ratio = max(0.25, min(3.5, float(actual_tokens) / float(predicted_tokens)))
        self.global_ratio = self.alpha * ratio + (1.0 - self.alpha) * self.global_ratio
        self.global_count += 1
        if category:
            old = self.cat_ratios.get(category, self.global_ratio)
            self.cat_ratios[category] = self.alpha * ratio + (1.0 - self.alpha) * old
            self.cat_counts[category] = self.cat_counts.get(category, 0) + 1

    def serialize(self):
        return {
            'global_ratio': self.global_ratio,
            'global_count': self.global_count,
            'cat_ratios': self.cat_ratios,
            'cat_counts': self.cat_counts,
        }

    def load_serialized(self, data):
        if not data:
            return
        self.global_ratio = float(data.get('global_ratio', 1.0))
        self.global_count = int(data.get('global_count', 0))
        self.cat_ratios = {str(k): float(v) for k, v in (data.get('cat_ratios') or {}).items()}
        self.cat_counts = {str(k): int(v) for k, v in (data.get('cat_counts') or {}).items()}


def build_server_features(snapshot, input_tokens, predicted_output_tokens, active_works,
                          performance, now, max_inflight, speed_ratio=1.0, is_eligible=True,
                          kv_capacity_tokens=DEFAULT_KV_CAPACITY_TOKENS, max_num_seqs=4):
    """Build 24-dim real-time server feature vector and workload breakdown."""
    metrics = snapshot['metrics']
    engine = snapshot.get('vllm') or {}
    gpus = metrics['gpus']
    gpu_util = max(g['utilization_pct'] for g in gpus) / 100.0
    gpu_mem = max(g['memory_used_mib'] / g['memory_total_mib'] for g in gpus)
    inflight = len(active_works)
    kv_polled = float(engine.get('kv_cache_usage_perc', 0.0))
    eng_wait = float(engine.get('num_requests_waiting', 0.0))

    work = estimate_server_workload(
        input_tokens, predicted_output_tokens, performance, active_works,
        now=now, speed_ratio=speed_ratio, kv_polled=kv_polled,
        engine_waiting=eng_wait, kv_capacity_tokens=kv_capacity_tokens,
        max_num_seqs=max_num_seqs,
    )

    req_is_heavy = 1.0 if (predicted_output_tokens >= 900 or input_tokens >= 2200) else 0.0
    req_is_short = 1.0 if (predicted_output_tokens <= 320 and input_tokens <= 600) else 0.0
    mix_mismatch = (req_is_short * (work['heavy_count'] > 0)) + (req_is_heavy * (work['short_count'] > 0))

    vec = np.array([
        1.0,
        float(is_eligible),
        inflight / max(1, max_inflight),
        min(float(engine.get('num_requests_running', 0.0)) / max(1, max_num_seqs), 2.0),
        min(eng_wait / max(1, max_num_seqs), 2.0),
        kv_polled,
        min(work['est_kv_after'], 2.0),
        min(work['kv_overflow_risk'], 3.0),
        gpu_util,
        gpu_mem,
        metrics['cpu_pct'] / 100.0,
        min(work['in_tps'] / 2500.0, 2.0),
        min(work['out_tps'] / 100.0, 2.0),
        min(float(speed_ratio), 1.5),
        min(input_tokens / 4096.0, 2.0),
        min(predicted_output_tokens / 2048.0, 2.0),
        min(work['rem_prefill_toks'] / 4096.0, 2.0),
        min(work['rem_decode_toks'] / 2048.0, 3.0),
        min(work['sum_rem_time'] / 30.0, 3.0),
        min(work['min_rem_time'] / 20.0, 2.0),
        min(work['est_excess'] / 20.0, 3.0),
        min(work['extra_delay_to_others'] / 20.0, 3.0),
        float(mix_mismatch),
        min(work['heavy_count'] / 3.0, 1.5),
    ], dtype=np.float64)
    return vec, work


class _AdamW:
    def __init__(self, params, lr=2.5e-3, wd=3e-4):
        self.lr = lr
        self.wd = wd
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        for k, g in grads.items():
            gn = float(np.linalg.norm(g))
            if gn > 3.0:
                g = g * (3.0 / gn)
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            mh = self.m[k] / bc1
            vh = self.v[k] / bc2
            decay = self.wd * params[k] if params[k].ndim >= 2 else 0.0
            params[k] -= self.lr * (mh / (np.sqrt(vh) + eps) + decay)


class FactoredAttentionQNet:
    """Permutation-equivariant Cross-Server Self-Attention Residual Q-Network."""

    def __init__(self, f_dim=RL_FEATURE_DIM, g_dim=RL_GLOBAL_DIM, hidden=40, attn_dim=20, seed=42):
        rng = np.random.default_rng(seed)
        self.f_dim = f_dim
        self.g_dim = g_dim
        self.hidden = hidden
        self.attn_dim = attn_dim
        h, d = hidden, attn_dim
        ctx_dim = 2 * h + g_dim
        pair_in = h + d + h + ctx_dim

        def init(r, c, scale=1.0):
            return rng.normal(0.0, scale * math.sqrt(2.0 / (r + c)), size=(r, c))

        self.params = {
            'W1': init(f_dim, h), 'b1': np.zeros(h),
            'W2': init(h, h), 'b2': np.zeros(h),
            'Wq': init(h, d), 'Wk': init(h, d), 'Wv_a': init(h, d),
            'Wa1': init(pair_in, h), 'ba1': np.zeros(h),
            'Wa2': init(h, 1, 0.05), 'ba2': np.zeros(1),
        }

    def copy_from(self, other, tau=1.0):
        for k in self.params:
            self.params[k] = tau * other.params[k] + (1.0 - tau) * self.params[k]

    def serialize(self):
        return {k: v.tolist() for k, v in self.params.items()}

    def load_serialized(self, data):
        for k in self.params:
            arr = np.array(data[k], dtype=np.float64)
            if arr.shape != self.params[k].shape:
                raise ValueError(f'Incompatible RL weight shape for {k}: {arr.shape} != {self.params[k].shape}')
            self.params[k] = arr

    @staticmethod
    def _silu(x):
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
        return x * s, s

    @staticmethod
    def _silu_grad(x, s):
        return s * (1.0 + x * (1.0 - s))

    def forward(self, X, g):
        p = self.params
        n_servers = X.shape[0]
        a1 = X @ p['W1'] + p['b1']
        h1, s1 = self._silu(a1)
        a2 = h1 @ p['W2'] + p['b2']
        h2, s2 = self._silu(a2)
        h = h1 + h2

        scale = 1.0 / math.sqrt(self.attn_dim)
        q_a = h @ p['Wq']
        k_a = h @ p['Wk']
        v_a = h @ p['Wv_a']
        logits = (q_a @ k_a.T) * scale
        exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
        w_attn = exp_l / exp_l.sum(axis=1, keepdims=True)
        attn_out = w_attn @ v_a

        h_mean = h.mean(axis=0)
        h_max_idx = h.argmax(axis=0)
        h_max = h[h_max_idx, np.arange(self.hidden)]
        g_ctx = np.concatenate([h_mean, h_max, g])

        h_diff = h - h_mean[None, :]
        g_rep = np.broadcast_to(g_ctx[None, :], (n_servers, g_ctx.shape[0]))
        z = np.concatenate([h, attn_out, h_diff, g_rep], axis=1)

        aa1 = z @ p['Wa1'] + p['ba1']
        ha1, sa1 = self._silu(aa1)
        raw = (ha1 @ p['Wa2'] + p['ba2']).reshape(-1)
        out = 4.0 * np.tanh(raw / 4.0)
        cache = (X, g, a1, h1, s1, a2, h2, s2, h, q_a, k_a, v_a, w_attn, attn_out,
                 h_max_idx, g_ctx, z, aa1, ha1, sa1, raw, out)
        return out, cache

    def backward_single(self, cache, action_idx, dL_dout_a):
        p = self.params
        (X, g, a1, h1, s1, a2, h2, s2, h, q_a, k_a, v_a, w_attn, attn_out,
         h_max_idx, g_ctx, z, aa1, ha1, sa1, raw, out) = cache
        n_servers, h_dim, d_dim = h.shape[0], h.shape[1], self.attn_dim
        grads = {k: np.zeros_like(v) for k, v in p.items()}

        th = out[action_idx] / 4.0
        d_raw = np.zeros(n_servers)
        d_raw[action_idx] = dL_dout_a * (1.0 - th * th)

        grads['Wa2'] = ha1.T @ d_raw[:, None]
        grads['ba2'] = np.array([d_raw.sum()])
        daa1 = np.outer(d_raw, p['Wa2'].reshape(-1)) * self._silu_grad(aa1, sa1)
        grads['Wa1'] = z.T @ daa1
        grads['ba1'] = daa1.sum(axis=0)
        dz = daa1 @ p['Wa1'].T

        dh_part = dz[:, :h_dim]
        dattn_out = dz[:, h_dim:h_dim + d_dim]
        dh_diff = dz[:, h_dim + d_dim:2 * h_dim + d_dim]
        dg_rep = dz[:, 2 * h_dim + d_dim:]
        dg_ctx = dg_rep.sum(axis=0)

        dh_mean = dg_ctx[:h_dim] - dh_diff.sum(axis=0)
        dh_max = dg_ctx[h_dim:2 * h_dim]
        dh = dh_part + dh_diff + (dh_mean[None, :] / n_servers)
        for col in range(h_dim):
            dh[h_max_idx[col], col] += dh_max[col]

        dw_attn = dattn_out @ v_a.T
        dv_a = w_attn.T @ dattn_out
        dot = (dw_attn * w_attn).sum(axis=1, keepdims=True)
        dlogits = w_attn * (dw_attn - dot) * (1.0 / math.sqrt(d_dim))
        dq_a = dlogits @ k_a
        dk_a = dlogits.T @ q_a

        grads['Wq'] = h.T @ dq_a
        grads['Wk'] = h.T @ dk_a
        grads['Wv_a'] = h.T @ dv_a
        dh = dh + dq_a @ p['Wq'].T + dk_a @ p['Wk'].T + dv_a @ p['Wv_a'].T

        da2 = dh * self._silu_grad(a2, s2)
        grads['W2'] = h1.T @ da2
        grads['b2'] = da2.sum(axis=0)
        dh1 = dh + da2 @ p['W2'].T
        da1 = dh1 * self._silu_grad(a1, s1)
        grads['W1'] = X.T @ da1
        grads['b1'] = da1.sum(axis=0)
        return grads


class FactoredAttentionRL:
    """Production RL load-balancing agent with SQLite persistence, online adaptation, and token calibration."""

    def __init__(self, db_path=None, gamma_local=0.35, lr=2.5e-3,
                 eps_start=0.08, eps_end=0.01, eps_decay=180,
                 batch_size=24, train_every=2, save_every=10,
                 kv_capacity_tokens=DEFAULT_KV_CAPACITY_TOKENS, max_num_seqs=4, seed=42):
        self.db_path = db_path
        self.db = sqlite3.connect(db_path) if db_path else None
        self.gamma_local = gamma_local
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.train_every = train_every
        self.save_every = save_every
        self.kv_capacity_tokens = kv_capacity_tokens
        self.max_num_seqs = max_num_seqs
        self.rng = np.random.default_rng(seed)

        self.online = FactoredAttentionQNet(seed=seed)
        self.target = FactoredAttentionQNet(seed=seed)
        self.target.copy_from(self.online, tau=1.0)
        self.opt = _AdamW(self.online.params, lr=lr, wd=3e-4)
        self.calibrator = OnlineTokenCalibrator()

        self.replay = deque(maxlen=4000)
        self.priorities = deque(maxlen=4000)
        self.steps = 0
        self.updates = 0
        self.completions = 0
        self.speed_ratios = {}
        self.last_server_tr = {}
        self.active_trs = {}

        if self.db is not None:
            self.db.execute('''
                CREATE TABLE IF NOT EXISTS rl_models (
                    name TEXT PRIMARY KEY,
                    weights TEXT NOT NULL,
                    meta TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            ''')
            self.db.commit()
            self.load()

    def close(self):
        if self.db is not None:
            self.save()
            self.db.close()
            self.db = None

    def save(self):
        if self.db is None:
            return
        payload = {
            'online': self.online.serialize(),
            'target': self.target.serialize(),
        }
        meta = {
            'steps': self.steps,
            'updates': self.updates,
            'completions': self.completions,
            'speed_ratios': self.speed_ratios,
            'calibrator': self.calibrator.serialize(),
            'f_dim': self.online.f_dim,
            'g_dim': self.online.g_dim,
            'hidden': self.online.hidden,
            'attn_dim': self.online.attn_dim,
        }
        with self.db:
            self.db.execute(
                'INSERT OR REPLACE INTO rl_models(name, weights, meta, updated_at) VALUES (?,?,?,?)',
                (RL_MODEL_KEY, json.dumps(payload), json.dumps(meta), time.time()),
            )

    def load(self):
        if self.db is None:
            return False
        row = self.db.execute('SELECT weights, meta, updated_at FROM rl_models WHERE name=?', (RL_MODEL_KEY,)).fetchone()
        if row is None:
            return False
        weights = json.loads(row[0])
        meta = json.loads(row[1])
        updated_at = float(row[2])
        self.online.load_serialized(weights['online'])
        self.target.load_serialized(weights['target'])
        self.steps = int(meta.get('steps', 0))
        self.updates = int(meta.get('updates', 0))
        self.completions = int(meta.get('completions', 0))
        self.calibrator.load_serialized(meta.get('calibrator'))
        if time.time() - updated_at < 600.0:
            self.speed_ratios = {k: float(v) for k, v in (meta.get('speed_ratios') or {}).items()}
        else:
            self.speed_ratios = {}
        return True

    def calibrate_prediction(self, predicted_output_tokens, category=None):
        return self.calibrator.calibrate(predicted_output_tokens, category=category)

    def speed_ratio(self, server_id):
        return self.speed_ratios.get(server_id, 1.0)

    def current_epsilon(self, training_enabled=True):
        if not training_enabled:
            return 0.0
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(-self.steps / max(1, self.eps_decay))

    def stats(self, training_enabled=True):
        return {
            'architecture': 'factored_cross_server_attention_rl',
            'feature_dim': RL_FEATURE_DIM,
            'steps': self.steps,
            'updates': self.updates,
            'completions': self.completions,
            'replay_size': len(self.replay),
            'epsilon': round(self.current_epsilon(training_enabled), 4),
            'speed_ratios': {k: round(v, 3) for k, v in self.speed_ratios.items()},
            'calibrator': {
                'global_ratio': round(self.calibrator.global_ratio, 3),
                'samples': self.calibrator.global_count,
                'categories': len(self.calibrator.cat_ratios),
            },
        }

    def _physics_prior(self, works, input_tokens, predicted_output_tokens):
        prior = np.zeros(len(works), dtype=np.float64)
        req_is_heavy = (predicted_output_tokens >= 900 or input_tokens >= 2200)
        req_is_short = (predicted_output_tokens <= 320 and input_tokens <= 600)
        for i, w in enumerate(works):
            cost = w['est_excess'] + 0.90 * w['extra_delay_to_others'] + 16.0 * w['kv_overflow_risk']
            if req_is_short and w['heavy_count'] > 0:
                cost += 2.5 * w['heavy_count']
            elif req_is_heavy and w['short_count'] > 0:
                cost += 2.5 * w['short_count']
            prior[i] = -cost / 10.0
        return prior

    def evaluate_cluster(self, server_items, input_tokens, predicted_output_tokens, queue_len, now):
        feats, works, mask = [], [], []
        total_inflight = 0
        total_cap = 0
        for item in server_items:
            sid = item['server_id']
            aw = item['active_works']
            total_inflight += len(aw)
            total_cap += max(1, int(item['max_inflight']))
            vec, work = build_server_features(
                item['snapshot'], input_tokens, predicted_output_tokens, aw,
                item['performance'], now, item['max_inflight'],
                speed_ratio=self.speed_ratio(sid),
                is_eligible=bool(item['eligible']),
                kv_capacity_tokens=self.kv_capacity_tokens,
                max_num_seqs=self.max_num_seqs,
            )
            feats.append(vec)
            works.append(work)
            mask.append(bool(item['eligible']))

        X = np.stack(feats, axis=0)
        g = np.array([
            min(queue_len / 15.0, 2.0),
            total_inflight / max(1, total_cap),
            min(input_tokens / 4096.0, 2.0),
            min(predicted_output_tokens / 2048.0, 2.0),
        ], dtype=np.float64)
        mask_arr = np.array(mask, dtype=bool)
        residual, _ = self.online.forward(X, g)
        prior = self._physics_prior(works, input_tokens, predicted_output_tokens)
        Q = prior + residual
        return Q, X, g, mask_arr, works, prior

    def select_server(self, server_items, input_tokens, predicted_output_tokens, queue_len,
                      now=None, training_enabled=True):
        now = time.monotonic() if now is None else now
        Q, X, g, mask, works, prior = self.evaluate_cluster(
            server_items, input_tokens, predicted_output_tokens, queue_len, now
        )
        elig_idx = [i for i, ok in enumerate(mask) if ok]
        if not elig_idx:
            raise ValueError('No eligible servers to select')

        eps = self.current_epsilon(training_enabled)
        if training_enabled and len(elig_idx) > 1 and self.rng.random() < eps:
            q_e = Q[elig_idx]
            logits = (q_e - q_e.max()) * 3.5
            probs = np.exp(logits)
            probs /= probs.sum()
            action_idx = int(self.rng.choice(elig_idx, p=probs))
        else:
            action_idx = max(elig_idx, key=lambda i: (float(Q[i]), -i))

        sid = server_items[action_idx]['server_id']
        prev = self.last_server_tr.get(sid)
        if prev is not None and prev['next_state'] is None:
            prev['next_state'] = (X, g, mask, prior)
            prev['dt'] = max(0.05, now - prev['t'])

        tr = {
            'state': (X, g, mask, prior),
            'action': action_idx,
            'server_id': sid,
            'next_state': None,
            't': now,
            'dt': 2.0,
            'ideal_ref': works[action_idx]['ideal_ref'],
            'co_externality': 0.0,
            'reward': None,
        }
        self.last_server_tr[sid] = tr
        self.active_trs.setdefault(sid, {})[id(tr)] = tr
        self.steps += 1
        return sid, {'tr': tr, 'work': works[action_idx], 'score': float(Q[action_idx])}

    def observe_complete(self, server_id, ctx, service_seconds, success,
                         actual_input_tokens=None, actual_output_tokens=None,
                         predicted_output_tokens=None, category=None,
                         preemptions=0, learn=True):
        if success and predicted_output_tokens is not None and actual_output_tokens is not None:
            self.calibrator.observe(predicted_output_tokens, actual_output_tokens, category=category)

        if not ctx or 'tr' not in ctx:
            return None
        tr = ctx['tr']
        active_map = self.active_trs.get(server_id)
        if active_map is not None:
            active_map.pop(id(tr), None)

        if success:
            in_tok = actual_input_tokens if (isinstance(actual_input_tokens, (int, float)) and actual_input_tokens > 0) else 0.0
            out_tok = actual_output_tokens if (isinstance(actual_output_tokens, (int, float)) and actual_output_tokens > 0) else 0.0
            ideal = (in_tok / DEFAULT_PREFILL_TPS + out_tok / DEFAULT_DECODE_TPS) if (in_tok > 0 or out_tok > 0) else tr['ideal_ref']
            obs_ratio = max(0.20, min(1.25, ideal / max(float(service_seconds), 0.2)))
            prev_ratio = self.speed_ratios.get(server_id, 1.0)
            self.speed_ratios[server_id] = 0.45 * obs_ratio + 0.55 * prev_ratio

            excess_sec = max(0.0, float(service_seconds) - ideal)
            if active_map and excess_sec > 0.5:
                co_share = excess_sec / (len(active_map) + 1)
                for other in active_map.values():
                    other['co_externality'] += co_share
            total_excess = excess_sec + 0.55 * tr['co_externality']
            reward = -(total_excess / 10.0) - 1.8 * float(preemptions)
            reward = max(-8.0, min(0.0, reward))
        else:
            prev_ratio = self.speed_ratios.get(server_id, 1.0)
            self.speed_ratios[server_id] = max(0.20, 0.70 * prev_ratio)
            reward = -6.0

        if not learn:
            return reward

        tr['reward'] = reward
        self.replay.append(tr)
        max_p = max(self.priorities) if self.priorities else 1.0
        self.priorities.append(max_p)
        self.completions += 1

        if len(self.replay) >= self.batch_size and (self.completions % self.train_every == 0):
            self._train_step()
            if self.db is not None and (self.updates % self.save_every == 0):
                self.save()
        elif self.db is not None and (self.completions % self.save_every == 0):
            self.save()
        return reward

    def _train_step(self):
        n = len(self.replay)
        prios = np.array(self.priorities, dtype=np.float64)
        probs = (prios + 1e-4) ** 0.6
        probs /= probs.sum()
        idxs = self.rng.choice(n, size=self.batch_size, replace=False, p=probs)
        is_w = (n * probs[idxs]) ** (-0.4)
        is_w /= is_w.max()

        acc_grads = {k: np.zeros_like(v) for k, v in self.online.params.items()}

        for idx, iw in zip(idxs, is_w):
            tr = self.replay[int(idx)]
            X, g, _, prior = tr['state']
            a = tr['action']
            r = tr['reward']

            res_cur, cache = self.online.forward(X, g)
            q_pred = float(prior[a]) + float(res_cur[a])

            if tr['next_state'] is not None:
                Xn, gn, _, priorn = tr['next_state']
                if Xn.shape[0] > a:
                    res_nt, _ = self.target.forward(Xn, gn)
                    q_next_local = float(priorn[a]) + float(res_nt[a])
                    gamma_dt = self.gamma_local * math.exp(-0.12 * tr['dt'])
                    target = r + gamma_dt * max(-4.0, min(0.0, q_next_local))
                else:
                    target = r
            else:
                target = r

            td = q_pred - target
            delta = 1.5
            dL = (td if abs(td) <= delta else delta * (1.0 if td > 0 else -1.0)) * float(iw) / self.batch_size
            dL += 0.015 * float(res_cur[a]) / self.batch_size

            grads = self.online.backward_single(cache, a, dL)
            for k in acc_grads:
                acc_grads[k] += grads[k]
            self.priorities[int(idx)] = abs(td) + 0.05

        self.opt.step(self.online.params, acc_grads)
        self.target.copy_from(self.online, tau=0.08)
        self.updates += 1
