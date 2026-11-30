"""Unit and integration tests for Factored Cross-Server Attention RL, EWMA tracker, and smart dispatcher."""
import asyncio
import json
import sqlite3
import tempfile
import time
import unittest
from contextlib import asynccontextmanager, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
from fastapi.testclient import TestClient

import vllm_balancer
from apply_policy import apply
from dispatcher import Dispatcher
from monitor import read_config
from vllm_bandit import LinUCB, features as legacy_features
from vllm_monitor import ThroughputTracker
from vllm_rl import FactoredAttentionQNet, FactoredAttentionRL, OnlineTokenCalibrator, RL_FEATURE_DIM, RL_GLOBAL_DIM


HOST_OK = {'cpu_pct': 15.0, 'memory_pct': 30.0, 'gpus': [{'utilization_pct': 20.0, 'memory_used_mib': 8000.0, 'memory_total_mib': 24576.0}]}
HOST_BUSY = {'cpu_pct': 85.0, 'memory_pct': 60.0, 'gpus': [{'utilization_pct': 95.0, 'memory_used_mib': 21000.0, 'memory_total_mib': 24576.0}]}


class RLNetworkTests(unittest.TestCase):
    def test_backprop_matches_finite_differences(self):
        net = FactoredAttentionQNet(seed=7)
        rng = np.random.default_rng(123)
        X = rng.normal(0.0, 0.8, size=(3, RL_FEATURE_DIM))
        g = rng.normal(0.0, 0.5, size=(RL_GLOBAL_DIM,))
        action_idx = 1

        out, cache = net.forward(X, g)
        grads = net.backward_single(cache, action_idx, 1.0)

        eps = 1e-6
        for name, param in net.params.items():
            # Spot-check up to 6 entries per parameter tensor
            flat_indices = rng.choice(param.size, size=min(6, param.size), replace=False)
            for idx in flat_indices:
                multi = np.unravel_index(int(idx), param.shape)
                orig = param[multi]
                param[multi] = orig + eps
                o_plus, _ = net.forward(X, g)
                param[multi] = orig - eps
                o_minus, _ = net.forward(X, g)
                param[multi] = orig
                num_grad = (o_plus[action_idx] - o_minus[action_idx]) / (2 * eps)
                self.assertAlmostEqual(float(grads[name][multi]), float(num_grad), places=5,
                                       msg=f'Gradient mismatch on {name}{multi}')

    def test_permutation_equivariance(self):
        net = FactoredAttentionQNet(seed=11)
        rng = np.random.default_rng(99)
        X = rng.normal(0.0, 1.0, size=(3, RL_FEATURE_DIM))
        g = rng.normal(0.0, 1.0, size=(RL_GLOBAL_DIM,))
        q_orig, _ = net.forward(X, g)
        perm = [2, 0, 1]
        q_perm, _ = net.forward(X[perm], g)
        np.testing.assert_allclose(q_perm, q_orig[perm], atol=1e-10)

    def test_inference_latency_is_sub_5ms(self):
        agent = FactoredAttentionRL(seed=42)
        items = [{
            'server_id': sid,
            'snapshot': {'metrics': HOST_OK, 'vllm': {'num_requests_running': i, 'num_requests_waiting': 0, 'kv_cache_usage_perc': 0.1 * i}},
            'active_works': [],
            'performance': {'ewma_input_tokens_per_second': 2100.0, 'ewma_output_tokens_per_second': 90.0},
            'max_inflight': 4,
            'eligible': True,
        } for i, sid in enumerate(('ai', 'ai1', 'ai2'))]
        t0 = time.perf_counter()
        for _ in range(50):
            agent.evaluate_cluster(items, 512, 600, 2, time.monotonic())
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
        self.assertLess(avg_ms, 5.0)

    def test_sqlite_persistence_and_policy_deployment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_db = root / 'src.sqlite3'
            dst_db = root / 'dst.sqlite3'
            bkp_db = root / 'bkp.sqlite3'

            rl = FactoredAttentionRL(str(src_db), batch_size=4, train_every=1, save_every=1, seed=42)
            now = time.monotonic()
            items = [{
                'server_id': sid,
                'snapshot': {'metrics': HOST_OK, 'vllm': {'num_requests_running': 0, 'num_requests_waiting': 0, 'kv_cache_usage_perc': 0.1}},
                'active_works': [],
                'performance': {'ewma_input_tokens_per_second': 2000.0, 'ewma_output_tokens_per_second': 90.0},
                'max_inflight': 4,
                'eligible': True,
            } for sid in ('ai', 'ai1', 'ai2')]
            for step in range(6):
                sid, ctx = rl.select_server(items, 200, 300, 1, now=now + step)
                rl.observe_complete(sid, ctx, 4.5, True, actual_input_tokens=200, actual_output_tokens=280)
            updates_before = rl.updates
            w1_before = rl.online.params['W1'].copy()
            rl.close()

            reloaded = FactoredAttentionRL(str(src_db), seed=99)
            self.assertEqual(reloaded.updates, updates_before)
            np.testing.assert_allclose(reloaded.online.params['W1'], w1_before)
            reloaded.close()

            # Also verify apply_policy carries rl_models into target DB
            src_b = LinUCB(str(src_db))
            dst_b = LinUCB(str(dst_db))
            x = legacy_features(HOST_OK, 100, 200, 0)
            dst_b.update('ai', x, 2.0, True, 100, 'code', 200, 180)
            for sid in ('ai', 'ai1', 'ai2'):
                src_b.update(sid, x, 2.0, True, 100, 'code', 200, 180)
            src_b.db.close()
            dst_b.db.close()

            res = apply(src_db, dst_db, bkp_db, 'rl_run_1')
            self.assertEqual(res['rl_models'], 1)
            with closing(sqlite3.connect(dst_db)) as conn:
                self.assertEqual(conn.execute('SELECT COUNT(*) FROM rl_models').fetchone()[0], 1)


class ThroughputAndDispatcherTests(unittest.TestCase):
    def test_throughput_tracker_delta_ewma_and_restart_reset(self):
        tracker = ThroughputTracker(alpha=0.5)
        r1 = tracker.update('ai', {
            'request_prefill_kv_computed_tokens_sum': 1000.0, 'request_prefill_time_seconds_sum': 0.5,
            'request_generation_tokens_sum': 200.0, 'request_decode_time_seconds_sum': 2.0,
        })
        self.assertIsNone(r1['delta_output_tokens_per_second'])
        r2 = tracker.update('ai', {
            'request_prefill_kv_computed_tokens_sum': 2000.0, 'request_prefill_time_seconds_sum': 1.0,
            'request_generation_tokens_sum': 250.0, 'request_decode_time_seconds_sum': 3.0,
        })
        self.assertAlmostEqual(r2['delta_input_tokens_per_second'], 2000.0)
        self.assertAlmostEqual(r2['delta_output_tokens_per_second'], 50.0)
        self.assertAlmostEqual(r2['ewma_output_tokens_per_second'], 50.0)
        # Simulate vLLM restart (counters drop back to 0)
        r3 = tracker.update('ai', {
            'request_prefill_kv_computed_tokens_sum': 0.0, 'request_prefill_time_seconds_sum': 0.0,
            'request_generation_tokens_sum': 0.0, 'request_decode_time_seconds_sum': 0.0,
        })
        self.assertIsNone(r3['ewma_output_tokens_per_second'])

    def test_rl_dispatcher_avoids_slow_and_kv_congested_server(self):
        async def check():
            with tempfile.TemporaryDirectory() as tmp:
                db = str(Path(tmp) / 'rl.sqlite3')
                bandit = LinUCB(db)
                rl = FactoredAttentionRL(db)
                rl.speed_ratios['ai'] = 0.35
                rl.speed_ratios['ai1'] = 1.0
                now_w = time.time()
                now_m = time.monotonic()
                servers = [{'id': 'ai', 'max_inflight': 4}, {'id': 'ai1', 'max_inflight': 4}]
                state = SimpleNamespace(
                    lock=asyncio.Lock(), bandit=bandit, rl=rl, rl_contexts={},
                    config={'backend': 'vllm', 'servers': servers, 'policy': 'rl_attn',
                            'queue_strategy': 'rl_smart', 'max_metric_age_seconds': 10,
                            'training_enabled': False},
                    active={'ai': 1, 'ai1': 0},
                    active_work={
                        'ai': {'w1': {'start': now_m - 1.0, 'input_tokens': 4000, 'predicted_output_tokens': 2000, 'estimated_service_seconds': 30.0}},
                        'ai1': {},
                    },
                    status={
                        'ai': {'healthy': True, 'checked_at': now_w, 'metrics': HOST_BUSY,
                               'vllm': {'num_requests_running': 2, 'num_requests_waiting': 1, 'kv_cache_usage_perc': 0.85},
                               'vllm_performance': {'ewma_input_tokens_per_second': 900.0, 'ewma_output_tokens_per_second': 32.0}},
                        'ai1': {'healthy': True, 'checked_at': now_w, 'metrics': HOST_OK,
                                'vllm': {'num_requests_running': 0, 'num_requests_waiting': 0, 'kv_cache_usage_perc': 0.05},
                                'vllm_performance': {'ewma_input_tokens_per_second': 2200.0, 'ewma_output_tokens_per_second': 92.0}},
                    },
                )
                disp = Dispatcher(state)
                srv, _, _, wid = await disp.reserve(300, 200)
                self.assertEqual(srv['id'], 'ai1')
                self.assertIn(wid, state.rl_contexts)
                rl.close()
                bandit.db.close()
        asyncio.run(check())

    def test_smart_queue_lets_short_bypass_heavy_when_congested(self):
        async def check():
            with tempfile.TemporaryDirectory() as tmp:
                db = str(Path(tmp) / 'smart.sqlite3')
                bandit = LinUCB(db)
                rl = FactoredAttentionRL(db)
                now_w = time.time()
                servers = [{'id': 'ai', 'max_inflight': 1}]
                state = SimpleNamespace(
                    lock=asyncio.Lock(), bandit=bandit, rl=rl, rl_contexts={},
                    config={'backend': 'vllm', 'servers': servers, 'policy': 'rl_attn',
                            'queue_strategy': 'rl_smart', 'kv_admission_guard': False,
                            'max_metric_age_seconds': 10, 'queue_wait_seconds': 5, 'training_enabled': False},
                    active={'ai': 1}, active_work={'ai': {}},
                    status={'ai': {'healthy': True, 'checked_at': now_w, 'metrics': HOST_OK,
                                   'vllm': {'num_requests_running': 1, 'num_requests_waiting': 0, 'kv_cache_usage_perc': 0.2},
                                   'vllm_performance': {'ewma_input_tokens_per_second': 2100.0, 'ewma_output_tokens_per_second': 90.0}}},
                )
                disp = Dispatcher(state)
                heavy = asyncio.create_task(disp.reserve(4000, 3000))
                await asyncio.sleep(0.02)
                short = asyncio.create_task(disp.reserve(100, 60))
                await asyncio.sleep(0.02)
                # Free one slot -> rl_smart should dispatch short ahead of heavy to prevent HoL blocking
                async with disp.condition:
                    state.active['ai'] = 0
                    disp.condition.notify_all()
                srv_short, _, _, _ = await short
                self.assertEqual(srv_short['id'], 'ai')
                self.assertFalse(heavy.done())
                # Free slot again -> heavy dispatches cleanly (no starvation)
                async with disp.condition:
                    state.active['ai'] = 0
                    disp.condition.notify_all()
                srv_heavy, _, _, _ = await heavy
                self.assertEqual(srv_heavy['id'], 'ai')
                rl.close()
                bandit.db.close()
        asyncio.run(check())

    def test_config_validation_accepts_rl_attn_and_rl_smart(self):
        cfg = read_config('config.vllm.example.json')
        self.assertEqual(cfg['policy'], 'rl_attn')
        self.assertEqual(cfg['queue_strategy'], 'rl_smart')

    def test_vllm_balancer_end_to_end_with_rl_attn(self):
        class Estimator:
            def predict(self, rows): return [120]
        class Classifier:
            classes_ = np.array(['qa'])
            def predict_proba(self, rows): return np.array([[1.0]])

        with tempfile.TemporaryDirectory() as tmp:
            config = {
                'backend': 'vllm', 'model': 'qwen3-8b',
                'predictor_path': 'p', 'category_model_path': 'c',
                'state_db': str(Path(tmp) / 'live.sqlite3'),
                'policy': 'rl_attn', 'queue_strategy': 'rl_smart',
                'servers': [
                    {'id': 'ai', 'vllm_url': 'http://s0', 'max_inflight': 4},
                    {'id': 'ai1', 'vllm_url': 'http://s1', 'max_inflight': 4},
                ],
                'poll_seconds': 60, 'max_metric_age_seconds': 10, 'request_timeout_seconds': 10,
            }
            bundle = {'estimator': Estimator(), 'metadata': {'categories': ['qa']}}
            classifier = {'estimator': Classifier(), 'categories': ['qa'], 'max_chars': 1000}

            async def collect(*args):
                now = time.time()
                return [
                    {'server_id': 'ai', 'healthy': True, 'checked_at': now, 'metrics': HOST_BUSY,
                     'vllm': {'num_requests_running': 3, 'num_requests_waiting': 1, 'kv_cache_usage_perc': 0.8},
                     'vllm_performance': {'ewma_input_tokens_per_second': 1000.0, 'ewma_output_tokens_per_second': 40.0}},
                    {'server_id': 'ai1', 'healthy': True, 'checked_at': now, 'metrics': HOST_OK,
                     'vllm': {'num_requests_running': 0, 'num_requests_waiting': 0, 'kv_cache_usage_perc': 0.05},
                     'vllm_performance': {'ewma_input_tokens_per_second': 2200.0, 'ewma_output_tokens_per_second': 92.0}},
                ]

            async def post(url, **kwargs):
                data = {'count': 24, 'max_model_len': 16384} if url.endswith('/tokenize') else {'usage': {'prompt_tokens': 24, 'completion_tokens': 80}}
                return httpx.Response(200, json=data, request=httpx.Request('POST', url))

            with patch.object(vllm_balancer, 'read_config', return_value=config), \
                 patch.object(vllm_balancer.joblib, 'load', side_effect=[bundle, classifier]), \
                 patch.object(vllm_balancer, 'collect_all', collect):
                with TestClient(vllm_balancer.app) as client:
                    with patch.object(vllm_balancer.app.state.client, 'post', side_effect=post):
                        resp = client.post('/chat', json={'messages': [{'role': 'user', 'content': 'hello'}]})
                    self.assertEqual(resp.status_code, 200)
                    # Should select clean fast server ai1 over congested ai
                    self.assertEqual(resp.json()['server_id'], 'ai1')
                    st = client.get('/status').json()
                    self.assertEqual(st['policy'], 'rl_attn')
                    self.assertEqual(st['queue_strategy'], 'rl_smart')
                    self.assertEqual(st['rl']['completions'], 1)

    def test_online_token_calibrator_corrects_bias_and_shrinks_noise(self):
        cal = OnlineTokenCalibrator(alpha=0.25, dead_zone=0.10)
        # Unbiased observations should stay at 1.0 due to dead-zone shrinkage
        for _ in range(10):
            cal.observe(500, 510, category='qa')
        self.assertEqual(cal.calibrate(500, category='qa'), 500)
        # Systematic 0.5x over-prediction (actual is 2x predicted) should calibrate upward
        for _ in range(15):
            cal.observe(400, 800, category='code')
        calibrated = cal.calibrate(400, category='code')
        self.assertGreater(calibrated, 580)
        # Round-trip serialization
        cal2 = OnlineTokenCalibrator()
        cal2.load_serialized(cal.serialize())
        self.assertEqual(cal2.calibrate(400, category='code'), calibrated)

    def test_single_leader_cache_prevents_thundering_herd_under_concurrency(self):
        async def check():
            with tempfile.TemporaryDirectory() as tmp:
                db = str(Path(tmp) / 'herd.sqlite3')
                bandit = LinUCB(db)
                rl = FactoredAttentionRL(db)
                now_w = time.time()
                servers = [{'id': 'ai', 'max_inflight': 2}, {'id': 'ai1', 'max_inflight': 2}]
                state = SimpleNamespace(
                    lock=asyncio.Lock(), bandit=bandit, rl=rl, rl_contexts={},
                    config={'backend': 'vllm', 'servers': servers, 'policy': 'rl_attn',
                            'queue_strategy': 'rl_smart', 'kv_admission_guard': False,
                            'max_metric_age_seconds': 10, 'queue_wait_seconds': 5, 'training_enabled': False},
                    active={'ai': 0, 'ai1': 0}, active_work={'ai': {}, 'ai1': {}},
                    status={
                        sid: {'healthy': True, 'checked_at': now_w, 'metrics': HOST_OK,
                              'vllm': {'num_requests_running': 0, 'num_requests_waiting': 0, 'kv_cache_usage_perc': 0.1},
                              'vllm_performance': {'ewma_input_tokens_per_second': 2100.0, 'ewma_output_tokens_per_second': 90.0}}
                        for sid in ('ai', 'ai1')
                    },
                )
                disp = Dispatcher(state)

                async def run_req(idx, inp, pred, dur):
                    srv, _, q_sec, wid = await disp.reserve(inp, pred, category='short' if pred < 300 else 'long')
                    sid = srv['id']
                    try:
                        await asyncio.sleep(dur)
                    finally:
                        async with disp.condition:
                            state.active[sid] -= 1
                            state.active_work[sid].pop(wid, None)
                            disp.condition.notify_all()
                    return pred, q_sec

                # Launch 16 concurrent mixed requests (heavy first, then short)
                specs = [(3000, 2500, 0.08)] * 6 + [(120, 100, 0.01)] * 10
                tasks = [asyncio.create_task(run_req(i, inp, pred, dur)) for i, (inp, pred, dur) in enumerate(specs)]
                results = await asyncio.gather(*tasks)
                self.assertEqual(len(results), 16)
                # Without single-leader caching, 16 waiters waking per event would cause > 80+ evaluations
                self.assertLess(disp.smart_eval_count, 35)
                rl.close()
                bandit.db.close()
        asyncio.run(check())


if __name__ == '__main__':
    unittest.main()
