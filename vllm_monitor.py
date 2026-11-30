"""Read per-instance vLLM metrics and track both cumulative and recent delta/EWMA throughput."""
import asyncio
import math
import os
import re
import time

import httpx

NAMES = ('vllm:num_requests_running', 'vllm:num_requests_waiting',
         'vllm:kv_cache_usage_perc', 'vllm:prompt_tokens_total',
         'vllm:generation_tokens_total', 'vllm:request_prefill_kv_computed_tokens_sum',
         'vllm:request_prefill_time_seconds_sum', 'vllm:request_generation_tokens_sum',
         'vllm:request_decode_time_seconds_sum', 'vllm:request_queue_time_seconds_sum',
         'vllm:request_queue_time_seconds_count')


def parse_metrics(text):
    values = {}
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        match = re.match(r'^([^\s{]+)(?:\{[^}]*\})?\s+([^\s]+)', line)
        if not match or match.group(1) not in NAMES:
            continue
        value = float(match.group(2))
        if not math.isfinite(value) or value < 0:
            raise ValueError('invalid vLLM metric')
        values[match.group(1)] = values.get(match.group(1), 0) + value
    if any(name not in values for name in NAMES[:3]):
        raise ValueError('missing required vLLM metrics')
    return {name.removeprefix('vllm:'): value for name, value in values.items()}


class ThroughputTracker:
    """Computes interval delta and EWMA throughput from consecutive cumulative vLLM counters."""

    def __init__(self, alpha=0.50):
        self.alpha = alpha
        self._prev = {}
        self._ewma = {}

    def update(self, server_id, engine):
        cur = (
            engine.get('request_prefill_kv_computed_tokens_sum'),
            engine.get('request_prefill_time_seconds_sum'),
            engine.get('request_generation_tokens_sum'),
            engine.get('request_decode_time_seconds_sum'),
        )
        prev = self._prev.get(server_id)
        self._prev[server_id] = cur

        delta_in, delta_out = None, None
        if prev is not None:
            pt0, ps0, dt0, ds0 = prev
            pt1, ps1, dt1, ds1 = cur
            if all(v is not None for v in (pt0, ps0, pt1, ps1)):
                d_pt, d_ps = pt1 - pt0, ps1 - ps0
                if d_pt >= 32 and d_ps > 0.01:
                    delta_in = d_pt / d_ps
                elif d_pt < 0 or d_ps < 0:
                    # Counter reset after vLLM restart
                    self._ewma.pop((server_id, 'in'), None)
            if all(v is not None for v in (dt0, ds0, dt1, ds1)):
                d_dt, d_ds = dt1 - dt0, ds1 - ds0
                if d_dt >= 8 and d_ds > 0.05:
                    delta_out = d_dt / d_ds
                elif d_dt < 0 or d_ds < 0:
                    self._ewma.pop((server_id, 'out'), None)

        if delta_in is not None:
            old = self._ewma.get((server_id, 'in'))
            self._ewma[(server_id, 'in')] = delta_in if old is None else (self.alpha * delta_in + (1.0 - self.alpha) * old)
        if delta_out is not None:
            old = self._ewma.get((server_id, 'out'))
            self._ewma[(server_id, 'out')] = delta_out if old is None else (self.alpha * delta_out + (1.0 - self.alpha) * old)

        return {
            'delta_input_tokens_per_second': delta_in,
            'delta_output_tokens_per_second': delta_out,
            'ewma_input_tokens_per_second': self._ewma.get((server_id, 'in')),
            'ewma_output_tokens_per_second': self._ewma.get((server_id, 'out')),
        }


async def collect_one(client, server, config, tracker=None):
    result = {'server_id': server['id'], 'healthy': False, 'checked_at': time.time()}
    try:
        token = os.environ.get(config.get('metrics_token_env', ''), '')
        headers = {'Authorization': 'Bearer ' + token} if token else {}
        host, models, metrics = await asyncio.gather(
            client.get(server['metrics_url'], headers=headers),
            client.get(server['vllm_url'].rstrip('/') + '/v1/models'),
            client.get(server['vllm_url'].rstrip('/') + '/metrics'))
        for response in (host, models, metrics):
            response.raise_for_status()
        if config['model'] not in [m.get('id') for m in models.json().get('data', [])]:
            raise ValueError('expected model not served')
        machine = host.json()
        if not machine.get('gpus'):
            raise ValueError('GPU metrics unavailable')

        def valid_percent(value):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 100

        if not all(valid_percent(machine.get(key)) for key in ('cpu_pct', 'memory_pct')):
            raise ValueError('invalid CPU or memory metrics')
        for gpu in machine['gpus']:
            used, total = gpu.get('memory_used_mib'), gpu.get('memory_total_mib')
            if (not valid_percent(gpu.get('utilization_pct'))
                    or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in (used, total))
                    or not 0 <= used <= total or total <= 0):
                raise ValueError('invalid GPU metrics')
        engine = parse_metrics(metrics.text)
        if engine['kv_cache_usage_perc'] > 1:
            raise ValueError('invalid KV cache fraction')

        def ratio(numerator, denominator, minimum=0):
            n, d = engine.get(numerator), engine.get(denominator)
            return n / d if n is not None and n >= minimum and d is not None and d > 0 else None

        perf = {
            'uncached_input_tokens_per_second': ratio('request_prefill_kv_computed_tokens_sum', 'request_prefill_time_seconds_sum', 32),
            'input_tokens_per_second': ratio('request_prefill_kv_computed_tokens_sum', 'request_prefill_time_seconds_sum', 32),
            'output_tokens_per_second': ratio('request_generation_tokens_sum', 'request_decode_time_seconds_sum'),
            'mean_engine_queue_seconds': ratio('request_queue_time_seconds_sum', 'request_queue_time_seconds_count'),
            'source': 'cumulative completed-request histogram + interval delta/EWMA',
        }
        if tracker is not None:
            perf.update(tracker.update(server['id'], engine))
        result.update(healthy=True, metrics=machine, vllm=engine, vllm_performance=perf)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    result['checked_at'] = time.time()
    return result


async def collect_all(client, config, tracker=None):
    return await asyncio.gather(*(collect_one(client, s, config, tracker=tracker) for s in config['servers']))
