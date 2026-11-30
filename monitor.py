"""Validate vLLM router configuration and collect server metrics."""
import json
from pathlib import Path
from vllm_monitor import collect_all, collect_one

VALID_POLICIES = ('rl_attn', 'linucb', 'round_robin', 'shortest_predicted', 'least_inflight')
VALID_QUEUE_STRATEGIES = ('fifo', 'rl_smart')


def read_config(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    servers = config['servers']
    if not servers or len({s['id'] for s in servers}) != len(servers):
        raise ValueError('servers must have unique IDs')
    for server in servers:
        if server.get('max_inflight', 1) < 1:
            raise ValueError('max_inflight must be positive')
    for name in ('poll_seconds', 'max_metric_age_seconds', 'request_timeout_seconds'):
        if config[name] <= 0:
            raise ValueError(f'{name} must be positive')
    if config.get('queue_max_size', 100) < 1 or config.get('queue_wait_seconds', 60) <= 0:
        raise ValueError('queue capacity and wait time must be positive')
    if config.get('policy', 'rl_attn') not in VALID_POLICIES:
        raise ValueError(f'policy must be one of {", ".join(VALID_POLICIES)}')
    if config.get('queue_strategy', 'fifo') not in VALID_QUEUE_STRATEGIES:
        raise ValueError(f'queue_strategy must be one of {", ".join(VALID_QUEUE_STRATEGIES)}')
    if not isinstance(config.get('training_enabled', True), bool) or config.get('bandit_alpha', 0.7) < 0:
        raise ValueError('invalid training_enabled or bandit_alpha')
    kv_thresh = config.get('kv_admission_threshold', 0.88)
    if not isinstance(kv_thresh, (int, float)) or isinstance(kv_thresh, bool) or not (0.3 <= kv_thresh <= 1.5):
        raise ValueError('kv_admission_threshold must be between 0.3 and 1.5')
    return config
