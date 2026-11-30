"""Per-request work estimates and continuous-batching interference physics."""
import math
import time


DEFAULT_PREFILL_TPS = 2100.0
DEFAULT_DECODE_TPS = 90.0
DEFAULT_KV_CAPACITY_TOKENS = 11000.0


def _valid_rate(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def estimate_seconds(input_tokens, output_tokens, performance):
    in_rate = performance.get('ewma_input_tokens_per_second') or performance.get('uncached_input_tokens_per_second')
    out_rate = performance.get('ewma_output_tokens_per_second') or performance.get('output_tokens_per_second')
    if not _valid_rate(in_rate) or not _valid_rate(out_rate):
        return None
    return input_tokens / in_rate + output_tokens / out_rate


def snapshot(work, now=None):
    elapsed = max(0, (time.monotonic() if now is None else now) - work['start'])
    total = work['estimated_service_seconds']
    return {'input_tokens': work['input_tokens'], 'predicted_output_tokens': work['predicted_output_tokens'],
            'elapsed_seconds': elapsed, 'estimated_service_seconds': total,
            'estimated_remaining_seconds': max(0, total - elapsed) if total is not None else None,
            'overdue': elapsed > total if total is not None else None}


def estimate_server_workload(input_tokens, pred_output, performance, active_works, now=None,
                             speed_ratio=1.0, kv_polled=0.0, engine_waiting=0.0,
                             kv_capacity_tokens=DEFAULT_KV_CAPACITY_TOKENS, max_num_seqs=4):
    """Estimate remaining work, continuous-batching slowdown, co-runner interference, and KV risk."""
    now = time.monotonic() if now is None else now
    performance = performance or {}

    in_rate = (performance.get('ewma_input_tokens_per_second')
               or performance.get('uncached_input_tokens_per_second')
               or performance.get('input_tokens_per_second'))
    out_rate = (performance.get('ewma_output_tokens_per_second')
                or performance.get('output_tokens_per_second'))

    in_tps = float(in_rate) if _valid_rate(in_rate) else DEFAULT_PREFILL_TPS
    raw_out_tps = float(out_rate) if _valid_rate(out_rate) else DEFAULT_DECODE_TPS
    clamped_ratio = max(0.20, min(1.30, float(speed_ratio)))
    in_tps = max(150.0, in_tps)
    eff_out_tps = max(10.0, min(raw_out_tps, DEFAULT_DECODE_TPS * 1.15 * clamped_ratio))

    rem_prefill_toks = 0.0
    rem_decode_toks = 0.0
    rem_times = []
    heavy_count = 0
    short_count = 0
    active_kv_est = 0.0

    for w in active_works:
        elapsed = max(0.0, now - w['start'])
        w_in = float(w['input_tokens'])
        w_out = float(w['predicted_output_tokens'])
        est_prefill_s = w_in / in_tps
        if elapsed < est_prefill_s:
            rp = w_in * (1.0 - elapsed / max(est_prefill_s, 1e-6))
            rd = w_out
        else:
            rp = 0.0
            rd = max(0.0, w_out - (elapsed - est_prefill_s) * eff_out_tps * 0.72)
        rt = rp / in_tps + rd / eff_out_tps
        rem_prefill_toks += rp
        rem_decode_toks += rd
        rem_times.append(rt)
        active_kv_est += w_in + max(0.0, w_out - rd)
        if w_out >= 900 or w_in >= 2200:
            heavy_count += 1
        elif w_out <= 320 and w_in <= 600:
            short_count += 1

    inflight = len(active_works)
    est_internal_wait = 0.0
    if inflight >= max_num_seqs and rem_times:
        sorted_rt = sorted(rem_times)
        est_internal_wait = sorted_rt[min(inflight - max_num_seqs, len(sorted_rt) - 1)]
    elif engine_waiting > 0:
        est_internal_wait = (min(rem_times) if rem_times else 2.0) * float(engine_waiting) * 0.6

    eff_batch = min(max_num_seqs, inflight + 1)
    batch_slowdown = 1.0 + 0.22 * (eff_batch - 1) + 0.06 * ((eff_batch - 1) ** 2)
    kv_cap = max(1000.0, float(kv_capacity_tokens))
    est_kv_after = max(float(kv_polled), active_kv_est / kv_cap) + (input_tokens + 0.55 * pred_output) / kv_cap
    kv_penalty = 1.0 + 1.6 * (max(0.0, min(1.0, est_kv_after) - 0.55) ** 2)
    kv_overflow_risk = max(0.0, est_kv_after - 0.76) ** 2 * 5.0

    own_prefill = input_tokens / in_tps
    own_decode = pred_output / (eff_out_tps / (batch_slowdown * kv_penalty))
    ideal_ref = input_tokens / DEFAULT_PREFILL_TPS + pred_output / DEFAULT_DECODE_TPS
    existing_prefill_stall = (rem_prefill_toks / in_tps) * 0.8
    est_completion = est_internal_wait + own_prefill + own_decode + existing_prefill_stall
    est_excess = max(0.0, est_completion - ideal_ref)
    extra_delay_to_others = (
        sum(min(rt, own_decode) * 0.26 for rt in rem_times[:max_num_seqs])
        + own_prefill * 0.65 * min(max_num_seqs, inflight)
        + kv_overflow_risk * 8.0 * min(max_num_seqs, inflight)
    )

    return {
        'in_tps': in_tps,
        'out_tps': eff_out_tps,
        'rem_prefill_toks': rem_prefill_toks,
        'rem_decode_toks': rem_decode_toks,
        'sum_rem_time': sum(rem_times),
        'max_rem_time': max(rem_times) if rem_times else 0.0,
        'min_rem_time': min(rem_times) if rem_times else 0.0,
        'heavy_count': heavy_count,
        'short_count': short_count,
        'est_kv_after': est_kv_after,
        'kv_overflow_risk': kv_overflow_risk,
        'ideal_ref': ideal_ref,
        'est_completion': est_completion,
        'est_excess': est_excess,
        'extra_delay_to_others': extra_delay_to_others,
    }
