"""Decode the first region representative's two 48-bit hardware timestamps."""
import math
import operator


def window_metrics(raw, count, clock_hz=None):
    words = [operator.index(word) for word in raw]
    if len(words) != 6 or any(word < 0 or word > 0xffff for word in words):
        raise ValueError("expected six unsigned 16-bit timestamp words")
    if count < 1:
        raise ValueError("empty batch")
    start, end = (sum(words[j+i] << (16*i) for i in range(3)) for j in (0, 3))
    # A batch lasts less than half a counter period. Reject reversed endpoints.
    cycles = (end - start) % (1 << 48)
    if not 0 < cycles < 1 << 47:
        raise ValueError("invalid device window")
    result = dict(completed=count, start_tsc=start, end_tsc=end, cycles=cycles,
                  requests_per_million_cycles=count*1e6/cycles)
    if clock_hz is not None:
        if not math.isfinite(clock_hz) or clock_hz <= 0:
            raise ValueError("invalid measured device clock frequency")
        result.update(clock_hz=clock_hz, requests_per_second=count*clock_hz/cycles)
    return result
