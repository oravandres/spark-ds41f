#!/usr/bin/env python3
"""How many full-length requests DeepSeek V4.1 Flash's KV pool holds at once, per shape.

usage: kv_capacity.py [--cluster-config FILE] [--model-config FILE] [--shape NAME]...
                      [--max-num-batched-tokens N] [--json]

vLLM's startup line "GPU KV cache size: N tokens, Maximum concurrency for L tokens per
request: Cx" is C x L, with C the requests at the per-request limit L that the pool holds.
Through spark-ds41f-1025 its vLLM charges every request the window caches' own peak: the
128-token window plus a whole batch for each of the two steps async scheduling keeps
unsettled. Those two batches are the whole pool's, not every request's. Per request the
pool holds:

- the compressed caches of the KV source layers (latent and indexer key): one block per
  ``--block-size`` tokens of context; their pages make one pool block;
- the window caches of every attention layer, the drafter's included, packed as many to a
  group as a pool block holds pages: per group, the blocks under the window plus the decode
  rows of both steps and the drafter's lookahead (three blocks);
- one block per ring group for the ratio-2 compressors' open states;

and once, for the one prompt being filled, its chunk in flight and its next chunk (each at
most the long-prefill threshold) on top of the window. "contexts" is the number of
requests at L the pool holds that way, one of them still prefilling; "every sequence" is
the longest context at which all ``max_num_seqs`` fit at once.

The layout follows vLLM's DS4.1 caches (``vllm/models/deepseek_v4_1``) and its
block-outermost packing (``_get_packed_kv_cache_groups``). ``reported`` is the figure the
startup line prints through spark-ds41f-1025; ``vllm_capacity`` the next candidate's, with vLLM
0491 (each request its window, the pool the two batches once) after 0492 (a window group
holding a drafter layer retains the drafter's extra token).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import recipe  # noqa: E402

WINDOW_BLOCK = 128  # CacheConfig.DEFAULT_DS41_SWA_BLOCK_SIZE
WINDOW_BYTES = 528  # a window token: the latent, its scales and RoPE part
LATENT_BYTES = 288  # a compressed state's latent
INDEX_BYTES = 68  # a compressed state's indexer key
RING_SLOT_BYTES = 4096  # a compressor slot: 512 FP32 values and 512 FP32 gates
STEPS_IN_FLIGHT = 2  # async scheduling: the step in flight and the one being scheduled


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(frozen=True)
class Geometry:
    block_size: int  # tokens per compressed-cache block (--block-size)
    window: int  # sliding-window tokens
    pool_block_bytes: int
    window_groups: int
    drafter_groups: int  # window groups holding a drafter layer
    ring_groups: int


@dataclass(frozen=True)
class StageGeometry:
    stage: int
    start_layer: int
    end_layer: int
    kv_source_layer_ids: tuple[int, ...]
    has_drafter: bool
    window_layers: int
    window_groups: int
    drafter_groups: int
    ring_groups: int
    pool_block_bytes: int


def pp_partition(
    num_hidden_layers: int,
    pp_size: int,
    partition_spec: str | None = None,
) -> list[int]:
    """Layers per PP stage, matching vLLM's ``get_pp_indices`` / ``get_default_pp_partition``."""
    if pp_size <= 1:
        return [num_hidden_layers]
    if partition_spec is not None and partition_spec.strip():
        try:
            partitions = [int(part.strip()) for part in partition_spec.split(",")]
        except ValueError as err:
            raise ValueError(f"Invalid VLLM_PP_LAYER_PARTITION: {partition_spec!r}") from err
        if len(partitions) != pp_size:
            raise ValueError(
                f"VLLM_PP_LAYER_PARTITION has {len(partitions)} stages, expected {pp_size}"
            )
        if sum(partitions) != num_hidden_layers:
            raise ValueError(
                f"VLLM_PP_LAYER_PARTITION sums to {sum(partitions)}, expected {num_hidden_layers}"
            )
        if any(p < 0 for p in partitions):
            raise ValueError(f"Negative layer count in VLLM_PP_LAYER_PARTITION: {partition_spec!r}")
        return partitions
    partitions = [num_hidden_layers // pp_size] * pp_size
    for i in range(2, num_hidden_layers % pp_size + 2):
        partitions[-i] += 1
    return partitions


def pp_layer_ranges(
    num_hidden_layers: int,
    pp_size: int,
    partition_spec: str | None = None,
) -> list[tuple[int, int]]:
    """``[(start_layer, end_layer), ...]`` for each PP stage."""
    ranges: list[tuple[int, int]] = []
    start = 0
    for count in pp_partition(num_hidden_layers, pp_size, partition_spec):
        end = start + count
        ranges.append((start, end))
        start = end
    return ranges


def ced_decoder_start(text: dict) -> int | None:
    """The first full-resolution KV source after the compressed encoder (vLLM's rule): its
    window caches and every later layer's keep no prefix-cache entries."""
    ratios = text["compress_ratios"]
    layers = text["num_hidden_layers"]
    for source in sorted(text["kv_source_layer_ids"]):
        if 0 < source < min(layers, len(ratios)) and ratios[source] == 1 and any(r > 1 for r in ratios[:source]):
            return source
    return None


def _global_groups(text: dict, block_size: int, drafts: int):
    """Build vLLM's global packed KV groups before per-stage PP projection."""
    ratios = text["compress_ratios"]
    sources = [s for s in text["kv_source_layer_ids"] if ratios[s]]
    indexed = set(text["index_source_layer_ids"])
    source_bytes = {
        s: block_size // ratios[s] * (LATENT_BYTES + INDEX_BYTES * (s in indexed))
        for s in sources
    }
    compressed = sum(source_bytes.values())
    window_page = WINDOW_BLOCK * WINDOW_BYTES
    ring_page = max(8, 1 << (drafts + 1).bit_length()) * RING_SLOT_BYTES
    ring_sources = [s for s in sources if ratios[s] == 2]
    pool_block = max(compressed, window_page, ring_page)
    layers = text["num_hidden_layers"]
    boundary = ced_decoder_start(text)
    drafter = text.get("n_mtp_layers") or text.get("num_nextn_predict_layers") or 3  # DSpark's
    if boundary is None:
        buckets = [
            [("layer", i) for i in range(layers)],
            [("drafter", i) for i in range(drafter)],
        ]
    else:
        buckets = [
            [("layer", i) for i in range(boundary)],
            [("layer", i) for i in range(boundary, layers)]
            + [("drafter", i) for i in range(drafter)],
        ]
    per_block = pool_block // window_page
    window_groups: list[list[tuple[str, int]]] = []
    for bucket in buckets:
        if not bucket:
            continue
        n = cdiv(len(bucket), per_block)
        # Packing deals a bucket's layers round-robin over its groups, the drafter's last.
        for g in range(n):
            window_groups.append(bucket[g::n])
    ring_groups: list[list[int]] = []
    if ring_sources:
        n_ring = cdiv(len(ring_sources), pool_block // ring_page)
        for g in range(n_ring):
            ring_groups.append(ring_sources[g::n_ring])
    return sources, source_bytes, window_page, ring_page, pool_block, window_groups, ring_groups


def geometry(text: dict, block_size: int, drafts: int) -> Geometry:
    """The cache groups vLLM packs for the model at ``--block-size`` and ``drafts``."""
    _, _, _, _, pool_block, window_groups, ring_groups = _global_groups(text, block_size, drafts)
    drafter_groups = sum(1 for grp in window_groups if any(kind == "drafter" for kind, _ in grp))
    return Geometry(
        block_size=block_size,
        window=text["sliding_window"],
        pool_block_bytes=pool_block,
        window_groups=len(window_groups),
        drafter_groups=drafter_groups,
        ring_groups=len(ring_groups),
    )


def stage_geometries(
    text: dict,
    block_size: int,
    drafts: int,
    pp_size: int = 1,
    partition_spec: str | None = None,
) -> list[StageGeometry]:
    """Project global KV cache groups onto each pipeline stage, matching vLLM's
    ``_project_kv_cache_groups_to_worker`` and per-worker block-stride sizing."""
    sources, source_bytes, window_page, ring_page, _, window_groups, ring_groups = _global_groups(
        text, block_size, drafts
    )
    layers = text["num_hidden_layers"]
    ranges = pp_layer_ranges(layers, pp_size, partition_spec)
    stages: list[StageGeometry] = []
    for pp_rank, (start, end) in enumerate(ranges):
        has_drafter = pp_rank == len(ranges) - 1
        stage_sources = tuple(s for s in sources if start <= s < end)
        stage_compressed = sum(source_bytes[s] for s in stage_sources)
        win_counts = [
            sum(
                1
                for kind, idx in grp
                if (kind == "layer" and start <= idx < end) or (kind == "drafter" and has_drafter)
            )
            for grp in window_groups
        ]
        stage_max_win = max((c * window_page for c in win_counts), default=0)
        stage_win_groups = sum(1 for c in win_counts if c > 0)
        stage_drafter_groups = (
            sum(1 for grp in window_groups if any(kind == "drafter" for kind, _ in grp))
            if has_drafter
            else 0
        )
        ring_counts = [
            sum(1 for s in grp if start <= s < end)
            for grp in ring_groups
        ]
        stage_max_ring = max((c * ring_page for c in ring_counts), default=0)
        stage_ring_groups = sum(1 for c in ring_counts if c > 0)
        stage_pool_block = max(stage_compressed, stage_max_win, stage_max_ring)
        stages.append(
            StageGeometry(
                stage=pp_rank,
                start_layer=start,
                end_layer=end,
                kv_source_layer_ids=stage_sources,
                has_drafter=has_drafter,
                window_layers=sum(win_counts),
                window_groups=stage_win_groups,
                drafter_groups=stage_drafter_groups,
                ring_groups=stage_ring_groups,
                pool_block_bytes=stage_pool_block,
            )
        )
    return stages


def capacity(
    geo: Geometry,
    sizing: dict,
    drafts: int,
    *,
    steps_in_flight: int = STEPS_IN_FLIGHT,
) -> dict:
    """The pool's figures at one shape's sizing."""
    length = int(sizing["max_model_len"])
    budget = int(sizing["max_num_batched_tokens"])
    seqs = int(sizing["max_num_seqs"])
    threshold = budget - seqs * (1 + drafts)  # recipe.values' long-prefill threshold
    blocks = int(sizing["kv_cache_memory_bytes"]) // geo.pool_block_bytes
    usable = blocks - 1  # vLLM's null block
    full = cdiv(length, geo.block_size)
    kept = geo.window - 1
    # What the startup line printed: every request at one request's own peak.
    peak = cdiv(min(kept + steps_in_flight * budget, length), WINDOW_BLOCK) + 1
    reported = blocks / (full + geo.window_groups * peak + geo.ring_groups)
    # A decoding request: the window, the drafter's retained token, in-flight steps' decode
    # rows and the lookahead. The prompt being filled: its in-flight chunks instead of the rows.
    decode_span = kept + 1 + steps_in_flight * (1 + drafts) + drafts
    resident_window = cdiv(min(decode_span, length), WINDOW_BLOCK) + 1
    resident = full + geo.window_groups * resident_window + geo.ring_groups
    prompt_span = kept + 1 + steps_in_flight * threshold + drafts
    transient = geo.window_groups * (cdiv(min(prompt_span, length), WINDOW_BLOCK) + 1 - resident_window)
    contexts = (usable - transient) / resident
    each = ((usable - transient) // seqs - (resident - full)) * geo.block_size
    # vLLM kv-capacity: each request its window ((n - 2) / block + 2 blocks for n tokens),
    # the pool all in-flight batches once, and never below the per-request-peak figure.
    window_shares = (geo.window_groups * ((kept + drafts - 2) / WINDOW_BLOCK + 2)
                     + geo.drafter_groups / WINDOW_BLOCK)
    shared = geo.window_groups * steps_in_flight * budget / WINDOW_BLOCK
    vllm_capacity = max(reported, (blocks - shared) / (full + window_shares + geo.ring_groups))
    return {
        "max_model_len": length,
        "max_num_batched_tokens": budget,
        "max_num_seqs": seqs,
        "pool_blocks": blocks,
        "reported_tokens": int(reported * length),
        "reported_contexts": round(reported, 4),
        "resident_blocks": resident,
        "prompt_blocks_in_flight": transient,
        "contexts": round(contexts, 4),
        "full_contexts": int(contexts),
        "every_sequence_tokens": min(length, each),
        "vllm_capacity_tokens": int(vllm_capacity * length),
        "vllm_capacity_contexts": round(vllm_capacity, 4),
    }


def shapes(cluster: dict, names: list[str], budget: int | None) -> dict[str, dict]:
    """Each named shape's sizing (all shapes when none are named)."""
    out = {}
    for name in names or list(cluster["shapes"]):
        sizing = dict(recipe.shape_entry(cluster, name)["sizing"])
        if budget is not None:
            sizing["max_num_batched_tokens"] = budget
        out[name] = sizing
    return out


def block_size(cluster: dict) -> int:
    args = cluster["serve_args"]
    return int(args[args.index("--block-size") + 1])


def report(cluster: dict, text: dict, names: list[str], budget: int | None = None) -> dict[str, dict]:
    drafts = int(cluster["drafts"])
    bs = block_size(cluster)
    global_geo = geometry(text, bs, drafts)
    out: dict[str, dict] = {}
    for name, sizing in shapes(cluster, names, budget).items():
        entry = recipe.shape_entry(cluster, name)
        pp_size = int(entry.get("pipeline_parallel_size", 1))
        if pp_size <= 1:
            out[name] = {
                **capacity(global_geo, sizing, drafts),
                "pool_block_bytes": global_geo.pool_block_bytes,
                "window_groups": global_geo.window_groups,
                "ring_groups": global_geo.ring_groups,
            }
            continue
        partition_spec = (entry.get("environment") or {}).get("VLLM_PP_LAYER_PARTITION")
        stages = stage_geometries(
            text, bs, drafts, pp_size=pp_size, partition_spec=partition_spec
        )
        kv_bytes = int(sizing["kv_cache_memory_bytes"])
        active_stages = [s for s in stages if s.pool_block_bytes > 0]
        if not active_stages:
            raise ValueError(f"PP shape {name!r} has no stage with KV cache layers")
        # vLLM shrinks every worker's block pool to min(num_blocks) across ranks;
        # with uniform per-rank KV memory, the widest projected block limits capacity.
        limiting = max(active_stages, key=lambda s: s.pool_block_bytes)
        effective_geo = Geometry(
            block_size=global_geo.block_size,
            window=global_geo.window,
            pool_block_bytes=limiting.pool_block_bytes,
            window_groups=global_geo.window_groups,
            drafter_groups=global_geo.drafter_groups,
            ring_groups=global_geo.ring_groups,
        )
        # vLLM's max_concurrent_batches = pp_size + async_scheduling_depth - 1.
        steps = pp_size + STEPS_IN_FLIGHT - 1
        row = {
            **capacity(effective_geo, sizing, drafts, steps_in_flight=steps),
            "pool_block_bytes": effective_geo.pool_block_bytes,
            "window_groups": effective_geo.window_groups,
            "ring_groups": effective_geo.ring_groups,
            "pipeline_parallel_size": pp_size,
            "limiting_stage": limiting.stage,
            "stages": [
                {
                    "stage": s.stage,
                    "start_layer": s.start_layer,
                    "end_layer": s.end_layer,
                    "kv_source_layer_ids": list(s.kv_source_layer_ids),
                    "has_drafter": s.has_drafter,
                    "window_layers": s.window_layers,
                    "window_groups": s.window_groups,
                    "drafter_groups": s.drafter_groups,
                    "ring_groups": s.ring_groups,
                    "pool_block_bytes": s.pool_block_bytes,
                    "pool_blocks": kv_bytes // s.pool_block_bytes if s.pool_block_bytes else 1,
                }
                for s in stages
            ],
        }
        out[name] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cluster-config", default=str(ROOT / "config/cluster.json"),
                    help="a recipe (config/cluster.json or an experiment's)")
    ap.add_argument("--model-config", default=str(ROOT / "state/config.json"))
    ap.add_argument("--shape", action="append", default=[], help="repeatable; default: every shape")
    ap.add_argument("--max-num-batched-tokens", type=int, help="override every shape's prefill budget")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    cluster = json.loads(Path(args.cluster_config).read_text())
    if not recipe.is_recipe(cluster):
        raise SystemExit(f"{args.cluster_config} is not a recipe (no shapes)")
    model = json.loads(Path(args.model_config).read_text())
    rows = report(cluster, model.get("text_config", model), args.shape, args.max_num_batched_tokens)
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0
    for name, row in rows.items():
        print(f"{name}: {row['max_model_len']:,} tokens, budget {row['max_num_batched_tokens']:,}, "
              f"{row['pool_blocks']:,} blocks of {row['pool_block_bytes']:,} bytes")
        if row.get("stages"):
            parts = []
            for s in row["stages"]:
                span = (
                    f"{s['start_layer']}..{s['end_layer'] - 1}"
                    if s["end_layer"] > s["start_layer"]
                    else "empty"
                )
                suffix = "+MTP" if s["has_drafter"] else ""
                parts.append(f"s{s['stage']}[{span}{suffix}]: {s['pool_blocks']:,}x{s['pool_block_bytes']:,}B")
            print(f"  PP={row['pipeline_parallel_size']} (limiting stage {row['limiting_stage']}): {', '.join(parts)}")
        print(f"  holds {row['full_contexts']} full contexts at once ({row['contexts']:.2f}); "
              f"all {row['max_num_seqs']} sequences up to {row['every_sequence_tokens']:,} tokens each")
        print(f"  a request at the limit: {row['resident_blocks']:,} blocks; the prompt being filled: "
              f"{row['prompt_blocks_in_flight']:,} more")
        print(f"  the startup line through spark-ds41f-1025: {row['reported_tokens']:,} tokens "
              f"({row['reported_contexts']:.2f}x); the next candidate's (vLLM 0491, 0492): "
              f"{row['vllm_capacity_tokens']:,} ({row['vllm_capacity_contexts']:.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
