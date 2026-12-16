"""The KV pool's capacity: vLLM's startup figures reproduced from the recipe and the model's
geometry, and what the pool holds once the batches in flight are charged once."""

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import kv_capacity  # noqa: E402

RECIPE = json.loads((ROOT / "config/cluster.json").read_text())
RECIPE_1107 = json.loads((ROOT / "releases/spark-ds41f-1107/cluster.json").read_text())
MODEL = json.loads((ROOT / "state/config.json").read_text())["text_config"]


def row(shape: str, base_recipe: dict = RECIPE_1107, **sizing) -> dict:
    cluster = copy.deepcopy(base_recipe)
    cluster["shapes"][shape].setdefault("sizing", {}).update(sizing)
    return kv_capacity.report(cluster, MODEL, [shape])[shape]


class GeometryTest(unittest.TestCase):
    def test_groups_as_vllm_packs_them(self):
        geo = kv_capacity.geometry(MODEL, block_size=256, drafts=5)
        # Layers 2, 8, 14 (ratio 2) and 20 (ratio 1): latents and indexer keys.
        self.assertEqual(geo.pool_block_bytes, 3 * 128 * (288 + 68) + 256 * (288 + 68))
        self.assertEqual(geo.pool_block_bytes, 227_840)
        # 40 target and 3 drafter window caches, three to a block: 20 before the CED
        # decoder (7 groups), 23 from it (8 groups); the boot log's 17 groups.
        self.assertEqual(kv_capacity.ced_decoder_start(MODEL), 20)
        self.assertEqual(geo.window_groups, 15)
        # The drafter's three windows land in three of the decoder's eight groups.
        self.assertEqual(geo.drafter_groups, 3)
        self.assertEqual(geo.ring_groups, 1)


class ReportedTest(unittest.TestCase):
    """The startup line's figures, as the boots logged them."""

    def test_ring(self):
        self.assertEqual(row("tp4-ring", max_num_batched_tokens=8192)["reported_tokens"], 8_580_566)
        self.assertEqual(row("tp4-ring", max_num_batched_tokens=16384)["reported_tokens"], 6_512_700)

    def test_triangle(self):
        # spark-ds41f-1025 at the recipe's 8,192; spark-ds41f-1022 at 4,096.
        self.assertEqual(row("tp3-triangle", max_num_batched_tokens=8192)["reported_tokens"], 4_009_281)
        self.assertEqual(row("tp3-triangle", max_num_batched_tokens=4096)["reported_tokens"], 4_765_898)
        self.assertEqual(row("tp3-triangle-4k")["reported_tokens"], 1_348_708)

    def test_r6v_half_million_context(self):
        # r6v's TP3 recipe: 3.5 GiB at 524,288 tokens and 4,096 batched tokens.
        reported = row("tp3-triangle", max_model_len=524_288, kv_cache_memory_bytes=3_758_096_384,
                       max_num_batched_tokens=4096)
        self.assertEqual(reported["reported_tokens"], 2_845_543)


class CapacityTest(unittest.TestCase):
    def test_ring_holds_eleven_at_either_budget(self):
        for budget, transient, each in ((8192, 1890, 749_568), (16384, 3810, 718_848)):
            with self.subTest(budget=budget):
                ring = row("tp4-ring", max_num_batched_tokens=budget)
                self.assertEqual(ring["pool_blocks"], 49_483)
                # 4,096 compressed blocks, three per window group, one ring block.
                self.assertEqual(ring["resident_blocks"], 4096 + 15 * 3 + 1)
                self.assertEqual(ring["prompt_blocks_in_flight"], transient)
                self.assertEqual(ring["full_contexts"], 11)
                self.assertGreater(ring["contexts"], ring["reported_contexts"] + 2.8)
                self.assertEqual(ring["every_sequence_tokens"], each)

    def test_triangle(self):
        for budget, each in ((8192, 666_880), (6144, 682_240), (4096, 697_600)):
            with self.subTest(budget=budget):
                triangle = row("tp3-triangle", max_num_batched_tokens=budget)
                self.assertEqual(triangle["full_contexts"], 5)
                self.assertEqual(triangle["every_sequence_tokens"], each)
        small = row("tp3-triangle-4k")
        self.assertEqual(small["full_contexts"], 8)
        self.assertEqual(small["every_sequence_tokens"], 262_144)

    def test_vllm_kv_capacity_figure(self):
        # vLLM 0491 after 0492: the window per request, both batches once, and the
        # drafter's groups one more token (the next candidate's startup line, computed
        # with vLLM's grouping and capacity code on 0492 + 0500-0503 + 0491).
        self.assertAlmostEqual(row("tp4-ring", max_num_batched_tokens=8192)["vllm_capacity_contexts"], 11.48, 2)
        self.assertAlmostEqual(row("tp4-ring", max_num_batched_tokens=16384)["vllm_capacity_contexts"], 11.02, 2)
        self.assertEqual(row("tp4-ring", max_num_batched_tokens=16384)["vllm_capacity_tokens"], 11_554_122)
        self.assertEqual(row("tp3-triangle", max_num_batched_tokens=8192)["vllm_capacity_tokens"], 5_366_846)
        self.assertEqual(row("tp3-triangle", max_num_batched_tokens=4096)["vllm_capacity_tokens"], 5_609_861)

    def test_budget_override(self):
        rows_1107 = kv_capacity.report(RECIPE_1107, MODEL, ["tp4-ring"], budget=16384)
        self.assertEqual(rows_1107["tp4-ring"]["reported_tokens"], 6_512_700)
        # Promoted 1120 tp4-ring: 16.50 GiB KV pool and 32 concurrent streams.
        ring_1120 = row("tp4-ring", RECIPE)
        self.assertEqual(ring_1120["pool_blocks"], 77_759)
        self.assertEqual(ring_1120["reported_tokens"], 10_234_243)
        self.assertEqual(ring_1120["full_contexts"], 17)
        self.assertEqual(ring_1120["every_sequence_tokens"], 579_840)
        self.assertEqual(ring_1120["vllm_capacity_tokens"], 18_711_942)
        self.assertAlmostEqual(ring_1120["vllm_capacity_contexts"], 17.85, 2)
        rows_1120 = kv_capacity.report(RECIPE, MODEL, ["tp4-ring"], budget=16384)
        self.assertEqual(rows_1120["tp4-ring"]["reported_tokens"], 10_234_243)


class PipelineParallelCapacityTest(unittest.TestCase):
    """Per-stage PP KV projection, limiting-stage selection, and TP-only invariance."""

    def test_pp2_projection_matches_live_vllm_startup_figure(self):
        # 2026-11-20 pp2-tp2-ring boot at 16.5 GiB KV (layers 0..19 | 20..39 + 3 drafter):
        # each stage projects global groups onto its own layers -> 202,752 B/block,
        # 87,381 blocks, 3 steps in flight -> 20,661,635 tokens (19.70x).
        pp_16g = row("pp2-tp2-ring", RECIPE, kv_cache_memory_bytes=17_716_740_096)
        self.assertEqual(pp_16g["pipeline_parallel_size"], 2)
        self.assertEqual(pp_16g["pool_block_bytes"], 202_752)
        self.assertEqual(pp_16g["pool_blocks"], 87_381)
        self.assertEqual(pp_16g["vllm_capacity_tokens"], 20_661_635)
        self.assertAlmostEqual(pp_16g["vllm_capacity_contexts"], 19.70, 2)
        self.assertEqual(len(pp_16g["stages"]), 2)
        s0, s1 = pp_16g["stages"]
        self.assertEqual((s0["start_layer"], s0["end_layer"]), (0, 20))
        self.assertEqual(s0["kv_source_layer_ids"], [2, 8, 14])
        self.assertFalse(s0["has_drafter"])
        self.assertEqual(s0["ring_groups"], 1)
        self.assertEqual((s1["start_layer"], s1["end_layer"]), (20, 40))
        self.assertEqual(s1["kv_source_layer_ids"], [20])
        self.assertTrue(s1["has_drafter"])
        self.assertEqual(s1["drafter_groups"], 3)
        self.assertEqual(s1["ring_groups"], 0)

    def test_pp2_custom_partition_picks_limiting_stage(self):
        # Putting all four compressed sources [2, 8, 14, 20] on stage 0 (24,16)
        # makes stage 0's 227,840 B compressed group wider than stage 1's 202,752 B
        # window groups; stage 0 must limit cluster blocks without overstating admission.
        cluster = copy.deepcopy(RECIPE)
        cluster["shapes"]["pp2-tp2-ring"].setdefault("environment", {})[
            "VLLM_PP_LAYER_PARTITION"
        ] = "24,16"
        res = kv_capacity.report(cluster, MODEL, ["pp2-tp2-ring"])["pp2-tp2-ring"]
        self.assertEqual(res["limiting_stage"], 0)
        self.assertEqual(res["pool_block_bytes"], 227_840)
        self.assertEqual(res["stages"][0]["pool_block_bytes"], 227_840)
        self.assertEqual(res["stages"][1]["pool_block_bytes"], 202_752)
        self.assertEqual(res["pool_blocks"], res["stages"][0]["pool_blocks"])
        self.assertLess(res["pool_blocks"], res["stages"][1]["pool_blocks"])

    def test_pp3_default_partition_places_remainder_before_last_stage(self):
        # 40 layers across PP=3 -> vLLM get_default_pp_partition gives [13, 14, 13].
        self.assertEqual(kv_capacity.pp_partition(40, 3), [13, 14, 13])
        self.assertEqual(
            kv_capacity.pp_layer_ranges(40, 3), [(0, 13), (13, 27), (27, 40)]
        )
        stages = kv_capacity.stage_geometries(MODEL, block_size=256, drafts=5, pp_size=3)
        self.assertEqual(len(stages), 3)
        self.assertEqual([s.has_drafter for s in stages], [False, False, True])
        self.assertEqual(stages[0].kv_source_layer_ids, (2, 8))
        self.assertEqual(stages[1].kv_source_layer_ids, (14, 20))
        self.assertEqual(stages[2].kv_source_layer_ids, ())
        # Stage 1 holds both layer 14 (45,568 B) and layer 20 (91,136 B) = 136,704 B,
        # while stage 2 holds 13 target + 3 drafter = 16 layers across 8 groups (2 each = 135,168 B).
        self.assertEqual(stages[1].pool_block_bytes, 136_704)
        self.assertEqual(stages[2].pool_block_bytes, 135_168)

    def test_tp_only_shapes_unchanged(self):
        tp4 = kv_capacity.report(RECIPE, MODEL, ["tp4-ring"])["tp4-ring"]
        self.assertNotIn("stages", tp4)
        self.assertEqual(tp4["pool_block_bytes"], 227_840)
        self.assertEqual(tp4["pool_blocks"], 77_759)
        self.assertEqual(tp4["vllm_capacity_tokens"], 18_711_942)


if __name__ == "__main__":
    unittest.main()
