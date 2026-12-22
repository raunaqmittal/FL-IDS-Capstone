# coding: utf-8
"""
Black-box + White-box integration tests for all new FL-IDS components.
Run: venv/Scripts/python.exe -m pytest tests/test_new_implementations.py -v
"""
import numpy as np
import pytest
from unittest.mock import MagicMock
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays, FitRes, Status, Code

from src.components.server.aggregator import (
    clip_to_median_norm, compute_layer_wise_cosine_similarity,
    compute_mad_scores, extract_final_layer, update_ema,
)
from src.components.server.triage_aggregator import triage_scores
from src.components.server.baselines import (
    _geometric_median, GeoMedianBaseline, LayerwiseCosineKrumBaseline,
)
from src.components.server.hra_aggregator import HRABaseline
from src.components.client.attacker import min_max_attack, min_sum_attack, lie_attack


# ─── Shared fixtures ───────────────────────────────────────────────────────────

def _make_params(K=5, seed=0):
    rng = np.random.default_rng(seed)
    return [
        [rng.standard_normal((10, 3)).astype(np.float32),
         rng.standard_normal((10,)).astype(np.float32)]
        for _ in range(K)
    ]


def _flower_results(param_list):
    results = []
    for i, p in enumerate(param_list):
        proxy = MagicMock()
        proxy.cid = str(i)
        fit_res = FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=ndarrays_to_parameters(p),
            num_examples=100,
            metrics={},
        )
        results.append((proxy, fit_res))
    return results


def _norm(param):
    return float(np.linalg.norm(np.concatenate([a.flatten() for a in param])))


# ─── 1. clip_to_median_norm ────────────────────────────────────────────────────

class TestClipToMedianNorm:

    def test_amplified_client_capped(self):
        params = _make_params(K=5)
        params[0] = [a * 100.0 for a in params[0]]
        orig_norms = [_norm(p) for p in params]
        clipped = clip_to_median_norm(params)
        new_norms = [_norm(p) for p in clipped]
        median_n = float(np.median(orig_norms))
        assert new_norms[0] <= median_n * 1.01, \
            f"Attacker norm {new_norms[0]:.4f} > median {median_n:.4f}"

    def test_no_client_exceeds_median_after_clip(self):
        # FLAME design: clips ALL above-median clients, not just attacker.
        params = _make_params(K=5)
        params[0] = [a * 100.0 for a in params[0]]
        orig_norms = [_norm(p) for p in params]
        clipped = clip_to_median_norm(params)
        new_norms = [_norm(p) for p in clipped]
        median_n = float(np.median(orig_norms))
        assert all(n <= median_n * 1.01 for n in new_norms)

    def test_returns_same_count(self):
        params = _make_params(K=5)
        assert len(clip_to_median_norm(params)) == 5

    def test_empty_list_safe(self):
        assert clip_to_median_norm([]) == []

    def test_single_client_safe(self):
        params = _make_params(K=1)
        assert len(clip_to_median_norm(params)) == 1

    def test_shapes_preserved(self):
        params = _make_params(K=5)
        params[0] = [a * 100.0 for a in params[0]]
        clipped = clip_to_median_norm(params)
        for i in range(5):
            for j in range(len(params[i])):
                assert clipped[i][j].shape == params[i][j].shape

    def test_below_median_client_unchanged(self):
        params = _make_params(K=4, seed=99)
        params[3] = [a * 0.001 for a in params[3]]  # very small norm
        clipped = clip_to_median_norm(params)
        norms = [_norm(p) for p in params]
        smallest_idx = int(np.argmin(norms))
        # Below-median client should be the exact same object (not re-allocated)
        assert clipped[smallest_idx] is params[smallest_idx]

    def test_output_finite(self):
        params = _make_params(K=5)
        params[0] = [a * 100.0 for a in params[0]]
        clipped = clip_to_median_norm(params)
        for p in clipped:
            for a in p:
                assert np.all(np.isfinite(a))


# ─── 2. _geometric_median ──────────────────────────────────────────────────────

class TestGeometricMedian:

    def test_shape(self):
        pts = np.array([[0, 0], [1, 0], [0, 1], [10, 10]], dtype=float)
        gm = _geometric_median(pts)
        assert gm.shape == (2,)

    def test_not_pulled_to_outlier(self):
        pts = np.array([[0, 0], [1, 0], [0, 1], [10, 10]], dtype=float)
        gm = _geometric_median(pts)
        assert float(np.linalg.norm(gm - np.array([10, 10]))) > 5.0

    def test_identical_points(self):
        pts = np.ones((8, 5)) * 7.0
        gm = _geometric_median(pts)
        assert np.allclose(gm, 7.0, atol=1e-3)

    def test_single_point(self):
        pt = np.array([[3.0, 4.0]])
        gm = _geometric_median(pt)
        assert np.allclose(gm, [3.0, 4.0])

    def test_converges_on_random_data(self):
        pts = np.random.randn(20, 50)
        gm = _geometric_median(pts)
        assert np.all(np.isfinite(gm))

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="at least 1 point"):
            _geometric_median(np.empty((0, 4)))


# ─── 3. GeoMedianBaseline ──────────────────────────────────────────────────────

class TestGeoMedianBaseline:

    def setup_method(self):
        self.params5 = _make_params(K=5)
        self.init_p = ndarrays_to_parameters(self.params5[0])
        self.strat = GeoMedianBaseline(self.init_p)

    def test_correct_layer_count(self):
        agg, _ = self.strat.aggregate_fit(1, _flower_results(self.params5), [])
        assert len(parameters_to_ndarrays(agg)) == len(self.params5[0])

    def test_weight_shape_preserved(self):
        agg, _ = self.strat.aggregate_fit(1, _flower_results(self.params5), [])
        assert parameters_to_ndarrays(agg)[0].shape == self.params5[0][0].shape

    def test_bias_shape_preserved(self):
        agg, _ = self.strat.aggregate_fit(1, _flower_results(self.params5), [])
        assert parameters_to_ndarrays(agg)[1].shape == self.params5[0][1].shape

    def test_agg_values_finite(self):
        agg, _ = self.strat.aggregate_fit(1, _flower_results(self.params5), [])
        assert all(np.all(np.isfinite(a)) for a in parameters_to_ndarrays(agg))

    def test_empty_returns_none(self):
        assert self.strat.aggregate_fit(1, [], []) == (None, {})


# ─── 4. LayerwiseCosineKrumBaseline ───────────────────────────────────────────

class TestLayerwiseCosineKrum:

    def setup_method(self):
        self.params5 = _make_params(K=5)
        self.init_p = ndarrays_to_parameters(self.params5[0])

    def test_correct_layer_count(self):
        lck = LayerwiseCosineKrumBaseline(self.init_p, num_byzantine=1)
        agg, _ = lck.aggregate_fit(1, _flower_results(self.params5), [])
        assert len(parameters_to_ndarrays(agg)) == len(self.params5[0])

    def test_shapes_preserved(self):
        lck = LayerwiseCosineKrumBaseline(self.init_p, num_byzantine=1)
        agg, _ = lck.aggregate_fit(1, _flower_results(self.params5), [])
        arr = parameters_to_ndarrays(agg)
        assert arr[0].shape == self.params5[0][0].shape

    def test_empty_returns_none(self):
        lck = LayerwiseCosineKrumBaseline(self.init_p, num_byzantine=1)
        assert lck.aggregate_fit(1, [], []) == (None, {})

    def test_extreme_byzantine_floors_to_1(self):
        lck = LayerwiseCosineKrumBaseline(self.init_p, num_byzantine=1000)
        agg, _ = lck.aggregate_fit(1, _flower_results(self.params5[:2]), [])
        assert agg is not None
        assert all(np.all(np.isfinite(a)) for a in parameters_to_ndarrays(agg))

    def test_agg_values_finite(self):
        lck = LayerwiseCosineKrumBaseline(self.init_p, num_byzantine=1)
        agg, _ = lck.aggregate_fit(1, _flower_results(self.params5), [])
        assert all(np.all(np.isfinite(a)) for a in parameters_to_ndarrays(agg))


# ─── 5. HRABaseline ───────────────────────────────────────────────────────────

class TestHRABaseline:

    def setup_method(self):
        self.params5 = _make_params(K=5)
        self.init_p = ndarrays_to_parameters(self.params5[0])

    def test_correct_layer_count(self):
        hra = HRABaseline(self.init_p)
        agg, _ = hra.aggregate_fit(1, _flower_results(self.params5), [])
        assert len(parameters_to_ndarrays(agg)) == len(self.params5[0])

    def test_metrics_contain_trust_bounds(self):
        hra = HRABaseline(self.init_p)
        _, m = hra.aggregate_fit(1, _flower_results(self.params5), [])
        assert "min_trust" in m and "max_trust" in m

    def test_agg_values_finite(self):
        hra = HRABaseline(self.init_p)
        agg, _ = hra.aggregate_fit(1, _flower_results(self.params5), [])
        assert all(np.all(np.isfinite(a)) for a in parameters_to_ndarrays(agg))

    def test_empty_returns_none(self):
        hra = HRABaseline(self.init_p)
        assert hra.aggregate_fit(1, [], []) == (None, {})

    def test_reputation_tracked_across_rounds(self):
        hra = HRABaseline(self.init_p)
        for r in range(1, 5):
            hra.aggregate_fit(r, _flower_results(self.params5), [])
        assert len(hra.reputation) == 5

    def test_all_zero_phis_fallback_uniform(self):
        # Force all phis=0 by setting thresholds above possible delta range
        hra = HRABaseline(self.init_p)
        hra.t_low = 2.0
        hra.t_high = 3.0
        agg, _ = hra.aggregate_fit(1, _flower_results(self.params5), [])
        assert agg is not None
        assert all(np.all(np.isfinite(a)) for a in parameters_to_ndarrays(agg))


# ─── 6. min_max_attack ────────────────────────────────────────────────────────

def _colluders(n=6, seed=0):
    """Honest updates of n colluding attackers: small noise around a common model."""
    rng = np.random.default_rng(seed)
    base = [rng.standard_normal((10, 3)).astype(np.float32), rng.standard_normal((10,)).astype(np.float32)]
    return [[a + 0.1 * rng.standard_normal(a.shape).astype(np.float32) for a in base] for _ in range(n)]


def _flat(p):
    return np.concatenate([a.flatten() for a in p])


def _global(ups, step=0.3):
    """The global model the colluders started from: their average model minus a common training step."""
    return [np.mean([u[i] for u in ups], axis=0) - step for i in range(len(ups[0]))]


class TestMinMaxAttack:

    def test_shapes_preserved(self):
        ups = _colluders()
        result = min_max_attack(ups, _global(ups))
        assert [r.shape for r in result] == [a.shape for a in ups[0]]

    def test_pushes_against_the_average_update(self):
        # The honest attackers' average update points one way; the poisoned update must go less far
        # that way than the average does, or backwards.
        ups = _colluders()
        g = _flat(_global(ups))
        mean_update = np.mean([_flat(u) for u in ups], axis=0) - g
        poisoned_update = _flat(min_max_attack(ups, _global(ups))) - g
        along = poisoned_update @ mean_update / np.linalg.norm(mean_update)
        assert along < np.linalg.norm(mean_update) - 1e-3
        # ...and it changes nothing sideways: it is the average update, scaled
        assert np.allclose(poisoned_update, along * mean_update / np.linalg.norm(mean_update), atol=1e-5)

    def test_stays_within_benign_spread(self):
        # Min-Max rule: distance to any benign update <= largest benign-to-benign distance.
        ups = _colluders()
        flat = np.stack([_flat(u) for u in ups])
        limit = max(np.linalg.norm(a - b) for a in flat for b in flat)
        poisoned = _flat(min_max_attack(ups, _global(ups)))
        assert max(np.linalg.norm(poisoned - f) for f in flat) <= limit * 1.01

    def test_uses_all_the_room_the_rule_allows(self):
        ups = _colluders()
        flat = np.stack([_flat(u) for u in ups])
        limit = max(np.linalg.norm(a - b) for a in flat for b in flat)
        poisoned = _flat(min_max_attack(ups, _global(ups)))
        assert max(np.linalg.norm(poisoned - f) for f in flat) >= limit * 0.99

    def test_identical_updates_return_the_mean(self):
        same = [[np.ones((3, 3), dtype=np.float32)]] * 3
        assert np.allclose(min_max_attack(same, [np.zeros((3, 3), dtype=np.float32)])[0], 1.0)


# ─── 7. min_sum_attack ────────────────────────────────────────────────────────

class TestMinSumAttack:

    def test_shapes_preserved(self):
        ups = _colluders()
        assert [r.shape for r in min_sum_attack(ups, _global(ups))] == [a.shape for a in ups[0]]

    def test_stays_within_benign_sum_of_distances(self):
        ups = _colluders()
        flat = np.stack([_flat(u) for u in ups])
        limit = max(sum(np.sum((a - b) ** 2) for b in flat) for a in flat)
        poisoned = _flat(min_sum_attack(ups, _global(ups)))
        assert sum(np.sum((poisoned - f) ** 2) for f in flat) <= limit * 1.01

    def test_weaker_than_min_max(self):
        ups = _colluders()
        mean = np.mean([_flat(u) for u in ups], axis=0)
        d_sum = np.linalg.norm(_flat(min_sum_attack(ups, _global(ups))) - mean)
        d_max = np.linalg.norm(_flat(min_max_attack(ups, _global(ups))) - mean)
        assert 1e-3 < d_sum <= d_max


# ─── 8. lie_attack ────────────────────────────────────────────────────────────

class TestLieAttack:

    def setup_method(self):
        self.p_all = [
            [np.zeros((10, 3), dtype=np.float32), np.zeros((10,), dtype=np.float32)],
            [np.full((10, 3), 0.5, dtype=np.float32), np.full((10,), 0.5, dtype=np.float32)],
            [np.ones((10, 3), dtype=np.float32), np.ones((10,), dtype=np.float32)],
        ]

    def test_returns_list(self):
        assert isinstance(lie_attack(self.p_all, z_clip=2.0), list)

    def test_correct_layer_count(self):
        result = lie_attack(self.p_all, z_clip=2.0)
        assert len(result) == len(self.p_all[0])

    def test_shapes_preserved(self):
        result = lie_attack(self.p_all, z_clip=2.0)
        for i, r in enumerate(result):
            assert r.shape == self.p_all[0][i].shape

    def test_finite_values(self):
        result = lie_attack(self.p_all, z_clip=2.0)
        assert all(np.all(np.isfinite(a)) for a in result)

    def test_shifts_beyond_mean(self):
        result = lie_attack(self.p_all, z_clip=2.0)
        mean_layer = np.mean([p[0] for p in self.p_all], axis=0)
        assert not np.allclose(result[0], mean_layer)

    def test_z_zero_equals_mean(self):
        result = lie_attack(self.p_all, z_clip=0.0)
        mean_layer = np.mean([p[0] for p in self.p_all], axis=0)
        assert np.allclose(result[0], mean_layer, atol=1e-5)


# ─── 9. SVD hybrid formula ────────────────────────────────────────────────────

class TestTriageStage2:

    def _layers(self, n_bad):
        rng = np.random.default_rng(1)
        base = rng.standard_normal(60)
        good = [base + 0.3 * rng.standard_normal(60) for _ in range(20 - n_bad)]
        bad = [-base + 0.3 * rng.standard_normal(60) for _ in range(n_bad)]
        return np.stack(good + bad)

    @pytest.mark.parametrize("n_bad", [2, 3, 6])
    def test_suspicious_clients_never_gain_score(self, n_bad):
        layers = self._layers(n_bad)
        mad = compute_mad_scores(compute_layer_wise_cosine_similarity(layers))
        scores, suspicious = triage_scores(layers, mad, soft_threshold=-2.0, penalty=2.0)

        assert set(range(20 - n_bad, 20)) <= set(suspicious)
        assert np.all(scores <= mad + 1e-9)
        assert np.all(np.isfinite(scores))
        assert scores[20 - n_bad:].max() < scores[:20 - n_bad].min()

    def test_benign_scores_unchanged(self):
        layers = self._layers(3)
        mad = compute_mad_scores(compute_layer_wise_cosine_similarity(layers))
        scores, suspicious = triage_scores(layers, mad, soft_threshold=-2.0, penalty=2.0)
        keep = np.setdiff1d(np.arange(20), suspicious)
        assert np.array_equal(scores[keep], mad[keep])

    def test_single_suspicious_client_keeps_stage1_score(self):
        layers = self._layers(1)
        mad = np.array([0.5] * 19 + [-50.0])
        scores, _ = triage_scores(layers, mad, soft_threshold=-2.0, penalty=2.0)
        assert np.array_equal(scores, mad)


class TestSharedPieces:

    def test_update_ema_floors_bad_scores(self):
        rep = {}
        out = update_ema(rep, ["a", "b"], np.array([1.0, -500.0]), momentum=0.5, initial=0.0, floor=-3.0)
        assert np.allclose(out, [0.5, -1.5])
        assert rep == {"a": 0.5, "b": -1.5}

    def test_fedavg_uniform_ignores_client_size(self):
        from src.components.server.baselines import FedAvgBaseline
        small = [np.zeros(4, dtype=np.float32)]
        big = [np.ones(4, dtype=np.float32)]
        results = _flower_results([small, big])
        results[1][1].num_examples = 900
        init = ndarrays_to_parameters(small)

        weighted, _ = FedAvgBaseline(init).aggregate_fit(1, results, [])
        uniform, _ = FedAvgBaseline(init, uniform=True).aggregate_fit(1, results, [])
        assert np.allclose(parameters_to_ndarrays(weighted)[0], 0.9)
        assert np.allclose(parameters_to_ndarrays(uniform)[0], 0.5)

    def test_colluding_attack_replaces_only_attackers(self):
        from src.pipelines.training_pipeline import apply_colluding_attack
        ups = _colluders(5)
        raw = [(cid, u, 100, {}) for cid, u in enumerate(ups)]
        cfg = {"attack_type": "lie", "attack_start_round": 3, "lie_z_clip": 2.0}

        before = apply_colluding_attack(raw, {0, 1, 2}, server_round=2, attack_cfg=cfg)
        assert all(np.array_equal(_flat(b[1]), _flat(u)) for b, u in zip(before, ups))

        after = apply_colluding_attack(raw, {0, 1, 2}, server_round=3, attack_cfg=cfg)
        assert np.array_equal(_flat(after[3][1]), _flat(ups[3]))
        assert not np.allclose(_flat(after[0][1]), _flat(ups[0]))
        assert np.array_equal(_flat(after[0][1]), _flat(after[2][1]))


# ─── 10. Integration pipeline ─────────────────────────────────────────────────

class TestIntegrationPipeline:

    def test_clip_then_score_pipeline(self):
        params = _make_params(K=6)
        params[0] = [a * 50.0 for a in params[0]]
        clipped = clip_to_median_norm(params)
        layers = np.stack([extract_final_layer(p) for p in clipped])
        sim = compute_layer_wise_cosine_similarity(layers)
        mad = compute_mad_scores(sim)
        assert len(mad) == 6
        assert np.all(np.isfinite(mad))

    def test_attacker_norm_capped_after_clip(self):
        params = _make_params(K=6)
        params[0] = [a * 50.0 for a in params[0]]
        orig_norms = [_norm(p) for p in params]
        orig_median = float(np.median(orig_norms))
        clipped = clip_to_median_norm(params)
        new_norms = [_norm(p) for p in clipped]
        # Attacker (index 0) must be capped to the PRE-clip cohort median norm.
        assert new_norms[0] <= orig_median * 1.01, \
            f"Attacker norm {new_norms[0]:.4f} > pre-clip median {orig_median:.4f}"


    def test_hra_three_round_run(self):
        params = _make_params(K=5)
        init_p = ndarrays_to_parameters(params[0])
        hra = HRABaseline(init_p)
        for r in range(1, 4):
            agg, metrics = hra.aggregate_fit(r, _flower_results(params), [])
            assert agg is not None
            assert "min_trust" in metrics
            assert all(np.all(np.isfinite(a)) for a in parameters_to_ndarrays(agg))

    def test_geomed_with_one_attacker(self):
        params = _make_params(K=5)
        params[0] = [a * 50.0 for a in params[0]]
        init_p = ndarrays_to_parameters(params[0])
        strat = GeoMedianBaseline(init_p)
        agg, _ = strat.aggregate_fit(1, _flower_results(params), [])
        assert agg is not None
        for a in parameters_to_ndarrays(agg):
            assert np.all(np.isfinite(a))
