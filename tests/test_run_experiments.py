import run_experiments as rx


def test_every_strategy_key_is_known_to_the_training_pipeline(initial_params):
    from src.pipelines.training_pipeline import _build_strategy
    for key in rx.ALL_STRATEGIES:
        assert _build_strategy(key, initial_params) is not None


def test_sanity_suite_is_one_clean_run_plus_one_run_per_attack():
    jobs = rx.build_jobs("sanity", seeds=[42])
    assert [j["strategy"] for j in jobs] == ["fedavg_uniform"] * (1 + len(rx.ATTACKS))
    assert jobs[0]["suffix"] == "_fedavg_uniform_clean_s42"
    assert jobs[1]["suffix"] == "_fedavg_uniform_label_flip_30pct_s42"


def test_main_suite_covers_every_strategy_attack_ratio_and_seed():
    jobs = rx.build_jobs("main", seeds=[1, 2])
    assert len(jobs) == len(rx.MAIN_STRATEGIES) * len(rx.ATTACKS) * 3 * 2
    assert len({j["suffix"] for j in jobs}) == len(jobs)          # no two jobs share output files


def test_clean_suite_runs_every_strategy_without_attackers():
    jobs = rx.build_jobs("clean", seeds=[42])
    assert {j["strategy"] for j in jobs} == set(rx.ALL_STRATEGIES)
    assert all(j["ratio"] == 0.0 for j in jobs)


def test_ratios_option_limits_the_attacker_shares():
    jobs = rx.build_jobs("main", seeds=[42], attacks=["lie"], ratios=[0.3])
    assert len(jobs) == len(rx.MAIN_STRATEGIES)
    assert all(j["suffix"].endswith("_lie_30pct_s42") for j in jobs)
