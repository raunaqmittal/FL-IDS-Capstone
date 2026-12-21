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


CLASSES = ["Benign", "ddos", "mitm"]


def _sensitivity(study):
    return [j for j in rx.build_jobs("sensitivity", seeds=[42], classes=CLASSES) if j["study"] == study]


def test_sensitivity_jobs_have_unique_output_names():
    jobs = rx.build_jobs("sensitivity", seeds=[1, 2], classes=CLASSES)
    assert len({j["suffix"] for j in jobs}) == len(jobs)
    assert {j["study"] for j in jobs} == set(rx.STUDIES)


def test_alpha_study_points_each_run_at_its_own_client_split():
    jobs = _sensitivity("alpha")
    assert {j["alpha"] for j in jobs} == set(rx.ALPHAS)
    assert all(j["suffix"].endswith(f"_alpha{str(j['alpha']).replace('.', 'p')}_s42") for j in jobs)


def test_defence_setting_study_skips_the_undefended_baseline():
    jobs = _sensitivity("defence")
    assert "fedavg_uniform" not in {j["strategy"] for j in jobs}
    assert {key for j in jobs for key in j["overrides"]["defense"]} == {"ema_momentum", "temperature", "mad_threshold"}


def test_attack_strength_studies_change_only_their_own_setting():
    assert all(j["attack"] == "sign_flip" and "sign_flip_scale" in j["overrides"]["attack"] for j in _sensitivity("sign_scale"))
    assert all(j["attack"] == "label_flip" and "label_flip_rate" in j["overrides"]["attack"] for j in _sensitivity("flip_rate"))
    # every attack class except benign (index 0) takes a turn as the relabelled class
    assert {j["overrides"]["attack"]["source_class"] for j in _sensitivity("flip_class")} == {1, 2}


def test_training_study_tries_batchnorm_and_gradient_clipping():
    jobs = _sensitivity("training")
    assert {"normalization": "batchnorm"} in [j["overrides"].get("model") for j in jobs]
    assert {"gradient_clip_norm": 1.0} in [j["overrides"].get("federated") for j in jobs]


def test_run_all_runs_every_task_whatever_the_number_of_workers(monkeypatch):
    for workers in (1, 3):
        seen = []
        monkeypatch.setattr(rx, "run", lambda *task: seen.append(task))
        tasks = [("nf_ton_iot_v2", f"job{i}", None, "code") for i in range(7)]
        rx.run_all(tasks, workers)
        assert sorted(seen) == sorted(tasks)
