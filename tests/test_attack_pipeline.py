from src.configs.config import CONFIG
from src.pipelines.attack_pipeline import (
    get_attack_config,
    is_attack_active,
    select_malicious_clients,
)

START = CONFIG["attack"]["attack_start_round"]


def test_select_malicious_clients_count_and_seed():
    ids = select_malicious_clients(50, 0.30, seed=42)
    assert len(ids) == 15
    assert ids == select_malicious_clients(50, 0.30, seed=42)
    assert ids != select_malicious_clients(50, 0.30, seed=99)
    assert select_malicious_clients(50, 0.0, seed=42) == []


def test_is_attack_active_boundary():
    assert not is_attack_active(START - 1, START)
    assert is_attack_active(START, START)


def test_get_attack_config():
    malicious = select_malicious_clients(50, 0.30, seed=42)
    benign_id = next(i for i in range(50) if i not in malicious)

    assert get_attack_config(benign_id, malicious, START)["is_poisoned"] is False
    assert get_attack_config(malicious[0], malicious, START - 1)["is_poisoned"] is False

    active = get_attack_config(malicious[0], malicious, START)
    assert active["is_poisoned"] is True
    assert active["attack_type"] == CONFIG["attack"]["attack_type"]
