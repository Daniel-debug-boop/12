from aivoice import gpu_guard as gg


def test_lower_process_priority_returns_bool():
    ok = gg.lower_process_priority()
    assert isinstance(ok, bool)


def test_cap_gpu_memory_without_torch_ok():
    applied = gg.cap_gpu_memory(gpu_available=False)
    assert applied is False


def test_apply_game_mode_unknown_ok():
    ok = gg.apply_game_mode("nonexistent-mode", gpu_available=False)
    assert ok is True


def test_apply_game_mode_eco_ok():
    ok = gg.apply_game_mode("eco", gpu_available=False)
    assert ok is True
