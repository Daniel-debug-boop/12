from aivoice import download, ui


def test_state_defaults():
    assert ui.STATE["tier"] in ("entry_cpu", "mid_tier", "gpu_ultra")
    assert isinstance(ui.STATE["progress"], dict)
    assert ui.STATE["progress"]["percent"] == 0.0


def test_download_worker_updates_progress(monkeypatch):
    calls = []

    def fake_download_all(*, tier, progress_cb=None):
        calls.append(tier)
        progress_cb({"file_start": True, "name": "whisper", "index": 1, "total": 1})
        progress_cb({"name": "whisper", "index": 1, "total": 1,
                     "done": 100, "total_bytes": 100, "percent": 100.0,
                     "speed_mbps": 10.0})
        return {}

    monkeypatch.setattr(download, "download_all", fake_download_all)
    ui.STATE["progress"] = {"file": "Starting…", "index": 0, "total": 0,
                             "percent": 0.0, "overall": 0.0, "speed_mbps": 0.0,
                             "done": False, "error": ""}
    ui._download_worker("entry_cpu")
    p = ui.STATE["progress"]
    assert p["done"] is True
    assert p["percent"] == 100.0
    assert calls == ["entry_cpu"]
