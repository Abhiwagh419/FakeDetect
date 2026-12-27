def test_uploads_are_rate_limited(client, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "RATE_LIMIT", 2)
    app_module._recent.clear()
    codes = [client.post("/api/predict").status_code for _ in range(3)]
    assert codes[-1] == 429 and 429 not in codes[:2]
    assert client.get("/api/health").status_code == 200
