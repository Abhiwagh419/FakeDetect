import io
import os

from PIL import Image


def _upload(client, owner):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 120, 200)).save(buf, "PNG")
    buf.seek(0)
    res = client.post("/api/analyze", data={"image": (buf, "a.png")},
                      headers={"X-Client-ID": owner}, content_type="multipart/form-data")
    assert res.status_code == 200
    return res.get_json()["analysis_id"]


def test_history_is_private_per_client(client):
    aid = _upload(client, "alice")
    bob = {"X-Client-ID": "bob"}
    assert client.get("/api/history", headers=bob).get_json() == []
    assert client.get("/api/dashboard", headers=bob).get_json()["total_analyses"] == 0
    assert client.get(f"/api/history/{aid}", headers=bob).status_code == 404
    assert client.get(f"/api/report/{aid}", headers=bob).status_code == 404
    assert client.delete(f"/api/history/{aid}", headers=bob).status_code == 404
    assert client.delete(f"/api/history/{aid}", headers={"X-Client-ID": "alice"}).status_code == 200


def test_prune_keeps_newest(tmp_path, monkeypatch):
    from services import analysis_service
    monkeypatch.setattr(analysis_service, "ARTIFACTS_DIR", str(tmp_path))
    for i in range(4):
        d = tmp_path / f"id{i}"
        d.mkdir()
        os.utime(d, (i, i))
    analysis_service.prune_storage(keep=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["id2", "id3"]


def test_oversized_resolution_rejected(client, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "MAX_IMAGE_PIXELS", 100)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, "PNG")
    buf.seek(0)
    res = client.post("/api/analyze", data={"image": (buf, "a.png")},
                      content_type="multipart/form-data")
    assert res.status_code == 413
