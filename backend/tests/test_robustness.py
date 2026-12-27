import io


def test_stress_test_endpoint(client, jpeg_bytes):
    res = client.post("/api/robustness", data={"image": (io.BytesIO(jpeg_bytes), "a.jpg")},
                      content_type="multipart/form-data")
    body = res.get_json()
    assert res.status_code == 200
    assert len(body["edits"]) == 8
    assert 0 <= body["stability"] <= 100
