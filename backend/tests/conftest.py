import io
import os
import sys

import pytest
from PIL import Image

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


def _image_bytes(size=(64, 64), color=(120, 140, 160), fmt="PNG", **save_kwargs):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


@pytest.fixture(scope="session")
def png_bytes():
    return _image_bytes(fmt="PNG")


@pytest.fixture(scope="session")
def jpeg_bytes():
    return _image_bytes(fmt="JPEG", quality=85)


@pytest.fixture(scope="session")
def webp_bytes():
    return _image_bytes(fmt="WEBP")


@pytest.fixture(scope="session")
def large_jpeg_bytes():
    return _image_bytes(size=(600, 400), color=(80, 120, 200), fmt="JPEG", quality=90)


@pytest.fixture()
def app(tmp_path, monkeypatch):
    import config as cfg

    monkeypatch.setattr(cfg, "DB_PATH", str(tmp_path / "database.sqlite"))
    monkeypatch.setattr(cfg, "ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setattr(cfg, "REPORTS_DIR", str(tmp_path / "reports"))
    os.makedirs(cfg.ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(cfg.REPORTS_DIR, exist_ok=True)

    import services.history_service as history_service
    import services.analysis_service as analysis_service
    import services.report_service as report_service

    monkeypatch.setattr(history_service, "DB_PATH", str(tmp_path / "database.sqlite"))
    monkeypatch.setattr(analysis_service, "ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setattr(report_service, "REPORTS_DIR", str(tmp_path / "reports"))

    import importlib
    import app as flask_app_module
    importlib.reload(flask_app_module)

    flask_app_module.app.config.update(TESTING=True)
    return flask_app_module.app


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture(autouse=True)
def _reset_rate_limit():
    module = sys.modules.get("app")
    if module:
        module._recent.clear()
