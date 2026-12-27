import io

import pytest
from PIL import Image


@pytest.mark.parametrize("text", ['<img src="/etc/hostname" width="9" height="9"/>', "<b>unclosed", "a & b\x01"])
def test_uploader_text_is_not_treated_as_markup(client, text):
    img = Image.new("RGB", (64, 64))
    exif = img.getexif()
    exif[0x010F] = text  # camera make
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    buf.seek(0)
    res = client.post("/api/report", data={"image": (buf, "x<b>.jpg")},
                      content_type="multipart/form-data")
    assert res.status_code == 200
    assert res.data.startswith(b"%PDF")
