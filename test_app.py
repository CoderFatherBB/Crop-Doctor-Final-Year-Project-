from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from app import app


def photo():
    stream = BytesIO()
    Image.new("RGB", (40, 60), "green").save(stream, "PNG")
    stream.seek(0)
    return stream, "synthetic.png"


class CropDoctorTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.client.get("/")
        with self.client.session_transaction() as session:
            self.token = session["csrf"]
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        settings = patch.dict(app.config, {
            "DATA_DIR": self.directory, "ADMIN_PASSWORD": None, "ENABLE_INFERENCE": False,
        })
        settings.start()
        self.addCleanup(settings.stop)

    def test_home_shows_preview_mode(self):
        page = self.client.get("/")
        for expected in (b"Preview mode", b"Sugarcane", b"Grapes"):
            self.assertIn(expected, page.data)
        with self.client.get("/assets/site.css") as css:
            self.assertEqual(css.status_code, 200)

    def test_preview_does_not_store_image(self):
        response = self.client.post("/upload", data={"csrf": self.token, "crop": "grapes", "file": photo()})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"data:image/jpeg;base64,", response.data)
        self.assertIn(b"No model was run", response.data)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_rejects_invalid_image(self):
        response = self.client.post("/upload", data={
            "csrf": self.token, "crop": "grapes", "file": (BytesIO(b"not an image"), "sample.png"),
        })
        self.assertEqual(response.status_code, 400)

    def test_rejects_missing_csrf(self):
        self.assertEqual(self.client.post("/upload", data={"crop": "grapes", "file": photo()}).status_code, 400)

    def test_default_admin_is_disabled(self):
        self.assertEqual(self.client.get("/admin_dashboard").status_code, 404)
        self.assertEqual(self.client.get("/train_model").status_code, 403)

    def test_admin_stores_validated_images_locally(self):
        with patch.dict(app.config, {"ADMIN_PASSWORD": "local-test-password"}):
            response = self.client.post("/admin_dashboard", data={"csrf": self.token, "password": "local-test-password"},
                                        follow_redirects=True)
            self.assertEqual(response.status_code, 200)
            with self.client.session_transaction() as session:
                token = session["csrf"]
            response = self.client.post("/train_model", data={
                "csrf": token, "crop_name": "grapes", "class_name": "synthetic", "photos": [photo() for _ in range(5)],
            })
            self.assertIn(b"No model was trained", response.data)
            self.assertEqual(len(list(self.directory.glob("*/grapes/synthetic/*.jpg"))), 5)

    @patch("app.predict", return_value=("Healthy", .75))
    def test_inference_response_wiring(self, predict):
        with patch.dict(app.config, {"ENABLE_INFERENCE": True}):
            response = self.client.post("/upload", data={"csrf": self.token, "crop": "grapes", "file": photo()})
        self.assertIn(b"75.0% model score", response.data)
        self.assertEqual(predict.call_args.args[1], "grapes")

    def test_chat_unavailable_without_weights(self):
        response = self.client.post("/chat", json={"message": "Synthetic question"}, headers={"X-CSRF-Token": self.token})
        self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
