import ast
import unittest
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestDogDetectorArtifacts(unittest.TestCase):
    """Pruebas de integridad de código, modelo TFLite y documentación de Dog Detector."""

    def test_required_files_exist(self):
        expected = [
            ROOT_DIR / "main.py",
            ROOT_DIR / "efficientdet.tflite",
            ROOT_DIR / "requirements.txt",
            ROOT_DIR / "README.md",
            ROOT_DIR / "CHANGELOG.md",
            ROOT_DIR / "LICENSE",
            ROOT_DIR / ".gitignore",
        ]
        for path in expected:
            with self.subTest(file=path.name):
                self.assertTrue(path.is_file(), f"Falta archivo requerido: {path}")
                self.assertGreater(path.stat().st_size, 0, f"Archivo vacío: {path}")

    def test_main_py_syntax_and_config(self):
        source = (ROOT_DIR / "main.py").read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn("CONFIDENCE_THRESHOLD", source)
        self.assertIn("DOG_CLASS_IDS", source)
        self.assertIn("efficientdet.tflite", source)

    def test_tflite_model_contains_coco_dog_label(self):
        model_path = ROOT_DIR / "efficientdet.tflite"
        with zipfile.ZipFile(model_path, "r") as zf:
            self.assertIn("labelmap.txt", zf.namelist())
            labels = zf.read("labelmap.txt").decode("utf-8").splitlines()
        self.assertIn("dog", labels)

    def test_no_venvs_or_secret_files_present(self):
        forbidden = [
            ROOT_DIR / ".env",
            ROOT_DIR / ".env.local",
            ROOT_DIR / ".venv",
            ROOT_DIR / "venv",
            ROOT_DIR / "dogdetector",
        ]
        for path in forbidden:
            with self.subTest(path=path.name):
                self.assertFalse(path.exists(), f"No debe existir en el repositorio: {path}")


if __name__ == "__main__":
    unittest.main()
