import json
import shutil
import tempfile
import unittest
from pathlib import Path

from localclipfactory import config, settings
from localclipfactory.paths import Paths


class Catalogue(unittest.TestCase):
    def test_every_setting_is_documented_and_defaults_validate(self):
        for key, default in settings.DEFAULT_LEAVES.items():
            if key in settings.READ_ONLY:
                continue
            self.assertTrue(settings.HELP.get(key), f"{key} has no help text")
            self.assertEqual(settings.validate_value(key, default), default, key)
        self.assertEqual(set(settings.HELP) - set(settings.DEFAULT_LEAVES), set())

    def test_kinds(self):
        k = settings.kind_of
        self.assertEqual((k("render.cam_hide"), k("render.crf"), k("llm.temperature"), k("render.layout"), k("captions.font"), k("captions.size"),
                          k("captions.word_highlight"), k("download.cookies_from_browser")), ("bool", "int", "float", "choice", "text", "int", "bool", "text"))

    def test_validation_matrix(self):
        v = settings.validate_value
        ok = [("render.crf", 23), ("render.crf", "23" if False else 23), ("llm.temperature", 0.7), ("llm.temperature", 1), ("whisper.language", "de"),
              ("whisper.language", "auto"), ("captions.text_color", "#aabbcc"), ("captions.size", ""), ("captions.size", None), ("captions.word_highlight", ""),
              ("render.layout", "cam_top"), ("render.resolution", 720), ("render.resolution", "1080"), ("logging.level", "DEBUG"), ("qc.enabled", False),
              ("render.audio_bitrate", "128k"), ("models.hf_endpoint", "https://example.org"), ("download.cookies_from_browser", "firefox")]
        for k, val in ok:
            v(k, val)
        bad = [("render.crf", 99), ("render.crf", "x"), ("render.crf", 2.5), ("render.crf", True), ("llm.temperature", "hot"), ("llm.temperature", 5),
               ("whisper.language", "english"), ("captions.text_color", "red"), ("captions.text_color", "#12345"), ("captions.size", 5), ("captions.size", "big"),
               ("render.layout", "face"), ("render.resolution", 480), ("logging.level", "LOUD"), ("qc.enabled", "yes"), ("qc.enabled", 1),
               ("render.audio_bitrate", "loud"), ("models.hf_endpoint", "ftp://x"), ("version", 2), ("nope.nope", 1), ("highlights.min_score", 101),
               ("highlights.final_count", 0), ("captions.font", "A{b}"), ("captions.fonts_dir", "<x>"), ("whisper.model", "../x"), ("llm.model", "tiny")]
        for k, val in bad:
            with self.assertRaises(ValueError, msg=f"{k}={val!r}"):
                v(k, val)
        self.assertIsNone(v("captions.size", "")); self.assertEqual(v("llm.temperature", 1), 1.0)
        self.assertIsInstance(v("llm.temperature", 1), float)


class Saving(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="lcf set "))
        self.paths = Paths(self.home).ensure(); config.load(self.paths)

    def tearDown(self): shutil.rmtree(self.home, ignore_errors=True)

    def raw(self): return json.loads(self.paths.config_file.read_text())

    def test_save_applies_and_roundtrips_types(self):
        keys = settings.save(self.paths, {"render.crf": 18, "llm.temperature": 0.5, "render.cam_hide": False, "captions.size": "", "render.resolution": 720})
        self.assertEqual(set(keys), {"render.crf", "llm.temperature", "render.cam_hide", "captions.size", "render.resolution"})
        cfg = config.load(self.paths)
        self.assertEqual((cfg["render"]["crf"], cfg["llm"]["temperature"], cfg["render"]["cam_hide"], cfg["captions"]["size"], cfg["render"]["width"], cfg["render"]["height"]),
                         (18, 0.5, False, None, 720, 1280))

    def test_invalid_change_leaves_the_file_untouched(self):
        before = self.paths.config_file.read_text()
        for body in ({"render.crf": 99}, {"highlights.min_s": 70}, {"highlights.max_s": 10}, {"nope": 1}, {"render.width": 777}, {}, {"render.crf": 20, "qc.enabled": "x"}):
            with self.assertRaises(ValueError, msg=str(body)):
                settings.save(self.paths, body)
            self.assertEqual(self.paths.config_file.read_text(), before)
        settings.save(self.paths, {"highlights.min_s": 70, "highlights.max_s": 90})                 # valid as a pair
        self.assertEqual(config.load(self.paths)["highlights"]["max_s"], 90)

    def test_error_message_names_the_setting(self):
        with self.assertRaisesRegex(ValueError, r"Invalid setting: render\.crf - must be between 0 and 51"):
            settings.save(self.paths, {"render.crf": 99})

    def test_user_edits_in_the_file_are_preserved(self):
        raw = self.raw(); raw["custom_note"] = "keep me"; raw["render"]["crf"] = 21
        self.paths.config_file.write_text(json.dumps(raw))
        settings.save(self.paths, {"qc.enabled": False})
        self.assertEqual(self.raw()["custom_note"], "keep me"); self.assertEqual(self.raw()["render"]["crf"], 21)

    def test_reset_removes_keys_and_empty_sections(self):
        self.paths.config_file.write_text(json.dumps({"camera": {"samples": 40}, "render": {"crf": 18, "crop_x": 0.3}}))
        self.assertEqual(settings.reset(self.paths, ["camera.samples", "render.crf", "qc.enabled"]), ["camera.samples", "render.crf"])
        self.assertEqual(self.raw(), {"render": {"crop_x": 0.3}})
        self.assertEqual(config.load(self.paths)["render"]["crf"], 20)
        with self.assertRaises(ValueError): settings.reset(self.paths, ["version"])

    def test_describe_all_flags_changed_values(self):
        settings.save(self.paths, {"render.crf": 18})
        items = {i["key"]: i for i in settings.describe_all(config.load(self.paths))}
        self.assertTrue(items["render.crf"]["changed"]); self.assertFalse(items["render.crop_x"]["changed"])
        self.assertNotIn("version", items); self.assertEqual(len(items), len(settings.DEFAULT_LEAVES) - 1)
        self.assertEqual(items["render.layout"]["choices"], ["auto", "blur_fit", "center_crop", "cam_top"])

    def test_corrupt_config_is_reported_not_overwritten(self):
        self.paths.config_file.write_text("{not json")
        with self.assertRaises(Exception): settings.save(self.paths, {"qc.enabled": False})
        self.assertEqual(self.paths.config_file.read_text(), "{not json")


if __name__ == "__main__":
    unittest.main()
