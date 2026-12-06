import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HOME = Path(tempfile.mkdtemp(prefix="lcf test "))      # space in path on purpose
os.environ["LCF_HOME"] = str(HOME)

from localclipfactory import config, media  # noqa: E402
from localclipfactory.db import DB  # noqa: E402
from localclipfactory.paths import Paths  # noqa: E402
from localclipfactory.pipeline import Pipeline  # noqa: E402


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
class Foundation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = Paths(HOME).ensure()
        cls.cfg = config.load(cls.paths)
        cls.clip = HOME / "in put.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=25:duration=6",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-c:v", "libx264", "-c:a", "aac",
                        "-shortest", str(cls.clip)], check=True)

    def test_pipeline_and_resume(self):
        db = DB(self.paths.db_file)
        vid = Pipeline(self.paths, self.cfg, db).process(str(self.clip))
        arts = db.artifacts(vid)
        self.assertEqual(set(arts), {"source", "audio", "proxy", "metadata"})
        wav = media.probe(self.paths, self.cfg, self.paths.abs(arts["audio"]))
        self.assertEqual((wav["audio"]["channels"], wav["audio"]["sample_rate"]), (1, 16000))
        px = media.probe(self.paths, self.cfg, self.paths.abs(arts["proxy"]))
        self.assertEqual(px["video"]["height"], 480)
        self.assertAlmostEqual(px["video"]["fps"], 1.0, places=1)
        self.assertAlmostEqual(px["duration"], 6, delta=1.1)
        self.assertEqual(db.get_video(vid)["status"], "ready")
        # resume: second run must not re-encode
        mt = self.paths.abs(arts["proxy"]).stat().st_mtime_ns
        Pipeline(self.paths, self.cfg, db).process(str(self.clip))
        self.assertEqual(self.paths.abs(arts["proxy"]).stat().st_mtime_ns, mt)
        # source untouched
        self.assertTrue(self.clip.exists())
        db.close()

    def test_relocatable(self):
        db = DB(self.paths.db_file)
        vid = Pipeline(self.paths, self.cfg, db).process(str(self.clip))
        db.close()
        new = Path(tempfile.mkdtemp(prefix="moved ")) / "app"
        shutil.copytree(HOME, new)
        p2 = Paths(new)
        db2 = DB(p2.db_file)
        for rel in db2.artifacts(vid).values():
            self.assertTrue(p2.abs(rel).exists(), rel)
        db2.close()

    def test_crash_recovery(self):
        db = DB(self.paths.db_file)
        db.upsert_video("x1", "src")
        db.stage_start("x1", "proxy")
        db.close()
        db = DB(self.paths.db_file)
        self.assertEqual(db.get_stage("x1", "proxy")["status"], "failed")
        db.close()


if __name__ == "__main__":
    unittest.main()
