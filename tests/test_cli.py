import io
import json
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from PIL import Image

from reverse_image import cli, commons, demo
from reverse_image.match import Photo, compare, MAX_BYTES, agreement


class Cases(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.crop, cls.files = demo.samples()
        cls.query = Photo(cls.crop)
        cls.west = Photo(cls.files["west.png"])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "input.jpg"
        self.path.write_bytes(self.crop)

    def call(self, *args, code=0):
        out = io.StringIO()
        with redirect_stdout(out):
            result = cli.main([*map(str, args), "--json"])
        report = json.loads(out.getvalue())
        self.assertEqual(report["schemaVersion"], 1)
        self.assertEqual(result, code, report)
        return report

    def test_version(self):
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            cli.main(["--version"])
        self.assertEqual(stop.exception.code, 0)
        self.assertEqual(out.getvalue().strip(), version("reverse-image-cli"))

    def test_demo_offline(self):
        with patch.object(commons, "fetch", side_effect=AssertionError):
            rows = self.call("demo")["results"]
        self.assertEqual([r["verdict"] for r in rows], ["visual_overlap", "inconclusive"])
        self.assertEqual(rows[0]["label"], "west.png")
        for pair, expected in zip(rows[0]["footprint"], [(167,61), (671,61), (671,481), (167,481)]):
            for n, value, scale in zip(pair, expected, (960,640)):
                self.assertAlmostEqual(n * scale, value, delta=3)

    def test_duplicate_ranks_first(self):
        other = self.root / "ref.png"
        other.write_bytes(self.files["west.png"])
        rows = self.call("compare", self.path, other, self.path)["results"]
        self.assertEqual(rows[0]["verdict"], "identical_bytes")
        self.assertEqual(rows[0]["index"], 1)

    def test_rotation(self):
        rotated = self.query.rgb.transpose(Image.Transpose.ROTATE_90)
        self.assertEqual(compare(Photo(demo.encode(rotated)), self.west)["verdict"], "visual_overlap")

    def test_flat(self):
        flat = Photo(demo.encode(Image.new("RGB", (250, 250))))
        self.assertEqual(compare(flat, self.query)["verdict"], "inconclusive")

    def test_partial(self):
        report = self.call("compare", self.path, self.path, self.root/"absent", code=1)
        self.assertEqual(report["status"], "partial")
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_all_failed(self):
        self.assertEqual(self.call("compare", self.path, self.root, code=2)["status"], "error")

    def test_proof(self):
        out = self.root/"proof.png"
        self.assertTrue(self.call("demo", "--proof", out)["proofWritten"])
        with Image.open(out) as img:
            self.assertEqual(img.size, (1400, 650))
            self.assertNotIn("exif", img.info)
        before = out.read_bytes()
        self.call("demo", "--proof", out, code=2)
        self.assertEqual(before, out.read_bytes())

    def test_no_proof(self):
        ref = self.root/"other.png"
        ref.write_bytes(self.files["east.png"])
        out = self.root/"none.png"
        self.call("compare", self.path, ref, "--proof", out)
        self.assertFalse(out.exists())

    def test_limits(self):
        for data in (bytes(MAX_BYTES+1), demo.encode(Image.new("RGB", (20, 240)))):
            with self.assertRaises(ValueError):
                Photo(data)

    def test_phone_photo(self):
        # Phones and drones keep a preview or depth map in the same JPEG file.
        photo = io.BytesIO()
        self.west.rgb.save(photo, format="MPO", save_all=True, append_images=[Image.new("RGB", (240, 160))])
        self.assertEqual(compare(self.query, Photo(photo.getvalue()))["verdict"], "visual_overlap")
        Photo(demo.encode(Image.new("L", (5712, 4284))))  # A 24 MP phone
        with self.assertRaises(ValueError):
            Photo(demo.encode(Image.new("L", (5001, 5000))))

    def test_sixteen_bit_scan(self):
        for scale in (257, 16):  # The full range, and 12-bit values in a 16-bit file
            scan = Photo(demo.encode(Image.fromarray(self.west.gray.astype("uint16") * scale)))
            self.assertEqual(compare(self.query, scan)["verdict"], "visual_overlap")

    def test_skipped_references_say_why(self):
        moving = io.BytesIO()
        Image.new("RGB", (64, 64)).save(moving, format="WEBP", save_all=True, append_images=[Image.new("RGB", (64, 64), "red")])
        files = {"old.gif": b"GIF89a", "cut.png": self.files["west.png"][:3000], "moving.webp": moving.getvalue(),
                 "small.png": demo.encode(Image.new("RGB", (20, 240)))}
        for name, data in files.items():
            (self.root/name).write_bytes(data)
        report = self.call("compare", self.path, self.path, *(self.root/name for name in [*files, "absent.png"]), code=1)
        self.assertEqual([f["error"] for f in report["failures"]], [
            "Expected a JPEG, PNG or WebP image", "The image is damaged or incomplete", "Only static images are supported",
            "Expected at least 32 pixels per side and at most 25 MP", "File not found, or not a regular file"])
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_results_survive_a_bad_proof_path(self):
        report = self.call("demo", "--proof", self.root/"absent"/"proof.png", code=2)
        self.assertEqual(report["results"][0]["verdict"], "visual_overlap")
        self.assertFalse(report["proofWritten"])
        self.assertIn("Could not write the comparison PNG", report["error"])
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_no_connection(self):
        with patch.object(commons, "build_opener") as opener:
            opener.return_value.open.side_effect = URLError("no route")
            self.assertIn("Could not reach Wikimedia", self.call("landmark", "Tower Bridge", code=2)["error"])

    def test_bad_input(self):
        self.path.write_bytes(b"bad image")
        self.call("compare", self.path, self.path, code=2)
        self.call("compare", self.path, code=2)
        self.call("landmark", "Bridge", "--limit", "11", code=2)

    def test_localized_patch(self):
        scene = demo.print_scene(22)
        scene.paste(self.west.rgb.crop((300, 220, 440, 335)), (300, 220))
        self.assertEqual(compare(self.west, Photo(demo.encode(scene)))["verdict"], "inconclusive")

    def test_unrelated_pixels(self):
        import numpy as np
        overlap, score = agreement(self.query, self.west, np.eye(2, 3))
        self.assertEqual(overlap, 1)
        self.assertLess(score, 0.85)

    def test_bad_hosts(self):
        for url in ["https://127.0.0.1/", "http://upload.wikimedia.org/wikipedia/commons/a",
                    "https://upload.wikimedia.org@other.invalid/wikipedia/commons/a",
                    "https://upload.wikimedia.org/wikipedia/en/a"]:
            with self.assertRaises(ValueError):
                commons.thumbnail(url)

    def test_redirect(self):
        self.assertIsNone(commons.NoRedirect().redirect_request(None))

    def test_empty_catalog(self):
        for data in [b"{}", b'{"error":{}}']:
            with patch.object(commons, "fetch", return_value=data):
                self.call("landmark", "Nowhere", code=2)

    def test_title_guard(self):
        with patch.object(commons, "fetch") as network:
            for title in ["A|B", "  ", "A\nB"]:
                self.call("landmark", title, code=2)
            network.assert_not_called()

    def catalog_data(self):
        thumb = "https://thumb.wikimedia.org/wikipedia/commons/thumb/a.jpg"
        def page(name):
            return dict(title="File:" + name, imagerepository="shared",
                        imageinfo=[dict(mime="image/jpeg", thumburl=thumb)])
        return json.dumps(dict(query=dict(pages=[page("A.jpg"), page("Tower Bridge.jpg")]))).encode()

    def test_catalog_only(self):
        with patch.object(commons, "fetch", return_value=self.catalog_data()) as network:
            report = self.call("landmark", "Tower Bridge", "--limit", "1")
            network.assert_called_once()
        self.assertTrue(report["moreAvailable"])
        self.assertEqual(report["references"][0]["source"],
                         "https://commons.wikimedia.org/wiki/File:Tower_Bridge.jpg")

    def test_requests_exclude_private_data(self):
        with patch.object(commons, "fetch", side_effect=[self.catalog_data(), self.files["west.png"]]) as net:
            report = self.call("landmark", "Tower Bridge", "--query", self.path, "--limit", "1")
        self.assertEqual(report["results"][0]["verdict"], "visual_overlap")
        self.assertEqual(net.call_count, 2)
        for call in net.call_args_list:
            self.assertNotIn(self.path.name, str(call))
            self.assertNotIn(self.query.digest, str(call))
        self.assertIn("titles=Tower+Bridge", net.call_args_list[0].args[0])

    def test_rate_limit_stops(self):
        err = HTTPError("test", 429, "slow down", {}, None)
        with patch.object(commons, "fetch", side_effect=[self.catalog_data(), err]) as net:
            self.call("landmark", "Tower Bridge", "--query", self.path, code=2)
        self.assertEqual(net.call_count, 2)
