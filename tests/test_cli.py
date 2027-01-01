import io
import json
import os
import sys
import time
from contextlib import redirect_stdout, suppress
from email.message import Message
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase, skipIf
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from reverse_image import cli, commons, demo
from reverse_image.match import Photo, compare, evidence, fit, MAX_BYTES, agreement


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
        self.assertAlmostEqual(rows[0]["referenceShare"], 504 * 420 / (960 * 640), delta=0.01)
        self.assertIsNone(rows[1]["referenceShare"])

    def test_report_says_how_much_of_the_reference_shows(self):
        # A screenshot can contain the whole reference, and a crop only a small part of it.
        page = Image.new("RGB", (1400, 1000), "white")
        page.paste(self.west.rgb, (200, 180))
        whole = compare(Photo(demo.encode(page)), self.west)
        self.assertGreater(whole["referenceShare"], 0.98)
        rows = [dict(whole, label="a", referenceShare=share) for share in (whole["referenceShare"], 0.3445, 0.004, None)]
        out = io.StringIO()
        with redirect_stdout(out):
            cli.human(dict(results=rows, status="complete"))
        shown = [line.split("shows ")[1] for line in out.getvalue().splitlines() if "shows" in line]
        self.assertEqual(shown, ["100% of this picture", "34% of this picture", "less than 1% of this picture"])

    def test_duplicate_ranks_first(self):
        other = self.root / "ref.png"
        other.write_bytes(self.files["west.png"])
        rows = self.call("compare", self.path, other, self.path)["results"]
        self.assertEqual(rows[0]["verdict"], "identical_bytes")
        self.assertEqual((rows[0]["index"], rows[0]["referenceShare"]), (1, 1))

    def test_rotation(self):
        rotated = self.query.rgb.transpose(Image.Transpose.ROTATE_90)
        self.assertEqual(compare(Photo(demo.encode(rotated)), self.west)["verdict"], "visual_overlap")

    def test_mirrored(self):
        crop = Photo(demo.encode(ImageOps.mirror(self.query.rgb)))
        row = compare(crop, self.west)
        self.assertEqual((row["verdict"], row["mirrored"]), ("visual_overlap", True))
        for pair, expected in zip(row["footprint"], [(167, 61), (671, 61), (671, 481), (167, 481)]):
            for n, value, scale in zip(pair, expected, (960, 640)):
                self.assertAlmostEqual(n * scale, value, delta=3)
        self.assertFalse(compare(self.query, self.west)["mirrored"])
        out = self.root/"proof.png"
        evidence(crop, self.west, row, out)
        self.assertTrue(out.exists())

    def test_stretched(self):
        for width in (1040, 1280):
            row = compare(Photo(demo.encode(self.west.rgb.resize((width, 640)))), self.west)
            self.assertEqual(row["verdict"], "visual_overlap")
            self.assertLess(np.abs(np.array(row["footprint"]) - [[0, 0], [1, 0], [1, 1], [0, 1]]).max(), 0.02)

    def test_photo_of_a_print(self):
        page = np.float32([[90, 60], [880, 20], [930, 600], [30, 540]])
        matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [960, 0], [960, 640], [0, 640]]), page)
        photo = Photo(demo.encode(Image.fromarray(cv2.warpPerspective(np.array(self.west.rgb), matrix, (960, 640)))))
        self.assertEqual(compare(photo, self.west)["verdict"], "visual_overlap")
        self.assertEqual(compare(photo, Photo(self.files["east.png"]))["verdict"], "inconclusive")

    def test_screenshot(self):
        # The letters have stronger features than the picture, and the app hides its lower edge.
        screen = Image.new("RGB", (1080, 1920), "white")
        screen.paste(self.west.rgb.resize((1080, 720)), (0, 300))
        pen = ImageDraw.Draw(screen)
        for y in [*range(20, 280, 28), *range(940, 1900, 28)]:
            pen.text((20, y), "An old harbor print came up for sale today. " * 3, font_size=22, fill="black")
        pen.rectangle((0, 940, 1080, 960), "white")
        row = compare(Photo(demo.encode(screen)), self.west)
        self.assertEqual(row["verdict"], "visual_overlap")
        self.assertEqual(compare(Photo(demo.encode(screen)), Photo(self.files["east.png"]))["verdict"], "inconclusive")

    def test_shared_title(self):
        # Covers of one magazine share the title and differ below it.
        covers = [demo.print_scene(seed) for seed in (7, 23)]
        for cover in covers:
            pen = ImageDraw.Draw(cover)
            pen.rectangle((0, 0, 960, 130), "white")
            pen.text((20, 5), "HARBOR WEEKLY", font_size=110, fill="black")
        row = compare(*(Photo(demo.encode(cover)) for cover in covers))
        self.assertGreater(row["inliers"], 20)
        self.assertEqual(row["verdict"], "inconclusive")

    def test_shared_brightness(self):
        # A dark sky over light ground and the same signs, but nothing else in common.
        def picture(seed):
            noise = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (640, 960)), (0, 0), 5)
            ground = np.where(np.arange(640)[:, None] < 330, 60, 190) + noise / noise.std() * 15
            image = Image.fromarray(ground.clip(0, 255).astype(np.uint8))
            pen = ImageDraw.Draw(image)
            for i, letter in enumerate("ABCDEFGHIJKL"):
                pen.text((40 + 220 * (i % 4), 30 + 150 * (i // 4)), letter, font_size=70, fill=0 if i > 7 else 255)
            return Photo(demo.encode(image))

        row = compare(picture(1), picture(2))
        self.assertGreater(row["correlation"], 0.9)
        self.assertEqual(row["verdict"], "inconclusive")

    def test_no_aligned_points(self):
        # OpenCV can return a matrix that none of the points follow.
        src = np.zeros((12, 2), np.float32)
        with patch("reverse_image.match.cv2.findHomography", return_value=(np.eye(3), np.zeros((12, 1), np.uint8))):
            self.assertEqual(fit(self.query, self.west, src, src, perspective=True)["inliers"], 0)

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

    @skipIf(sys.version_info < (3, 11), "Pillow 13 has the fix and needs Python 3.11")
    def test_oversized_metadata(self):
        exif = b"Exif\0\0" * 400_000
        buffer = io.BytesIO()
        Image.open(io.BytesIO(self.files["west.png"])).save(buffer, "PNG", exif=exif)
        start = time.monotonic()
        with suppress(ValueError):  # It may be refused, but not after minutes
            Photo(buffer.getvalue())
        self.assertLess(time.monotonic() - start, 5)

    def test_sixteen_bit_scan(self):
        for scale in (257, 16):  # The full range, and 12-bit values in a 16-bit file
            scan = Photo(demo.encode(Image.fromarray(self.west.gray.astype("uint16") * scale)))
            self.assertEqual(compare(self.query, scan)["verdict"], "visual_overlap")

    def test_damaged_exif(self):
        picture = Image.open(io.BytesIO(self.files["west.png"]))
        for fmt in ("PNG", "WEBP"):
            for exif in (bytes(64), b"MM\0*"):
                buffer = io.BytesIO()
                picture.save(buffer, fmt, exif=exif, lossless=True)
                photo = Photo(buffer.getvalue())
                self.assertEqual(photo.original, [960, 640])
                self.assertEqual(compare(self.query, photo)["verdict"], "visual_overlap")
        broken = buffer.getvalue()[:-2000]
        with self.assertRaisesRegex(ValueError, "damaged or incomplete"):
            Photo(broken)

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

    def test_proxy_refuses_site(self):
        class Proxy(BaseHTTPRequestHandler):
            def do_CONNECT(self):
                self.send_error(status)

            def log_message(self, *args):
                pass

        proxy = HTTPServer(("127.0.0.1", 0), Proxy)
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)
        Thread(target=proxy.serve_forever, daemon=True).start()
        address = f"127.0.0.1:{proxy.server_port}"
        with patch.dict(os.environ, https_proxy=address, HTTPS_PROXY=address, no_proxy="", NO_PROXY=""):
            for status, reason in [(403, "a proxy blocked the request"), (502, "the proxy answered HTTP 502")]:
                report = self.call("landmark", "Tower Bridge", code=2)
                self.assertEqual(report["error"], f"Could not reach en.wikipedia.org: {reason}")

    def test_proxy_answers_for_site(self):
        headers = Message()
        headers["X-Deny-Reason"] = "host_not_allowed"
        for answer, error in [(headers, "Could not reach en.wikipedia.org: a proxy blocked the request"), (Message(), "HTTP 403")]:
            with patch.object(commons, "build_opener") as opener:
                opener.return_value.open.side_effect = HTTPError("test", 403, "Forbidden", answer, None)
                self.assertEqual(self.call("landmark", "Tower Bridge", code=2)["error"], error)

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

    def test_wikipedia_says_why(self):
        for error, why in [(dict(code="ratelimited", info="Please wait\x1b[2J."), "Please wait\x1b[2J."),
                           (dict(code="readonly"), "readonly"), ({}, "no reason given")]:
            with patch.object(commons, "fetch", return_value=json.dumps(dict(error=error)).encode()):
                report = self.call("landmark", "Tower Bridge", code=2)
            self.assertEqual(report["error"], "Wikipedia could not answer: " + why)

    def test_title_guard(self):
        with patch.object(commons, "fetch") as network:
            for title in ["A|B", "  ", "A\nB"]:
                self.call("landmark", title, code=2)
            network.assert_not_called()

    def catalog_data(self, **notes):
        thumb = "https://thumb.wikimedia.org/wikipedia/commons/thumb/a.jpg"
        notes = {key: dict(value=value) for key, value in notes.items()}
        def page(name):
            return dict(title="File:" + name, imagerepository="shared",
                        imageinfo=[dict(mime="image/jpeg", thumburl=thumb, extmetadata=notes)])
        return json.dumps(dict(query=dict(pages=[page("A.jpg"), page("Tower Bridge.jpg")]))).encode()

    def test_catalog_only(self):
        with patch.object(commons, "fetch", return_value=self.catalog_data()) as network:
            report = self.call("landmark", "Tower Bridge", "--limit", "1")
            network.assert_called_once()
        self.assertTrue(report["moreAvailable"])
        self.assertEqual(report["references"][0]["source"],
                         "https://commons.wikimedia.org/wiki/File:Tower_Bridge.jpg")

    def test_author(self):
        for artist, author in [
            ('<a href="//commons.wikimedia.org/wiki/User:Jjron" title="User:Jjron">jjron</a>', "jjron"),
            ('Unknown author<span style="display: none;">Unknown author</span> (signed &quot;Poyet&quot;)',
             'Unknown author (signed "Poyet")'),
            ('<ul><li><a href="//commons.wikimedia.org/wiki/File:A.jpg">A.jpg</a>: Ann</li>\n<li>derivative work: Bo</li></ul>',
             "A.jpg: Ann; derivative work: Bo"),
            ('<div class="fn value">\n<p>Print made by: Louis Haghe\n</p>\n<dl><dd>After: Gaspard Fossati</dd></dl></div>',
             "Print made by: Louis Haghe; After: Gaspard Fossati"),
            ("Feel free to use this. " * 20, ("Feel free to use this. " * 20)[:199].rstrip() + "…"),
            ("<br>", None),
            # Neither may take longer because of its length.
            ("<a style='display: none'>" * 50000, None),
            ("<" + "a" * 1000 + "display: none" * 1000, None),
        ]:
            with patch.object(commons, "fetch", return_value=self.catalog_data(Artist=artist, LicenseShortName="CC0")):
                first = self.call("landmark", "Tower Bridge")["references"][0]
            self.assertEqual((first["authorHint"], first["licenseHint"]), (author, "CC0"))
        with patch.object(commons, "fetch", return_value=self.catalog_data()):
            self.assertIsNone(self.call("landmark", "Tower Bridge")["references"][0]["authorHint"])
        out = io.StringIO()
        with patch.object(commons, "fetch", return_value=self.catalog_data(Artist="Zoë", LicenseShortName="CC0")), redirect_stdout(out):
            cli.main(["landmark", "Tower Bridge"])
        self.assertIn("\n  author 'Zo\\xeb' | license 'CC0'\n", out.getvalue())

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
