"""Require both geometric consensus and independent pixel agreement."""
import hashlib
from collections import Counter
from copy import copy
from functools import cached_property
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 25_000_000  # A 24 MP camera can store up to 24.5 million
SIZE = "Expected at least 32 pixels per side and at most 25 MP"
cv2.setNumThreads(1)


def read_file(path):
    if not Path(path).is_file():
        raise ValueError("File not found, or not a regular file")
    try:
        with open(path, "rb") as stream:
            return stream.read(MAX_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"Could not read the file: {exc.strerror}") from exc


def decode(data):
    """Open the picture upright. A refusal says why, without the file's path."""
    if len(data) > MAX_BYTES:
        raise ValueError("Image exceeds 16 MiB")
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as src:
            if src.width * src.height > MAX_PIXELS or min(src.size) < 32:
                raise ValueError(SIZE)
            # Phones and drones store a preview or depth map after the photo (MPO). It isn't animation.
            if src.format != "MPO" and getattr(src, "is_animated", False):
                raise ValueError("Only static images are supported")
            src.load()
            try:
                image = ImageOps.exif_transpose(src)
            except Exception:  # Only the orientation is unreadable. The pixels have loaded.
                image = src.copy()
            if image.mode.startswith("I"):
                # Pillow would clip 16-bit grayscale to white. Fit the values in use to 8 bits.
                values = np.asarray(image, dtype=np.float32)
                low, high = values.min(), values.max()
                image = Image.fromarray(((values - low) * (255 / max(high - low, 1))).astype(np.uint8))
            return image.convert("RGBA")
    except UnidentifiedImageError as exc:
        raise ValueError("Expected a JPEG, PNG or WebP image") from exc
    except Image.DecompressionBombError as exc:
        raise ValueError(SIZE) from exc
    except (OSError, SyntaxError) as exc:
        raise ValueError("The image is damaged or incomplete") from exc


class Photo:
    def __init__(self, data):
        image = decode(data)
        self.original = list(image.size)
        image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        self.rgb = Image.new("RGB", image.size, "white")
        self.rgb.paste(image, mask=image.getchannel("A"))
        self.digest = hashlib.sha256(data).hexdigest()
        self.examine()

    def examine(self):
        self.gray = np.array(self.rgb.convert("L"))
        self.points, self.desc = features(self.gray)

    @cached_property
    def mirrored(self):
        other = copy(self)
        other.rgb = ImageOps.mirror(self.rgb)
        other.examine()
        return other

    def info(self):
        return dict(sha256=self.digest, size=self.original, analysisSize=list(self.rgb.size))


def features(gray):
    """Up to 3,000 SIFT features from all parts of the picture. Text has the strongest and would crowd out a photo."""
    points, desc = cv2.SIFT_create().detectAndCompute(gray, None)
    height, width = gray.shape
    ranked, seen = [], Counter()
    for i in sorted(range(len(points)), key=lambda i: -points[i].response):
        x, y = points[i].pt
        cell = int(x * 8 / width), int(y * 8 / height)
        ranked.append((seen[cell], len(ranked), i))
        seen[cell] += 1
    keep = [i for *_, i in sorted(ranked)[:3000]]
    return [points[i] for i in keep], desc[keep] if keep else None


def nearest(left, right):
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(left, right, k=2)
    return {a.queryIdx: a.trainIdx for a, b in pairs if a.distance < 0.75 * b.distance}


def pair(query, ref):
    """Points that are each other's best match."""
    if min(len(query.points), len(ref.points)) < 10:
        return np.empty((2, 0, 2), np.float32)
    forward = nearest(query.desc, ref.desc)
    back = nearest(ref.desc[list(forward.values())], query.desc) if forward else {}
    rows = [(query.points[i].pt, ref.points[j].pt)
            for k, (i, j) in enumerate(forward.items()) if back.get(k) == i]
    return np.float32(rows).reshape(-1, 2, 2).transpose(1, 0, 2).copy()


def under(gray, matrix, size):
    """Sample the reference in query coordinates, and mark the shared field."""
    matrix = np.vstack([matrix, [0, 0, 1]])[:3]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    return (cv2.warpPerspective(gray, matrix, size, flags=flags),
            cv2.warpPerspective(np.ones_like(gray), matrix, size, flags=flags).astype(bool))


def agreement(query, ref, matrix):
    aligned, shared = under(ref.gray, matrix, query.rgb.size)
    overlap = float(shared.mean())
    if overlap < 0.15:
        return overlap, None
    x, y = query.gray[shared], aligned[shared]
    if min(x.std(), y.std()) < 5:
        return overlap, None
    return overlap, float(np.corrcoef(x, y)[0, 1])


def blur(gray, sigma):
    return cv2.GaussianBlur(gray, (0, 0), sigma) if sigma else gray


def matching_detail(query, ref, matrix, scale):
    """The share of the detailed parts that agree, at the sharpness of the blurrier picture."""
    left = blur(query.gray, 0.5 / scale if scale < 0.8 else 0)
    aligned, shared = under(blur(ref.gray, scale / 2 if scale > 1.2 else 0), matrix, query.rgb.size)
    height, width = shared.shape
    window = int(min(max(15, max(width, height) / 40, 10 / scale), min(width, height) / 3)) | 1

    def mean(values):
        return cv2.boxFilter(values * shared, -1, (window, window)) / filled

    filled = np.maximum(cv2.boxFilter(shared.astype(np.float32), -1, (window, window)), 1e-3)
    best = 0
    # A light blur on both sides hides compression noise. On one side, it makes up for a picture that is out of focus.
    for soften in [(0, 0), (1, 1), (0, 2), (2, 0)]:
        x, y = [blur(gray, sigma).astype(np.float32) for gray, sigma in zip((left, aligned), soften)]
        mx, my = mean(x), mean(y)
        vx, vy = mean(x * x) - mx * mx, mean(y * y) - my * my
        detailed = shared & (filled > 0.6) & (np.minimum(vx, vy) > 40)
        if detailed.sum() > 100:
            alike = (mean(x * y) - mx * my)[detailed] >= 0.8 * np.sqrt((vx * vy)[detailed])
            best = max(best, float(alike.mean()))
    return best


def fit(query, ref, src, dst, perspective):
    """A crop only needs scale, turn and shift. A stretched picture or a photo of one needs perspective."""
    result = dict(pairs=len(src))
    if len(src) < 10:
        return result
    if perspective:
        matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3)
    else:
        matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if matrix is None or not np.isfinite(matrix).all():
        return result
    matrix = np.vstack([matrix, [0, 0, 1]])[:3]
    aligned = src[mask.ravel() == 1]
    inliers = len(aligned)
    coverage = cv2.contourArea(cv2.convexHull(aligned)) / query.gray.size if inliers else 0
    result.update(inliers=inliers, coverage=round(coverage, 4))
    if inliers < 10 or inliers / len(src) < 0.5 or coverage < 0.06:
        return result
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * query.rgb.size
    box = np.column_stack([corners, np.ones(4)]) @ matrix.T
    depth = matrix[2] @ [*aligned.mean(axis=0), 1]
    zoom = np.linalg.det(matrix) / depth ** 3
    if zoom <= 0 or (box[:, 2] / depth).min() < 0.1:
        return result
    overlap, corr = agreement(query, ref, matrix)
    result.update(overlap=round(overlap, 4), correlation=None if corr is None else round(corr, 4))
    if corr is None:
        return result
    detail = matching_detail(query, ref, matrix, zoom ** 0.5)
    result.update(detail=round(detail, 4))
    if detail >= 0.8:
        corners = box[:, :2] / box[:, 2:]
        shown = cv2.fillConvexPoly(np.zeros_like(ref.gray), corners.round().astype(np.int32), 1)
        result.update(verdict="visual_overlap", referenceShare=round(float(shown.mean()), 4),
                      footprint=(corners / ref.rgb.size).round(5).tolist())
    return result


def compare(query, ref):
    result = dict(verdict="inconclusive", inliers=0, pairs=0, correlation=None,
                  footprint=None, referenceShare=None, coverage=0, overlap=0, detail=None, mirrored=False)
    if query.digest == ref.digest:
        return dict(result, verdict="identical_bytes", correlation=1, overlap=1, detail=1, referenceShare=1,
                    footprint=[[0, 0], [1, 0], [1, 1], [0, 1]])
    attempts = []
    for mirrored in (False, True):
        photo = query.mirrored if mirrored else query
        src, dst = pair(photo, ref)
        for perspective in (False, True):
            attempts.append(dict(result, **fit(photo, ref, src, dst, perspective), mirrored=mirrored))
            if attempts[-1]["verdict"] == "visual_overlap":
                return attempts[-1]
    return attempts[0]


def evidence(query, ref, result, path):
    page = Image.new("RGB", (1400, 650), "#101d34")
    draw = ImageDraw.Draw(page)
    corners = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    footprint = np.float32(result["footprint"])
    # Where the reference lies in the query, which shows the picture inside a screenshot.
    within = cv2.perspectiveTransform(corners[None], cv2.getPerspectiveTransform(footprint, corners))[0]
    sides = [(query.mirrored, "QUERY, MIRRORED", within) if result["mirrored"] else (query, "QUERY", within),
             (ref, "REFERENCE", footprint)]
    for i, (photo, title, outline) in enumerate(sides):
        x = 36 + 688 * i
        draw.text((x, 25), title, font_size=24, fill="white")
        img = ImageOps.contain(photo.rgb, (640, 475))
        origin = (x + (640 - img.width) // 2, 78 + (475 - img.height) // 2)
        page.paste(img, origin)
        layer = Image.new("RGBA", img.size)
        points = [tuple(p) for p in (outline * img.size).tolist()]
        ImageDraw.Draw(layer).line([*points, points[0]], fill="#28ffbf", width=5)
        page.paste(layer, origin, layer)
        draw.text((x, 575), "SHA-256  " + photo.digest[:16], font_size=19, fill="#c0cffc")
    draw.text((36, 610), result["verdict"].replace("_", " ").upper(),
              font_size=23, fill="#28ffbf")
    with open(path, "xb") as stream:
        page.save(stream, format="PNG")
