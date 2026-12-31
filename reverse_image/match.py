"""Require both geometric consensus and independent pixel agreement."""
import hashlib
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
            image = ImageOps.exif_transpose(src)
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
        self.gray = np.array(self.rgb.convert("L"))
        self.points, self.desc = cv2.SIFT_create(nfeatures=1800).detectAndCompute(self.gray, None)

    def info(self):
        return dict(sha256=self.digest, size=self.original, analysisSize=list(self.rgb.size))


def nearest(left, right):
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(left, right, k=2)
    return {a.queryIdx: a.trainIdx for a, b in pairs if a.distance < 0.75 * b.distance}


def agreement(query, ref, matrix):
    # Sample the reference in query coordinates. Count only the shared field.
    shape = query.rgb.size
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    aligned = cv2.warpAffine(ref.gray, matrix, shape, flags=flags)
    mask = cv2.warpAffine(np.ones_like(ref.gray), matrix, shape, flags=flags).astype(bool)
    overlap = float(mask.mean())
    if overlap < 0.15:
        return overlap, None
    x, y = query.gray[mask], aligned[mask]
    if min(x.std(), y.std()) < 5:
        return overlap, None
    return overlap, float(np.corrcoef(x, y)[0, 1])


def compare(query, ref):
    result = dict(verdict="inconclusive", inliers=0, pairs=0, correlation=None,
                  footprint=None, coverage=0, overlap=0)
    if query.digest == ref.digest:
        return dict(result, verdict="identical_bytes", correlation=1, overlap=1,
                    footprint=[[0, 0], [1, 0], [1, 1], [0, 1]])
    if min(len(query.points), len(ref.points)) < 10:
        return result
    forward = nearest(query.desc, ref.desc)
    back = nearest(ref.desc, query.desc)
    pairs = [(query.points[i].pt, ref.points[j].pt)
             for i, j in forward.items() if back.get(j) == i]
    result["pairs"] = len(pairs)
    if len(pairs) < 10:
        return result
    src, dst = np.float32(pairs).transpose(1, 0, 2).copy()
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=3)
    if matrix is None or not np.isfinite(matrix).all():
        return result
    inliers = int(mask.sum())
    area = cv2.contourArea(cv2.convexHull(src[mask.ravel() == 1]))
    coverage = area / query.gray.size
    result.update(inliers=inliers, coverage=round(coverage, 4))
    if inliers < 10 or inliers / len(pairs) < 0.5 or coverage < 0.06:
        return result
    overlap, corr = agreement(query, ref, matrix)
    result.update(overlap=round(overlap, 4),
                  correlation=None if corr is None else round(corr, 4))
    if corr is not None and corr >= 0.85:
        corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * query.rgb.size
        box = (corners @ matrix[:, :2].T + matrix[:, 2]) / ref.rgb.size
        result.update(verdict="visual_overlap", footprint=box.round(5).tolist())
    return result


def evidence(query, ref, result, path):
    page = Image.new("RGB", (1400, 650), "#101d34")
    draw = ImageDraw.Draw(page)
    for i, (photo, title) in enumerate([(query, "QUERY"), (ref, "REFERENCE")]):
        x = 36 + 688 * i
        draw.text((x, 25), title, font_size=24, fill="white")
        img = ImageOps.contain(photo.rgb, (640, 475))
        origin = (x + (640 - img.width) // 2, 78 + (475 - img.height) // 2)
        page.paste(img, origin)
        if i:
            points = np.array(result["footprint"]) * img.size
            layer = Image.new("RGBA", img.size)
            ImageDraw.Draw(layer).line([tuple(p) for p in [*points, points[0]]],
                                       fill="#28ffbf", width=5)
            page.paste(layer, origin, layer)
        draw.text((x, 575), "SHA-256  " + photo.digest[:16], font_size=19, fill="#c0cffc")
    draw.text((36, 610), result["verdict"].replace("_", " ").upper(),
              font_size=23, fill="#28ffbf")
    with open(path, "xb") as stream:
        page.save(stream, format="PNG")
