![Reverse Image CLI: a lighthouse puzzle with one piece taken out](art/cover.jpg)

# Reverse Image CLI

Given a crop and a handful of possible sources, which image contains it? Reverse Image CLI aligns the crop with each candidate, checks the pixels, and draws its outline on the best match. Run it on local files or supply a landmark name to check photos from Wikimedia Commons.

Free to run. No API keys. The query image stays local.

## Try a case

Use Python 3.10+ with pip and Git. Installation downloads the image libraries. The demo itself works offline.

```sh
git clone --depth 1 --branch v1.3.0 https://github.com/deepsearchapp/reverse-image-cli.git
cd reverse-image-cli
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
reverse-image demo --proof lighthouse.png
reverse-image demo --json
```

On Windows use `py -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell. You can also install the wheel from [Releases](https://github.com/deepsearchapp/reverse-image-cli/releases/tag/v1.3.0) with pip. Use `python -m reverse_image` in place of `reverse-image` if needed.

To give it to your agent as a skill, run `npx skills add deepsearchapp/reverse-image-cli` in your project.

The demo draws two fictional harbor prints, cuts 504 × 420 pixels from one, resizes to 378 × 315 and saves the crop in memory as a JPEG. Both pictures have a lighthouse. Look for `west.png` with `visual_overlap` and `east.png` with `inconclusive`. Open lighthouse.png to inspect the outline. Use a fresh filename each time.

![lighthouse.png from the demo: the crop at left, and its outline on the full print at right](art/demo.jpg)

## Check your own sources

```sh
reverse-image compare clipping.jpg poster.png postcard.jpg --proof comparison.png --json
```

Put the smaller crop first, then 1–50 local reference files. The first picture can also be a screenshot, a mirrored or stretched copy, or a photo of a print. The PNG shows the query, the top match, the outline of each in the other, and short fingerprints for both. The command only writes it when a match passes and the destination does not exist. It never uploads files. Inputs are static JPEG, PNG or WebP, up to 16 MiB and 25 megapixels each, at least 32 pixels per side. Transparent areas are flattened on white. Use trusted files and keep the image libraries updated.

## Test a landmark lead

```sh
reverse-image landmark "Tower Bridge" --limit 3
reverse-image landmark "Tower Bridge" --query clipping.jpg --limit 3 --json
```

The first command lists public file pages. The second compares the photo locally with their thumbnails. Try saving a listed Commons photo, cropping a detailed section and using that as clipping.jpg. The author and license come from the file page. Check that page and its version history before reusing anything.

Use an English Wikipedia article title. The CLI asks the English Wikipedia API for up to 50 images on that page, keeps shared Commons JPEGs and prioritizes filenames containing words from the title. It selects at most 5 by default (1–10). Articles may contain unrelated illustrations. Redirects, missing articles, network outages, rate limits and changes to the selection can affect results. Respect Wikimedia limits and stop on throttling.

Only this command uses the network at runtime. Wikimedia receives the title, public thumbnail requests if comparing, IP address and normal request headers. The CLI sends no query file, filename, digest, features or metadata. It keeps no media cache. A proxy in `HTTPS_PROXY` is used automatically. If your network or cloud session only allows certain sites, allow `en.wikipedia.org`, and for comparisons also `thumb.wikimedia.org` and `upload.wikimedia.org`. The report can expose reference filenames, hashes and research interests. A proof PNG contains visible copies of both images. Review these before sharing.

## Read the evidence

- `identical_bytes` means equal SHA-256 digests of the input files. For Commons the file compared is the downloaded thumbnail.
- `visual_overlap` means features align and grayscale pixels agree. Check the outline yourself. Different shots of a static scene can align, and so can two items with the same printed picture, map or template.
- `inconclusive` leaves the question open. Small patches, flat graphics, heavy edits and different camera angles can defeat alignment.

This searches a bounded set of references. It cannot infer an unknown landmark, identify a person, search the whole web, or establish who created a picture, where it was taken or which copy came first. The Commons timestamp is for a file version. Author and license hints need review on the file page.

### Method and JSON contract

After EXIF orientation and downscaling the long edge to at most 1200 px, the matcher takes up to 3,000 SIFT features from all parts of each picture and pairs their descriptors in both directions with a 0.75 distance ratio. RANSAC estimates scale, rotation and translation with a 3 px tolerance. If the pictures don't match that way, it tries perspective, then both again with the query mirrored. At least 10 inliers must account for at least half the pairs and span 6% of the query by convex hull. The aligned area must cover 15% of the query with sufficient contrast on both sides. In 80% of its detailed parts, the pixels around each point must agree (local correlation of 0.8) once both pictures have the same sharpness or a light blur. A brightness pattern that agrees overall, such as a light building under a dark sky, isn't enough. These are heuristic gates. They measure pixel agreement, never a probability of provenance.

Append `--json` to any command. Schema version 1 returns one object on stdout.

| Field | Meaning |
| --- | --- |
| `status` | Exit 0 for complete, 1 for partial with skipped references, 2 for error including zero usable references. A complete comparison can be entirely inconclusive. |
| `query`, `results[]` | Full SHA-256, oriented size and analysis size in width × height. Results rank equal bytes first, then visual overlap, then inconclusive, breaking ties by inlier count. Local index is zero-based in argument order. |
| `pairs`, `inliers`, `coverage` | Mutual pairs, geometrically consistent pairs, and fraction of query spanned. Zero when skipped. |
| `overlap`, `correlation`, `detail` | Shared fraction of query, grayscale agreement, and fraction of the detailed parts that agree. Zero overlap and null for the others if alignment was skipped. Equal bytes short-circuit with all set to one. |
| `referenceShare` | Fraction of the reference that the query shows, such as 0.45 for a crop of a bit less than half a photo. Null for inconclusive. |
| `mirrored` | Whether the query matches after flipping it left to right. |
| `footprint` | Projected corners of the query, flipped first if `mirrored`, clockwise from top left in reference width/height units, possibly outside 0–1. Null for inconclusive. |
| `references[]` | Catalog mode only. Source file link, thumbnail, fileVersionAt, authorHint and licenseHint also accompany live comparison rows. The author is plain text of up to 200 characters, or null if the file page doesn't give one. It can name several people, such as an artist and a photographer. |
| `failures[]`, `proofWritten` | Skipped references with the reason, and whether a new comparison PNG was written. If it could not be written, `status` is error and `results` are still included. Check status before using any output. |

## Development

Run `python -m unittest discover -s tests -v` after installation. The suite mocks network access. See [SKILL.md](SKILL.md) for the agent workflow.

MIT for this code and the original demo drawings. Dependencies install separately under their own licenses (NumPy, Pillow, OpenCV and the headless wheel's third-party components). Wikimedia and user images retain their respective rights. No third-party photos are bundled.
