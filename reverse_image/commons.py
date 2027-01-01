"""An article supplies the candidate set. Only public titles and media URLs go out."""
import json
import time
import re
from html import unescape
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit, quote
from urllib.request import build_opener, Request, HTTPRedirectHandler

from .match import MAX_BYTES

AGENT = "ReverseImageCLI/1.1 (https://github.com/deepsearchapp/reverse-image-cli)"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def refused(url, status):
    reason = "a proxy blocked the request" if status == 403 else f"the proxy answered HTTP {status}"
    return ValueError(f"Could not reach {urlsplit(url).netloc}: {reason}")


def fetch(url, limit):
    request = Request(url, headers={"User-Agent": AGENT})
    try:
        with build_opener(NoRedirect()).open(request, timeout=15) as response:
            data = response.read(limit + 1)
    except HTTPError as exc:
        # Some proxies answer in place of a site that they block.
        if exc.code == 403 and any(name in exc.headers for name in ("x-deny-reason", "x-proxy-error")):
            raise refused(url, 403) from exc
        raise
    except (OSError, HTTPException) as exc:
        status = re.search(r"Tunnel connection failed: (\d+)", str(exc))
        if status:
            raise refused(url, int(status[1])) from exc
        raise ValueError("Could not reach Wikimedia. Check the connection and try again") from exc
    if len(data) > limit:
        raise ValueError("Response too large")
    return data


def allowed(url):
    parts = urlsplit(url)
    return (parts.scheme == "https" and
            parts.netloc in {"upload.wikimedia.org", "thumb.wikimedia.org"} and
            parts.path.startswith("/wikipedia/commons/") and
            all(32 < ord(c) < 127 and c != chr(92) for c in url))


def thumbnail(url):
    if not allowed(url):
        raise ValueError("Unexpected thumbnail host")
    time.sleep(0.5)
    return fetch(url, MAX_BYTES)


def plain(value, limit=200):
    """The visible text of a field that Commons writes in HTML. Lines and list entries are joined with semicolons."""
    value = re.sub(r"\s+", " ", value[:20_000])
    value = re.sub(r"<(\w+)\b[^<>]*display:\s*none[^<>]*>.*?</\1>", "", value, flags=re.I)
    value = re.sub(r"<(?:br|/li|/p|/div|/tr|/dd)\b[^<>]*>", "\n", value, flags=re.I)
    parts = [" ".join(unescape(part).split()) for part in re.sub(r"<[^<>]*>?", "", value).split("\n")]
    text = "; ".join(filter(None, parts))
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def catalog(title, limit):
    title = title.strip()
    if not 1 <= len(title) <= 180 or any(c in title for c in "|#\x1f") or not title.isprintable():
        raise ValueError("Supply one English Wikipedia article title")
    params = dict(action="query", format="json", formatversion=2, generator="images",
                  titles=title, redirects=1, gimlimit=50, prop="imageinfo",
                  iiprop="timestamp|url|extmetadata|mime",
                  iiextmetadatafilter="LicenseShortName|Artist", iiurlwidth=960)
    url = "https://en.wikipedia.org/w/api.php?" + urlencode(params)
    data = json.loads(fetch(url, 2_000_000))
    if "error" in data:
        # Wikipedia reports a failure, such as a server that is busy, with HTTP 200.
        error = data["error"]
        why = str(error.get("info") or error.get("code") or "no reason given")
        raise ValueError(f"Wikipedia could not answer: {why[:200]}")
    rows = []
    for page in data.get("query", {}).get("pages", []):
        if page.get("imagerepository") != "shared" or not page.get("imageinfo"):
            continue
        info = page["imageinfo"][0]
        thumb = info.get("thumburl", "")
        name = page["title"]
        if info.get("mime") != "image/jpeg" or not allowed(thumb) or not name.startswith("File:"):
            continue
        notes = {key: field.get("value") for key, field in info.get("extmetadata", {}).items()}
        rows.append(dict(label=name, thumbnail=thumb,
                         source="https://commons.wikimedia.org/wiki/" + quote(name.replace(" ", "_"), safe=":"),
                         fileVersionAt=info.get("timestamp"),
                         authorHint=plain(str(notes.get("Artist") or "")) or None,
                         licenseHint=notes.get("LicenseShortName")))
    if not rows:
        raise ValueError("No usable shared JPEGs in the first 50 images. Check the article title")
    terms = set(re.findall(r"\w+", title.casefold()))

    def priority(row):
        words = set(re.findall(r"\w+", row["label"][5:].casefold()))
        return (-len(terms & words), row["label"])

    return dict(article="https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
                moreAvailable="continue" in data or len(rows) > limit,
                references=sorted(rows, key=priority)[:limit])
