from datetime import datetime, timezone
import io
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import warnings
import cv2
import numpy as np
from PIL import Image

warnings.filterwarnings("ignore", message="Truncated File Read")
cv2.ocl.setUseOpenCL(False)

orb = cv2.ORB_create(nfeatures=1200)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
IMAGES_DIR = Path(__file__).resolve().parent / "images"


def get_gmt_timestamp():
    return datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")


def build_headers(url, include_if_modified=True):
    host = urlparse(url).netloc
    headers = {
        "Host": host,
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:161.0) Gecko/20100101 Firefox/161.0",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Alt-Used": host,
        "Connection": "keep-alive",
        "Cookie": "__cf_bm=None",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Priority": "u=0, i",
        "TE": "trailers",
    }
    if include_if_modified:
        headers["If-Modified-Since"] = get_gmt_timestamp()
    return headers


def download_image_bytes(url, timeout=15):
    req = Request(url, headers=build_headers(url, include_if_modified=True), method="GET")
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except HTTPError as exc:
        if exc.code == 304:
            retry_req = Request(
                url,
                headers=build_headers(url, include_if_modified=False),
                method="GET",
            )
            try:
                with urlopen(retry_req, timeout=timeout) as resp:
                    return resp.read()
            except (HTTPError, URLError):
                return None
        return None
    except URLError:
        return None


def decode_best_frame(raw_bytes):
    """Picks the highest-detail frame so animated WebP/GIF decoys are bypassed."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            n_frames = getattr(pil_img, "n_frames", 1)
            if n_frames > 1:
                best_bgr = None
                best_std = -1.0
                for idx in range(min(n_frames, 12)):
                    pil_img.seek(idx)
                    rgb = np.array(pil_img.convert("RGB"))
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    std = float(np.std(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
                    if std > best_std:
                        best_std = std
                        best_bgr = bgr
                return best_bgr
    except Exception:
        pass

    return cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)


def compute_phash(img_bgr, hash_size=8, highfreq_factor=4):
    size = hash_size * highfreq_factor
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    dct_low = dct[:hash_size, :hash_size]
    return (dct_low > np.median(dct_low[1:, 1:])).flatten()


def compute_dhash(img_bgr, hash_size=8):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (resized[:, 1:] > resized[:, :-1]).flatten()


def hamming_distance(bits_a, bits_b):
    return int(np.count_nonzero(bits_a != bits_b))


def preprocess_gray(img_bgr, max_side=900):
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        img_bgr = cv2.resize(
            img_bgr,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def has_enough_detail(img_bgr, min_std=18.0):
    return float(np.std(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))) >= min_std


def is_dark_screen_photo(img_bgr):
    gray = preprocess_gray(img_bgr, max_side=640)
    return float(np.mean(gray < 60)) > 0.45 and float(cv2.Laplacian(gray, cv2.CV_64F).var()) > 120.0


def count_geometric_inliers(target_kp, target_desc, ref_kp, ref_desc):
    if target_desc is None or ref_desc is None or len(target_desc) < 10 or len(ref_desc) < 10:
        return 0

    pairs = matcher.knnMatch(target_desc, ref_desc, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 10:
        return len(good)

    src_pts = np.float32([target_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([ref_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    return int(mask.ravel().sum()) if mask is not None else 0


def load_image(image_input):
    if isinstance(image_input, str) and image_input.startswith(("http://", "https://")):
        raw_bytes = download_image_bytes(image_input)
        return (decode_best_frame(raw_bytes), None) if raw_bytes is not None else (None, None)

    if isinstance(image_input, (bytes, bytearray)):
        return decode_best_frame(bytes(image_input)), None

    path = Path(image_input)
    if not path.exists():
        return None, None
    return decode_best_frame(path.read_bytes()), path.resolve()


def list_images():
    if not IMAGES_DIR.exists():
        return []
    return sorted(
        p for p in IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def is_scam(
    image_input,
    phash_max_dist=10,
    dhash_max_dist=10,
    orb_min_inliers=18,
    orb_screen_min_inliers=13,
):
    img_bgr, target_path = load_image(image_input)
    if img_bgr is None or not has_enough_detail(img_bgr):
        return False

    target_phash = compute_phash(img_bgr)
    target_dhash = compute_dhash(img_bgr)
    target_kp, target_desc = orb.detectAndCompute(preprocess_gray(img_bgr), None)
    needed_inliers = orb_screen_min_inliers if is_dark_screen_photo(img_bgr) else orb_min_inliers

    for sample in list_images():
        if target_path is not None and sample.resolve() == target_path:
            continue

        ref_bgr = decode_best_frame(sample.read_bytes())
        if ref_bgr is None or not has_enough_detail(ref_bgr):
            continue

        if (
            hamming_distance(target_phash, compute_phash(ref_bgr)) <= phash_max_dist
            or hamming_distance(target_dhash, compute_dhash(ref_bgr)) <= dhash_max_dist
        ):
            return True

        ref_kp, ref_desc = orb.detectAndCompute(preprocess_gray(ref_bgr), None)
        if count_geometric_inliers(target_kp, target_desc, ref_kp, ref_desc) >= needed_inliers:
            return True

    return False


if __name__ == "__main__":
    image_link = "https://media.discordapp.net/attachments/1510080945330589716/1572283624571543552/image.jpg?ex=6b2b4a7b&is=6b29f8fb&hm=92704e31db24211cfef64e29267b5015d8f00ec09421680d09169f5098e6266e&format=webp&width=509&height=640"

    if is_scam(image_link):
        print("BAN")
    else:
        print("NO BAN")