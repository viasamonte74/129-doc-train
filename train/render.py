"""Render PDF pages to images, in many slightly different ways.

The arena scores each page twice ("twins": same source, another render) and its renderer is not published,
so training sees a new render of the page every time, and evaluation uses two fixed renders (A and B)."""
import io, os, random
import pypdfium2 as pdfium
from PIL import Image, ImageFilter
from common import MAX_SIDE, MAX_PIXELS


def render_page(pdf_path, page_no, long_side=MAX_SIDE, smooth=True, gray=False):
    """page_no counts from 1. The long side is capped by the arena limits."""
    doc = pdfium.PdfDocument(pdf_path)
    try:
        page = doc[page_no - 1]
        w, h = page.get_size()
        s = min(long_side / max(w, h), (MAX_PIXELS / (w * h)) ** 0.5)
        kw = {} if smooth else {"no_smoothtext": True, "no_smoothimage": True, "no_smoothpath": True}
        im = page.render(scale=s, grayscale=gray, **kw).to_pil().convert("RGB")
    finally:
        doc.close()
    return im


def _jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def damage(im, rng, strength=1.0):
    """Scan-like damage: small rotation, blur, noise, contrast loss, JPEG artefacts."""
    import numpy as np
    if rng.random() < 0.4 * strength:
        im = im.rotate(rng.uniform(-1.2, 1.2), resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    if rng.random() < 0.4 * strength:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    if rng.random() < 0.4 * strength:
        a = np.asarray(im).astype("float32")
        lo, hi = rng.uniform(0, 40), rng.uniform(215, 255)            # grey background, faded ink
        a = lo + a * (hi - lo) / 255.0 + np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(2, 8), a.shape)
        im = Image.fromarray(a.clip(0, 255).astype("uint8"))
    if rng.random() < 0.6 * strength:
        im = _jpeg(im, rng.randint(30, 80))
    return im


def train_render(pdf_path, page_no, rng, damage_p=0.35, scanned=False):
    """A random render for training."""
    long_side = rng.choice([1280, 1280, 1280, 1200, 1120, 1024, 960])
    im = render_page(pdf_path, page_no, long_side, smooth=rng.random() > 0.1, gray=rng.random() < 0.1)
    if rng.random() < damage_p:
        im = damage(im, rng, strength=0.5 if scanned else 1.0)       # receipts are already scans
    return im


def eval_render(pdf_path, page_no, variant="A"):
    """Two fixed renders for evaluation. A: clean, full size. B: the twin, smaller with mild scan damage."""
    if variant == "A":
        return render_page(pdf_path, page_no, 1280)
    rng = random.Random(f"{os.path.basename(pdf_path)}#{page_no}")
    im = render_page(pdf_path, page_no, 1100)
    im = im.rotate(rng.uniform(-0.6, 0.6), resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    return _jpeg(im.filter(ImageFilter.GaussianBlur(0.4)), 60)
