"""Shared utilities: paths, answer normalisation, evidence/twin masks, masking operators."""
import os, re, json, numpy as np, cv2
from PIL import Image

ROOT = "/storage/shikhar/visapp_pos"
RAW = f"{ROOT}/data/raw"
PROC = f"{ROOT}/data/proc"
RES = f"{ROOT}/results"
GQA_IMG = f"{RAW}/gqa_images/images"
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

# ------------------------------------------------------------------ answers
_ART = {"a", "an", "the"}
_NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def norm(s):
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    toks = [_NUM.get(t, t) for t in s.split() if t not in _ART]
    return " ".join(toks)


def correct(pred, gold):
    p, g = norm(pred), norm(gold)
    if p == g:
        return 1
    # tolerate "yes, ..." style or plural
    return int(p.split(" ")[:1] == g.split(" ")[:1] and len(g.split()) == 1 and p.rstrip("s") == g.rstrip("s"))


def answer_variants(a):
    v = {a, a.capitalize(), a.lower()}
    return sorted(v)


# ------------------------------------------------------------------ masks
def boxes_to_mask(boxes, W, H):
    m = np.zeros((H, W), np.uint8)
    for (x, y, w, h) in boxes:
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(W, int(x + w)), min(H, int(y + h))
        m[y0:y1, x0:x1] = 1
    return m


def shift_mask(m, dx, dy):
    H, W = m.shape
    out = np.zeros_like(m)
    ys, xs = np.nonzero(m)
    ys2, xs2 = ys + dy, xs + dx
    ok = (ys2 >= 0) & (ys2 < H) & (xs2 >= 0) & (xs2 < W)
    out[ys2[ok], xs2[ok]] = 1
    return out


def find_twins(m, forbid, K, rng, max_overlap=0.10, tries=400):
    """Translate evidence mask m to K locations that (i) stay fully inside the image,
    (ii) overlap the forbidden (task-relevant) region by <= max_overlap of the mask area,
    (iii) are mutually distinct. Returns list of (dx,dy)."""
    H, W = m.shape
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return []
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    area = len(xs)
    out = []
    for _ in range(tries):
        dx = int(rng.integers(-x0, W - x1))
        dy = int(rng.integers(-y0, H - y1))
        if abs(dx) < (x1 - x0) * 0.5 and abs(dy) < (y1 - y0) * 0.5:
            continue
        ov = forbid[ys + dy, xs + dx].sum() / area
        if ov <= max_overlap and all(abs(dx - a) + abs(dy - b) > 8 for a, b in out):
            out.append((dx, dy))
            if len(out) == K:
                break
    return out


# ------------------------------------------------------------------ operators
OPS = ["gray", "black", "blur", "noise", "inpaint"]


def apply_op(img, mask, op, seed=0):
    """img: PIL RGB; mask: HxW uint8 {0,1}. Returns PIL image with masked pixels removed by op."""
    a = np.asarray(img.convert("RGB")).copy()
    if mask is None or mask.sum() == 0:
        return Image.fromarray(a)
    mk = mask.astype(bool)
    if op == "gray":
        a[mk] = 127
    elif op == "black":
        a[mk] = 0
    elif op == "blur":
        k = int(max(a.shape[:2]) * 0.12) | 1
        b = cv2.GaussianBlur(a, (k, k), 0)
        b = cv2.GaussianBlur(b, (k, k), 0)
        a[mk] = b[mk]
    elif op == "noise":
        r = np.random.default_rng(seed)
        a[mk] = r.integers(0, 256, size=(mk.sum(), 3), dtype=np.uint8)
    elif op == "inpaint":
        H, W = mk.shape
        s = 512 / max(H, W)
        if s < 1:
            small = cv2.resize(a, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
            sm = cv2.resize(mask, (int(W * s), int(H * s)), interpolation=cv2.INTER_NEAREST)
            sm = cv2.dilate(sm, np.ones((3, 3), np.uint8))
            ip = cv2.inpaint(small, sm, 5, cv2.INPAINT_TELEA)
            ip = cv2.resize(ip, (W, H), interpolation=cv2.INTER_LINEAR)
        else:
            ip = cv2.inpaint(a, cv2.dilate(mask, np.ones((3, 3), np.uint8)), 5, cv2.INPAINT_TELEA)
        a[mk] = ip[mk]
    else:
        raise ValueError(op)
    return Image.fromarray(a)


def full_mask(img):
    W, H = img.size
    return np.ones((H, W), np.uint8)


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def save_jsonl(rows, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
