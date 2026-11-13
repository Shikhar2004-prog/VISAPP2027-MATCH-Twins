"""Parallel range download of the remainder of GQA images.zip (resumes from current size)."""
import os, requests, concurrent.futures as cf
URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip"
OUT = "/storage/shikhar/visapp_pos/data/raw/images.zip"
TOTAL = 21817965542
START_F = OUT + ".start"
if not os.path.exists(START_F):
    open(START_F, "w").write(str(os.path.getsize(OUT)))
start = int(open(START_F).read())
N = 16
step = (TOTAL - start + N - 1) // N
parts = [(i, start + i * step, min(TOTAL - 1, start + (i + 1) * step - 1)) for i in range(N)]


def get(p):
    i, a, b = p
    fn = f"{OUT}.part{i}"
    for attempt in range(2000):
        have = os.path.getsize(fn) if os.path.exists(fn) else 0
        if a + have > b:
            return i
        try:
            with requests.get(URL, headers={"Range": f"bytes={a + have}-{b}"}, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(fn, "ab") as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch)
        except Exception as e:
            print("retry", i, e, flush=True)
            import time
            time.sleep(10 + 5 * min(attempt, 10))
    return i


with cf.ThreadPoolExecutor(N) as ex:
    for i in ex.map(get, parts):
        print("part done", i, flush=True)
assert os.path.getsize(OUT) == start
with open(OUT, "ab") as f:
    for i, a, b in parts:
        fn = f"{OUT}.part{i}"
        assert os.path.getsize(fn) == b - a + 1, (i, os.path.getsize(fn), b - a + 1)
        with open(fn, "rb") as g:
            while True:
                buf = g.read(1 << 26)
                if not buf:
                    break
                f.write(buf)
        os.remove(fn)
print("SIZE", os.path.getsize(OUT), "expected", TOTAL, flush=True)
