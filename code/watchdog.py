"""Watchdog for the experiment queues (runs every 120 s in tmux window `watchdog`).
 - crash:  job ended and its log contains a Traceback -> retry once (front of a compatible queue); 2nd crash -> NEEDS_FIX
 - hang:   running job whose log has not changed for HANG_MIN minutes -> kill it (worker moves on) and requeue (probes resume)
 - idle:   empty queue -> steal the last job of the longest compatible queue
 - sync:   after new completions, run code/sync_github.sh (at most every 10 min)
All actions are appended to logs/watchdog.log (one line per action)."""
import os, re, json, time, subprocess, fcntl, datetime
R = "/storage/shikhar/visapp_pos"
L, Q = f"{R}/logs", f"{R}/queue"
STATE = f"{R}/logs/watchdog_state.json"
HANG_MIN = 45
BIG = re.compile(r"internvl3_8b|qwen3vl8b|qwen25vl7b|llavaov7b")
BIG_OK = {"gpu4", "gpu4b", "gpu5", "gpu5b", "gpu5c"}          # queues whose GPU has room for 7-8B models
if os.path.exists(STATE):
    st = json.load(open(STATE))
else:  # first start: everything that already ended was handled manually
    _wl = open(f"{L}/worker.log").read().splitlines()
    _e = [l for l in _wl if " END(" in l]
    st = {"handled": _e, "retries": {}, "last_sync": time.time(), "n_end": len(_e)}


def log(msg):
    line = f"{datetime.datetime.now():%m-%d %H:%M} {msg}"
    open(f"{L}/watchdog.log", "a").write(line + "\n")
    print(line, flush=True)


def tag(cmd):
    return re.sub(r"[ /]", "_", cmd)[:80]


def tag2(cmd):
    import hashlib
    return re.sub(r"[ /]", "_", cmd)[:60] + "_" + hashlib.md5(cmd.encode()).hexdigest()[:8]


def logpath(cmd):
    p2 = f"{L}/{tag2(cmd)}.log"
    return p2 if os.path.exists(p2) else f"{L}/{tag(cmd)}.log"


def qfiles():
    return {os.path.basename(p)[:-4]: p for p in sorted(os.listdir(Q)) for p in [f"{Q}/{p}"] if p.endswith(".txt")}


def with_lock(name, fn):
    with open(f"{Q}/{name}.txt.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        p = f"{Q}/{name}.txt"
        lines = [l for l in open(p).read().splitlines() if l.strip()] if os.path.exists(p) else []
        new = fn(lines)
        if new is not None:
            open(p, "w").write("".join(x + "\n" for x in new))
        fcntl.flock(lk, fcntl.LOCK_UN)


def queue_len(name):
    p = f"{Q}/{name}.txt"
    return len([l for l in open(p).read().splitlines() if l.strip()]) if os.path.exists(p) else 0


def big_ok(n):
    return n in BIG_OK or n in st.get("big_ok", [])


def movable(cmd):
    """only independent jobs may change queue: plain probes / grounding without a trained adapter"""
    if not cmd.startswith(("python 03_probe.py", "python 05_ground.py")):
        return False
    m = re.search(r"--adapter (\S+)", cmd)
    return m is None or os.path.exists(os.path.join(m.group(1), "adapter_model.safetensors"))


def compatible(cmd):
    names = [n for n in qfiles()]
    return [n for n in names if (not BIG.search(cmd)) or big_ok(n)]


def push_front(cmd):
    tgt = min(compatible(cmd), key=queue_len)
    with_lock(tgt, lambda lines: [cmd] + lines)
    return tgt


def running_cmds():
    out = subprocess.run(["ps", "-eo", "pid,etimes,args"], capture_output=True, text=True).stdout.splitlines()
    res = []
    for l in out:
        m = re.match(r"\s*(\d+)\s+(\d+)\s+(python (0\d_\w+\.py .*)|bash (eval_adapter\.sh .*|sweep_dev\.sh .*))$", l)
        if m:
            res.append((int(m.group(1)), int(m.group(2)), m.group(3)))
    return res


ALLOWED_GPUS = [2, 3, 4, 5, 6, 7]   # never 0/1 (root vLLM)
MIN_FREE_MB, BIG_FREE_MB, MAX_OURS = 24000, 30000, 3


def gpu_free():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.splitlines()
    return {int(a): int(c) - int(b) for a, b, c in (l.split(", ") for l in out)}


def our_workers():
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
    cnt = {}
    for l in out:
        m = re.match(r"bash \S*worker(?:_v2)?\.sh (\d+)", l)
        if m:
            cnt[int(m.group(1))] = cnt.get(int(m.group(1)), 0) + 1
    return cnt


def claim_free_gpus():
    free, ours = gpu_free(), our_workers()
    cand = st.setdefault("free_seen", {})
    for g in ALLOWED_GPUS:
        f = free.get(g, 0)
        if f >= MIN_FREE_MB and ours.get(g, 0) < MAX_OURS:
            cand[str(g)] = cand.get(str(g), 0) + 1
        else:
            cand[str(g)] = 0
    for g in ALLOWED_GPUS:
        if cand[str(g)] >= 2:                       # free on two consecutive checks
            k = len([n for n in qfiles() if n.startswith(f"gpu{g}x")]) + 1
            name = f"gpu{g}x{k}"
            open(f"{Q}/{name}.txt", "a").close()
            if free[g] >= BIG_FREE_MB:
                st.setdefault("big_ok", []).append(name)
            subprocess.run(["tmux", "new-window", "-d", "-t", "pos", "-n", f"w{name}"])
            subprocess.run(["tmux", "send-keys", "-t", f"pos:w{name}", f"bash {R}/code/worker_v2.sh {g} {name}", "Enter"])
            cand[str(g)] = 0
            log(f"NEWGPU: GPU{g} has {free[g] / 1000:.0f} GB free -> started worker {name}"
                + (" (7-8B allowed)" if name in st.get("big_ok", []) else ""))
            return                                   # at most one new worker per cycle


def busy_queues():
    """queues whose worker is currently running a job (worker has a child other than sleep)"""
    out = subprocess.run(["ps", "-eo", "pid,ppid,args"], capture_output=True, text=True).stdout.splitlines()[1:]
    procs = [(int(a), int(b), c) for a, b, c in (l.strip().split(None, 2) for l in out if len(l.split(None, 2)) == 3)]
    workers = {}
    for pid, ppid, args in procs:
        m = re.match(r"bash \S*worker(?:_v2)?\.sh (\d+)(?: (\S+))?", args)
        if m:
            workers[pid] = m.group(2) or f"gpu{m.group(1)}"
    busy = set()
    for pid, ppid, args in procs:
        if ppid in workers and not args.startswith(("sleep", "flock")):
            busy.add(workers[ppid])
    return busy, set(workers.values())


def cycle():
    claim_free_gpus()
    wl = open(f"{L}/worker.log").read().splitlines() if os.path.exists(f"{L}/worker.log") else []
    ends = [l for l in wl if " END(" in l]
    # ---- crashes
    for l in ends:
        key = l
        if key in st["handled"]:
            continue
        st["handled"].append(key)
        cmd = l.split(": ", 1)[1]
        lp = logpath(cmd)
        if os.path.exists(lp) and "Traceback" in open(lp, errors="ignore").read():
            n = st["retries"].get(cmd, 0)
            err = [x for x in open(lp, errors="ignore").read().splitlines() if x.strip()][-1][:160]
            if n < 1:
                st["retries"][cmd] = n + 1
                os.rename(lp, lp + f".crash{n}")
                log(f"CRASH -> RETRY on {push_front(cmd)}: {cmd} | {err}")
            else:
                log(f"CRASH -> NEEDS_FIX: {cmd} | {err}")
    # ---- hangs (no log progress for HANG_MIN minutes)
    for pid, et, cmd in running_cmds():
        lp = logpath(cmd)
        if et > HANG_MIN * 60 and os.path.exists(lp) and time.time() - os.path.getmtime(lp) > HANG_MIN * 60:
            subprocess.run(["pkill", "-TERM", "-P", str(pid)]); subprocess.run(["kill", "-TERM", str(pid)])
            log(f"HANG ({HANG_MIN} min no log progress) -> killed pid {pid}, requeued on {push_front(cmd)}: {cmd}")
    # ---- idle queues: steal from the longest compatible queue
    names = list(qfiles())
    for n in names:
        if queue_len(n) > 0:
            continue
        busy, alive = busy_queues()
        if n not in alive or n in busy:
            continue                      # only feed queues whose worker exists and is idle
        gm = re.match(r"gpu(\d)", n)
        if gm and gpu_free().get(int(gm.group(1)), 0) < 14000:
            continue                      # not enough free memory on that GPU
        donors = sorted([d for d in names if d != n and (queue_len(d) > 1 or (queue_len(d) == 1 and d in busy))],
                        key=queue_len, reverse=True)
        for d in donors:
            moved = []
            def take(lines):
                for i in range(len(lines) - 1, -1, -1):
                    if not movable(lines[i]):
                        continue
                    if (not BIG.search(lines[i])) or big_ok(n):
                        moved.append(lines.pop(i)); return lines
                return None
            with_lock(d, take)
            if moved:
                with_lock(n, lambda lines: lines + moved)
                log(f"BALANCE: moved '{moved[0]}' {d} -> {n}")
                break
    # ---- sync
    if len(ends) > st["n_end"] and time.time() - st["last_sync"] > 600:
        r = subprocess.run(["bash", f"{R}/code/sync_github.sh", f"Watchdog sync: {len(ends) - st['n_end']} new job(s) finished"],
                           capture_output=True, text=True)
        st["last_sync"] = time.time(); st["n_end"] = len(ends)
        log(f"SYNC {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-120:]}")
    remaining = sum(queue_len(n) for n in names)
    if remaining == 0 and not running_cmds():
        log("ALLDONE: queues empty and nothing running")
    json.dump(st, open(STATE, "w"))


if __name__ == "__main__":
    # first start: mark already-known crashes as handled except the ones not yet retried
    while True:
        try:
            cycle()
        except Exception as e:
            log(f"WATCHDOG-ERROR {type(e).__name__}: {e}")
        time.sleep(120)
