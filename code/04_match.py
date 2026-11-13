"""MATCH: Matched-Twin Counterfactual fine-tuning (and controlled baselines).

usage: python 04_match.py MODEL VARIANT [--steps S] [--bs B] [--lr LR] [--margin M] [--ld LD] [--lt LT]
VARIANT
  sft      : L = CE(y*|x)
  maskaug  : L = CE(y*|x) + lt*CE(y*|x_T)                    (twin-shaped masking augmentation only)
  cfunk    : L = CE(y*|x) + CE("unanswerable"|x_E) + CE(y*|x_rand)   (DeFacto-style counterfactual labels,
                                                                       unmatched random-rectangle control)
  naive    : L = CE(y*|x) + ld*softplus(m - [log p(y*|x) - log p(y*|x_E)])  (margin w/o twin)
  match    : L = CE(y*|x) + lt*CE(y*|x_T) + ld*softplus(m - [log p(y*|x_T) - log p(y*|x_E)])
  match_nt : match without the twin CE term (ablation)
Mask operator is drawn uniformly from {gray, black, blur, noise} per sample (inpaint excluded: held-out op).
The evidence/DiD term is applied only to items whose answer is not 'no' (removing evidence of a
positive/open answer must lower its likelihood; for negative answers the effect is undefined).
"""
import argparse, os, json, random, time, math, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from peft import LoraConfig, get_peft_model
from common import *
from vlm import VLM, prep_image

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("variant")
ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--margin", type=float, default=2.0)
ap.add_argument("--ld", type=float, default=0.5); ap.add_argument("--lt", type=float, default=0.5)
ap.add_argument("--rank", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default=""); ap.add_argument("--gc", type=int, default=0)
ap.add_argument("--data", default="gqa_train_bal")
args = ap.parse_args()
torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
TRAIN_OPS = ["gray", "black", "blur", "noise"]
UNK = "unanswerable"
out_dir = f"{ROOT}/ckpt/{args.model}_{args.variant}{args.tag}"
os.makedirs(out_dir, exist_ok=True)

rows = load_jsonl(f"{PROC}/{args.data}.jsonl")
random.Random(args.seed).shuffle(rows)
vlm = VLM(args.model)
model = vlm.model
if args.gc:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                 target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
vlm.model = model
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / args.steps) ** 0.5)


def make(r):
    rng = random.Random(hash((r["qid"], args.seed)))
    img = Image.open(f"{GQA_IMG}/{r['image']}.jpg").convert("RGB")
    if img.size != (r["W"], r["H"]):
        img = img.resize((r["W"], r["H"]))
    m = boxes_to_mask(r["boxes"], r["W"], r["H"])
    op = rng.choice(TRAIN_OPS)
    dx, dy = r["twins"][rng.randrange(len(r["twins"]))]
    d = {"x": prep_image(img)}
    if args.variant != "sft":
        d["xE"] = prep_image(apply_op(img, m, op, rng.randrange(1 << 30)))
        d["xT"] = prep_image(apply_op(img, shift_mask(m, dx, dy), op, rng.randrange(1 << 30)))
    if args.variant == "cfunk":  # unmatched control: random rectangle of random size anywhere
        W, H = img.size
        w, h = int(W * rng.uniform(0.1, 0.5)), int(H * rng.uniform(0.1, 0.5))
        x0, y0 = rng.randrange(0, W - w), rng.randrange(0, H - h)
        d["xR"] = prep_image(apply_op(img, boxes_to_mask([(x0, y0, w, h)], W, H), op, 1))
    return d


def logp(images, qs, ans):
    enc, nans = vlm.build_tf(images, qs, ans)
    logits = vlm.tf_logits(enc, keep=max(nans) + 1)
    return vlm.answer_logp(logits, enc["input_ids"], nans)


pool = ThreadPoolExecutor(16)
log = open(f"{out_dir}/train_log.jsonl", "a")
model.train()
t0 = time.time()
idx = 0
nxt = pool.map(make, rows[0:args.bs])
for step in range(args.steps):
    batch = rows[idx:idx + args.bs]
    data = list(nxt)
    idx = (idx + args.bs) % (len(rows) - args.bs)
    nxt = pool.map(make, rows[idx:idx + args.bs])
    qs = [r["question"] for r in batch]
    ys = [r["answer"] for r in batch]
    pos = torch.tensor([y.lower() != "no" for y in ys], device=vlm.device, dtype=torch.float32)
    v = args.variant
    n = len(batch)
    I, Q, A, keys = [], [], [], []
    def add(key, ims, qq, aa):
        keys.append((key, len(I), len(ims))); I.extend(ims); Q.extend(qq); A.extend(aa)
    add("x", [d["x"] for d in data], qs, ys)
    if v in ("maskaug", "match", "match_nt"):
        add("T", [d["xT"] for d in data], qs, ys)
    if v in ("match", "match_nt", "naive"):
        add("E", [d["xE"] for d in data], qs, ys)
    sel = [k for k in range(n) if ys[k].lower() != "no"]
    if v == "cfunk":
        if sel:
            add("U", [data[k]["xE"] for k in sel], [qs[k] for k in sel], [UNK] * len(sel))
        add("R", [d["xR"] for d in data], qs, ys)
    allp = logp(I, Q, A)
    L = {k: allp[a:a + b] for k, a, b in keys}
    lx = L["x"]
    loss = -lx.mean()
    stats = {"ce": float(-lx.mean())}
    if v in ("maskaug", "match"):
        loss = loss + args.lt * (-L["T"].mean())
        stats["ce_twin"] = float(-L["T"].mean())
    if v in ("match", "match_nt", "naive"):
        ref = lx if v == "naive" else L["T"]
        did = ref - L["E"]
        ld = (torch.nn.functional.softplus(args.margin - did) * pos).sum() / pos.sum().clamp(min=1)
        loss = loss + args.ld * ld
        stats.update(did=float((did * pos).sum() / pos.sum().clamp(min=1)), l_did=float(ld))
    if v == "cfunk":
        if sel:
            loss = loss + (-L["U"].mean()); stats["ce_unk"] = float(-L["U"].mean())
        loss = loss + (-L["R"].mean()); stats["ce_rand"] = float(-L["R"].mean())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step(); sched.step()
    stats.update(step=step, loss=float(loss), lr=sched.get_last_lr()[0], min=(time.time() - t0) / 60)
    log.write(json.dumps(stats) + "\n")
    if step % 25 == 0:
        log.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()}), flush=True)
    if (step + 1) % 1000 == 0 or step + 1 == args.steps:
        model.save_pretrained(out_dir)
print("TRAINED", out_dir, flush=True)
