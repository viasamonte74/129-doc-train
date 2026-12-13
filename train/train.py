"""LoRA fine-tuning of Qwen3.5-4B for the doc_parse-4b-general specialist task.

One example = the arena's exact prompt (system instruction + one page image + "Page n") followed by the
target Markdown and <|im_end|>. Only the target tokens are trained on.

Example (RTX 4090):
  python train.py --out runs/r1 --epochs 1 --lr 1e-4 --grad-accum 16
Smoke test:
  python train.py --out runs/smoke --max-steps 6 --limit 12 --grad-accum 2 --max-pixels 400000 --eval-every 3 --save-every 3
"""
import argparse, json, math, os, random, time
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import LoraConfig, get_peft_model
from common import DATA, HERE, prompt, fit, base_path, read_jsonl, MAX_PIXELS
from render import train_render, eval_render, damage, render_page

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--train", default=os.path.join(HERE, "train.jsonl"))
ap.add_argument("--val", default=os.path.join(HERE, "val.jsonl"))
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps; 0 = from --epochs")
ap.add_argument("--limit", type=int, default=0, help="use only the first N training rows")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--warmup", type=float, default=0.03)
ap.add_argument("--vision-lr-mult", type=float, default=0.3, help="learning rate of the vision layers, as a share of --lr")
ap.add_argument("--eos-weight", type=float, default=5.0, help="loss weight of the stop token that ends each page")
ap.add_argument("--grad-accum", type=int, default=16, help="batches per optimizer step; pages per step = batch x grad-accum")
ap.add_argument("--batch", type=int, default=1, help="pages per forward pass (uses more GPU memory, runs faster)")
ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--alpha", type=int, default=64)
ap.add_argument("--dropout", type=float, default=0.05)
ap.add_argument("--no-vision-lora", dest="vision_lora", action="store_false", help="adapt the language model only (default: vision tower and merger are adapted too)")
ap.add_argument("--max-target-tokens", type=int, default=3072, help="skip longer targets (never truncate)")
ap.add_argument("--max-prompt-tokens", type=int, default=14000, help="skip text-only stage rows with a longer prompt")
ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
ap.add_argument("--damage", type=float, default=0.35, help="share of training images given scan-like damage")
ap.add_argument("--random-page-no", type=float, default=0.3, help="open-set rows only: share of prompts with a page number other than 1")
ap.add_argument("--eval-every", type=int, default=200)
ap.add_argument("--eval-items", type=int, default=100)
ap.add_argument("--save-every", type=int, default=200)
ap.add_argument("--resume", default="", help="checkpoint folder to continue from")
ap.add_argument("--coord-weights", action="store_true", help="grounding rows: weight the digits of a box coordinate by how much they move the box")
ap.add_argument("--coord-lead", type=float, default=2.0); ap.add_argument("--coord-last", type=float, default=0.3)
ap.add_argument("--init", default="", help="checkpoint folder whose adapter weights to start from, with a fresh schedule (second pass)")
ap.add_argument("--no-grad-ckpt", action="store_true")
ap.add_argument("--head-chunk", type=int, default=256, help="target positions per output-head chunk")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)

BASE = base_path()
proc = AutoProcessor.from_pretrained(BASE)
tok = proc.tokenizer
EOS = tok.convert_tokens_to_ids("<|im_end|>")

LM_TARGETS = r"model\.language_model\.layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"
VIS_TARGETS = r"model\.visual\.(blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])|merger\.linear_fc[12])"


class Pages(Dataset):
    def __init__(self, rows, train):
        self.rows, self.train = rows, train

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        rng = random.Random() if self.train else random.Random(r["id"])    # a fresh render every time in training
        tgt = tok(r["target"], add_special_tokens=False)["input_ids"] + [EOS]
        if len(tgt) > a.max_target_tokens: return None
        if "prompt" in r and "pdf" not in r:          # a text-only system stage (split, extract)
            ids0 = torch.tensor(tok(r["prompt"], add_special_tokens=False)["input_ids"])
            if len(ids0) > a.max_prompt_tokens: return None
            ids = torch.cat([ids0, torch.tensor(tgt)])
            return {"input_ids": ids[None], "attention_mask": torch.ones_like(ids)[None], "n_target": len(tgt), "type": r["type"]}
        if "pdf" in r and r.get("clean"):             # ground: boxes must stay where the label says, so no scan damage
            im = render_page(os.path.join(DATA, r["pdf"]), r["page"], rng.choice([1280, 1280, 1200, 1120]) if self.train else 1280)
            n = r["page"]
        elif "pdf" in r:                                # labelled document page: render it from the PDF
            path = os.path.join(DATA, r["pdf"])
            im = train_render(path, r["page"], rng, a.damage, r.get("scanned", False)) if self.train else eval_render(path, r["page"], "A")
            n = r["page"]
        else:                                         # open-set image (page, table crop or chart crop)
            im = fit(Image.open(os.path.join(DATA, r["image"])))
            if self.train and rng.random() < a.damage: im = damage(im, rng)
            n = rng.randint(2, 20) if (self.train and rng.random() < a.random_page_no) else 1
        if a.max_pixels < MAX_PIXELS: im = fit(im, max_pixels=a.max_pixels)
        x = proc(text=[r.get("prompt") or prompt(n)], images=[im], return_tensors="pt")     # prompt exactly as at test time
        ids = torch.cat([x["input_ids"][0], torch.tensor(tgt)])
        x = dict(x); x["input_ids"] = ids[None]; x["attention_mask"] = torch.ones_like(ids)[None]
        if "mm_token_type_ids" in x:   # 0 = text; the appended target is all text
            x["mm_token_type_ids"] = torch.cat([x["mm_token_type_ids"][0], torch.zeros(len(tgt), dtype=torch.long)])[None]
        x["n_target"] = len(tgt); x["type"] = r.get("type", r.get("kind", "?"))
        return x


PAD = tok.pad_token_id if tok.pad_token_id is not None else EOS


def collate(batch):
    """Right-pad the pages of a batch to one length. Each page keeps its own answer span."""
    batch = [b for b in batch if b is not None]
    if not batch: return None
    lens = [b["input_ids"].shape[1] for b in batch]; T = max(lens)
    def pad(key, fill):
        return torch.cat([torch.nn.functional.pad(b[key], (0, T - b[key].shape[1]), value=fill) for b in batch])
    x = {"input_ids": pad("input_ids", PAD), "attention_mask": pad("attention_mask", 0)}
    if all("pixel_values" in b for b in batch):
        x["pixel_values"] = torch.cat([b["pixel_values"] for b in batch]); x["image_grid_thw"] = torch.cat([b["image_grid_thw"] for b in batch])
        if "mm_token_type_ids" in batch[0]: x["mm_token_type_ids"] = pad("mm_token_type_ids", 0)
    x["n_target"] = [b["n_target"] for b in batch]; x["lens"] = lens; x["types"] = [b["type"] for b in batch]
    return x


class Buckets(torch.utils.data.Sampler):
    """Batches of pages with similar answer length (less padding), in random order."""
    def __init__(self, rows, batch):
        self.size = [(0 if ("pdf" in r or "image" in r) else 1, len(r.get("prompt") or "") + len(r["target"])) for r in rows]; self.batch = batch
    def __len__(self): return math.ceil(len(self.size) / self.batch)
    def __iter__(self):
        idx = list(range(len(self.size))); random.shuffle(idx); out = []
        for i in range(0, len(idx), self.batch * 64):
            part = sorted(idx[i:i + self.batch * 64], key=lambda j: self.size[j])
            for kind in (0, 1):                               # page rows and text-only rows are batched apart
                same = [j for j in part if self.size[j][0] == kind]
                out += [same[k:k + self.batch] for k in range(0, len(same), self.batch)]
        random.shuffle(out); return iter(out)


def loader(rows, train):
    ds = Pages(rows, train)
    if train and a.batch > 1:
        return DataLoader(ds, batch_sampler=Buckets(rows, a.batch), num_workers=a.workers, collate_fn=collate, persistent_workers=a.workers > 0)
    return DataLoader(ds, batch_size=1, shuffle=train, num_workers=a.workers, collate_fn=collate, persistent_workers=a.workers > 0)


train_rows = read_jsonl(a.train)
if a.limit: train_rows = train_rows[:a.limit]
val_rows = read_jsonl(a.val)[:a.eval_items]
total_steps = a.max_steps or math.ceil(len(train_rows) * a.epochs / (a.grad_accum * a.batch))
print(f"train rows {len(train_rows)}  val rows {len(val_rows)}  optimizer steps {total_steps}", flush=True)

model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda")
model.config.use_cache = False
targets = LM_TARGETS + ("|" + VIS_TARGETS if a.vision_lora else "")
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=targets, bias="none"))
if a.resume or a.init:
    from safetensors.torch import load_file
    sd = load_file(os.path.join(a.resume or a.init, "adapter_model.safetensors"))
    missing = model.load_state_dict({k.replace(".weight", ".default.weight") if "lora_" in k else k: v for k, v in sd.items()}, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys[:3]
model.print_trainable_parameters()
inner = model.base_model.model            # Qwen3_5ForConditionalGeneration with LoRA layers injected
if not a.no_grad_ckpt:
    inner.gradient_checkpointing_enable()
vis = [p for n, p in model.named_parameters() if p.requires_grad and ".visual." in n]
lang = [p for n, p in model.named_parameters() if p.requires_grad and ".visual." not in n]
params = lang + vis
groups = [{"params": lang, "lr": a.lr}] + ([{"params": vis, "lr": a.lr * a.vision_lr_mult}] if vis else [])
opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.999))
warm = max(1, int(total_steps * a.warmup))
shape = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, shape)
step = 0
if a.resume and os.path.exists(os.path.join(a.resume, "state.pt")):
    st = torch.load(os.path.join(a.resume, "state.pt"), map_location="cpu"); step = st["step"]
    try: opt.load_state_dict(st["opt"])
    except ValueError: print("optimizer layout changed since this checkpoint: starting its statistics fresh", flush=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, shape); sched.last_epoch = step      # learning rate follows the step, whatever was saved
    for g, base in zip(opt.param_groups, [a.lr, a.lr * a.vision_lr_mult]): g["initial_lr"] = base; g["lr"] = base * shape(step)
    sched.base_lrs = [g["initial_lr"] for g in opt.param_groups]; sched._last_lr = [g["lr"] for g in opt.param_groups]
    print("resumed at step", step, " learning rates", [f"{g['lr']:.2e}" for g in opt.param_groups], flush=True)
torch.manual_seed(a.seed + step); random.seed(a.seed + step)    # a resumed run must not replay the same page order


def _ce_sum(h, y, w):
    return (torch.nn.functional.cross_entropy(inner.lm_head(h).float(), y, reduction="none") * w).sum()


DIGIT = torch.zeros(len(tok), dtype=torch.bool, device="cuda")
DIGIT[[tok.convert_tokens_to_ids(str(i)) for i in range(10)]] = True


def loss_of(x):
    """Mean over the pages of a batch of each page's cross-entropy on its answer tokens. The output head
    (248k-word vocabulary) runs only on answer positions, in chunks recomputed during backward, to save memory."""
    from torch.utils.checkpoint import checkpoint
    ns, lens = x.pop("n_target"), x.pop("lens"); kinds = x.pop("types", None) or [""] * len(ns)
    x = {k: v.to("cuda") for k, v in x.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hs = inner.model(**x).last_hidden_state                  # [batch, seq, hidden]
        tot = 0.0
        for i, (n, L) in enumerate(zip(ns, lens)):
            h, y = hs[i, L - n - 1:L - 1], x["input_ids"][i, L - n:L]     # positions that predict the n answer tokens
            w = torch.ones(n, device=h.device)
            if a.coord_weights and kinds[i] == "sys_ground" and n > 4:
                d = DIGIT[y]; no = torch.zeros(1, dtype=torch.bool, device=d.device)
                before, after = torch.cat([no, d[:-1]]), torch.cat([d[1:], no]); before2 = torch.cat([no, before[:-1]])
                w[d & ~before & after] = a.coord_lead                         # first digit of a coordinate of 2+ digits
                w[d & before & before2 & ~after] = a.coord_last               # third digit of a three-digit coordinate
            w[-1] = a.eos_weight                                              # the last answer token is the stop token
            page = 0.0
            for j in range(0, n, a.head_chunk):
                hc, yc, wc = h[j:j + a.head_chunk], y[j:j + a.head_chunk], w[j:j + a.head_chunk]
                page = page + (checkpoint(_ce_sum, hc, yc, wc, use_reentrant=False) if hc.requires_grad else _ce_sum(hc, yc, wc))
            tot = tot + page / w.sum()
    return tot / len(ns), len(ns), sum(ns)


@torch.no_grad()
def evaluate():
    model.eval(); tot = cnt = 0
    for x in loader(val_rows, False):
        if x is None: continue
        l, _, n = loss_of(x); tot += l.item() * n; cnt += n
    model.train(); return tot / cnt if cnt else float("nan")


def save(tag):
    d = os.path.join(a.out, tag); model.save_pretrained(d)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, os.path.join(d, "state.pt"))
    print("saved", d, flush=True)


ooms = 0; skipped = 0; step0 = step; cool = 0; lowmem = False
import collections
by_type = collections.defaultdict(lambda: [0.0, 0])
model.train(); t0 = time.time(); seen = 0; run = 0.0; micro = 0; log = open(os.path.join(a.out, "log.jsonl"), "a")
done = step >= total_steps
while not done:
    for x in loader(train_rows, True):
        if x is None: continue
        if micro == 0 and a.no_grad_ckpt:         # a file named LOWMEM in the run folder asks training to free GPU memory for a scoring job
            want = os.path.exists(os.path.join(a.out, "LOWMEM"))
            if want != lowmem:
                lowmem = want
                if want:
                    import gc
                    inner.gradient_checkpointing_enable(); gc.collect(); torch.cuda.empty_cache()
                elif cool == 0: inner.gradient_checkpointing_disable()
                print("low-memory mode " + ("ON (gradient checkpointing)" if want else "OFF"), flush=True)
        if cool > 0:                              # recently short of memory: stay on gradient checkpointing for a while
            cool -= 1
            if cool == 0 and a.no_grad_ckpt and not lowmem: inner.gradient_checkpointing_disable()
        failed = False
        try:
            l, pages, _ = loss_of(dict(x))
            (l / a.grad_accum).backward()
        except torch.OutOfMemoryError:
            if not a.no_grad_ckpt: raise
            failed = True
        if failed:                                # retry outside the except block, so the failed pass's memory is really released
            import gc
            l = None; gc.collect(); torch.cuda.empty_cache(); ooms += 1; cool = 400
            inner.gradient_checkpointing_enable()
            try:
                l, pages, _ = loss_of(dict(x))
                (l / a.grad_accum).backward()
            except torch.OutOfMemoryError:                # too big even so: leave this batch out
                l = None; gc.collect(); torch.cuda.empty_cache(); skipped += 1
                print(f"batch left out, too big for the GPU ({skipped} so far)", flush=True)
                continue
            print(f"short of GPU memory: using gradient checkpointing for the next {cool} pages ({ooms} times so far)", flush=True)
        run += l.item(); micro += 1; seen += pages
        for t in x["types"]: by_type[t][0] += l.item(); by_type[t][1] += 1
        if micro == a.grad_accum:
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            rec = {"step": step, "loss": round(run / micro, 4), "lr": sched.get_last_lr()[0], "sec_per_page": round((time.time() - t0) / seen, 2),
                   "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "grad_norm": round(gnorm, 3)}
            if step % 50 == 0:
                rec["loss_by_type"] = {t: round(v[0] / v[1], 4) for t, v in sorted(by_type.items()) if v[1]}; by_type.clear()
            run = 0.0; micro = 0
            if step % a.eval_every == 0 or step == total_steps: rec["val_loss"] = round(evaluate(), 4)
            log.write(json.dumps(rec) + "\n"); log.flush()
            frac = step / total_steps; el = time.time() - t0; left = (total_steps - step) * el / max(1, step - step0)
            hm = lambda s: f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m"
            bar = "#" * int(30 * frac) + "-" * (30 - int(30 * frac))
            print(f"[{bar}] {frac:6.1%}  step {step}/{total_steps}  loss {rec['loss']:.4f}  grad {gnorm:.2f}  lr {rec['lr']:.1e}  "
                  f"{rec['sec_per_page']:.2f} s/page  elapsed {hm(el)}  left {hm(left)}" + (f"  VAL LOSS {rec['val_loss']:.4f}" if "val_loss" in rec else ""), flush=True)
            if "loss_by_type" in rec: print("    loss by type (last 50 steps): " + "  ".join(f"{t} {v:.3f}" for t, v in rec["loss_by_type"].items()), flush=True)
            if step % a.save_every == 0: save(f"step{step}")
            if step >= total_steps: done = True; break
save("final")
