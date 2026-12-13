# doc_parse-4b-general: fine-tuning kit (Qwen3.5-4B, LoRA, bf16)

Tested end to end on a small smoke run (train, checkpoint, resume, merge, generate). Not yet run at full size.

## Setup on the RTX 4090 machine
```bash
pip install -r requirements.txt
export HF_TOKEN=...                               # avoids Hugging Face rate limits (28k files)
export DOCPARSE_DATA=/path/to/doc-parse-4b-general
hf download microtensor-io/doc-parse-4b-general --repo-type dataset --local-dir $DOCPARSE_DATA
# the base model downloads itself on first use (pinned to revision 851bf6e); or set DOCPARSE_BASE=/local/folder
```

## Run
```bash
python prepare_data.py                              # train.jsonl / val.jsonl / heldout_docs.json (whole documents held out)
python infer.py base out/base.jsonl --limit 200     # baseline: 100 held-out pages, each with its twin render
python score.py out/base.jsonl --fails 5            # official grader: pass rate, lower bound, conditions, twin gap

python train.py --out runs/r1 --limit 2000 --max-steps 5      # 1-minute check: note sec_per_page and vram_gb
python train.py --out runs/r1 --epochs 1 --lr 1e-4 --grad-accum 16
python train.py --out runs/r1b --resume runs/r1/step400 ...   # continue after a stop

python merge.py runs/r1/final merged/r1             # submission folder: bf16, same tensor layout as the base
python infer.py merged/r1 out/r1.jsonl --limit 200
python score.py out/r1.jsonl --against out/base.jsonl --fails 5
```

## Files
- `common.py`: the arena's exact system instruction and prompt template, image size limits.
- `render.py`: renders PDF pages. Training gets a new random render each time (size, smoothing, scan-like damage);
  evaluation uses two fixed renders, A (clean) and B (the twin: smaller, slightly rotated, blurred, JPEG).
- `prepare_data.py`: core data is the 6,949 labelled document pages (`mt_pages` in the dataset's jsonl files);
  a capped sample of the open sets (DocLayNet pages, table crops, chart crops) is added as a supplement.
- `train.py`: LoRA on the language model and the vision tower (`--no-vision-lora` for the language model only). Trains only on the answer tokens.
  Useful flags: `--damage` (share of damaged images, default 0.35), `--rank`, `--save-every`, `--eval-every`.
- `merge.py`: folds the adapter into the base safetensors files and checks names, shapes and dtypes match the base.
- `infer.py`: one page per call, greedy, thinking off, stops at `<|im_end|>`, up to 4,096 new tokens.
- `score.py`: scores with `official_docparse.py`, which loads the arena's own grader from the installed `microtensor-subnet` package.
- `heldout_docs.json`: 239 pages from 149 held-out documents, each with a twin. `heldout.json`: 300 open-set items, kept out of training.

## Notes
- Always submit the output of `merge.py`, never the adapter.
- If training runs out of memory: lower `--max-target-tokens` (e.g. 2048) or `--head-chunk` (e.g. 128).
- The arena's own page renderer is not published; `render.py` is a stand-in, so the twin gap here is an estimate.
- Pick checkpoints by `score.py` pass rate and lower bound on the merged model, not by training loss.
