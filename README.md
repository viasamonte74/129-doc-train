# doc_parse-4b-general: training and test code

Training and evaluation code for a Qwen3.5-4B document-parsing model (LoRA, merged to bf16) for the Microtensor
`doc_parse-4b-general` arena: page parsing to Markdown, plus the system tasks a harness asks for (split a file into
documents, fill a JSON schema, give a box for each value).

Only source code is here. No data, model weights, run outputs or credentials.

## Layout
- `train/`: data builders, trainer, merge, inference, scoring. See `train/README.md` for the parsing pipeline.
- `scripts/`: the launch scripts of each training stage, the engine launchers and the test gate.
- `eval/`: analysis tools (where a system run loses points, why receipts fail, the validator's weight-similarity sketch, engine repeatability across restarts, an end-to-end test of an artifact's web service).
- `deploy/`: fetch a committed submission by revision and run it in the validator's pinned engine and sandbox images.

## Training stages
| Run | Script | What it trains |
|---|---|---|
| r1 | `scripts/run_train.sh` | page parsing (3 epochs) |
| s1 | `scripts/stage_train.sh` | parsing plus split, extract and ground, using the harness's own prompt builders (`train/prepare_stages.py`) |
| s2 | `scripts/fin_train.sh` | corrected page-by-page extract targets for financial statements (`train/focus.py`) |
| s3 | `scripts/gr_train.sh` | grounding, with digit-weighted loss on box coordinates (`train/focus2.py`) |
| s4 | `scripts/rc_train.sh` | receipts (`train/focus3.py`) |
| s5 | `scripts/img_train.sh` | extraction of short one-page documents with the page image in view (`train/focus4.py`) |
| c1 | `scripts/clean_train.sh` | one run from the base model with every task from the first step (`train/clean_set.py`) |

## Testing
- `train/score.py`: parsing outputs against the arena's grader (pass rate, lower bound, conditions, twin gap).
- `train/sys_eval.py`: builds held-out system files, runs a harness through the arena's engine (optionally with faults on the first call), and scores them with the grader, with a pass/fail gate.
- `train/oracle_test.py`: runs a harness with a perfect stand-in model (and optionally junk replies) to measure what the harness itself loses.
- `scripts/gate.sh`: the full regression gate for one model: parsing, all system files, and the packets with faults.

## Dependencies not included
- The arena's grader and engine helpers come from the `microtensor-subnet` package (`pip install -e microtensor-subnet`); `train/official_docparse.py` loads the grader from there.
- `train/prepare_stages.py`, `sys_eval.py` and `oracle_test.py` import a harness from `../artifact` (an artifact built from the Microtensor miner template). It is not part of this repository.
- Dataset: `microtensor-io/doc-parse-4b-general` on Hugging Face (`DOCPARSE_DATA`); base model `Qwen/Qwen3.5-4B` at revision 851bf6e (`DOCPARSE_BASE`).
