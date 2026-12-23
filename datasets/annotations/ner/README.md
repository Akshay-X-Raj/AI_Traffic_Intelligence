# NER annotation — how to do it

**Read first:** `docs/annotation/NER_ANNOTATION_GUIDELINE.md` (also `reports/NER_ANNOTATION_GUIDELINE.pdf`).
**Tool:** `tools/ner_annotator.html`. Double-click to open it in Chrome or Edge; it works offline and uploads nothing.

## Who does what

| Step | Batch (`batches/`) | Who | Records |
|---|---|---|---|
| 1 | `b0_calibration_50.jsonl` | Akshay, Aryan, Akshat (each alone) | 50 each |
| 2 | `b1_double_150.jsonl` | Aryan and Akshay (each alone) | 150 each |
| 3 | `b2_main_part1.jsonl` | Akshat | 267 |
| 4 (recommended) | `b4_new_templates_200.jsonl`: 200 fresh descriptions, each a sentence pattern not yet in the gold set (best value for improving the model) | Split it: records 1–70, 71–140, 141–200 | ~70 each |
| 5 (optional) | `b2_main_part2.jsonl`, `b2_main_part3.jsonl` (only patterns already in the gold set, so less useful) | Anyone with time | 267 / 266 |

Together this is about 470 gold records; the target is at least 500.

## How to annotate one batch

1. Open the tool, type **your own name**, click **Load batch…** and pick your batch file.
2. Each sentence comes with coloured suggestions from simple rules. They are often right, sometimes wrong. For each record:
   - read the whole sentence;
   - wrong label: click it, then press **Delete**, or press a number to change its type;
   - missing label: select the words with the mouse and press **1–6** (1 ROAD, 2 LOC, 3 INCIDENT, 4 SEVERITY, 5 DURATION, 6 LANES);
   - when everything is right, press **Enter** (Done) to go to the next record;
   - if you are unsure, press **F** (flag) and type a short comment.
3. Click **Export** at the end of every session and save the file into `done/` (it is named `<batch>__<YourName>.jsonl`). Browser storage can be cleared, so do not rely on it.

## After annotating

Run from the project folder with `.venv\Scripts\python`:

```text
python -m src.nlp.ner_agreement done/b0_calibration_50__Akshay.jsonl done/b0_calibration_50__Aryan.jsonl done/b0_calibration_50__Akshat.jsonl
python -m src.nlp.ner_agreement done/b1_double_150__Aryan.jsonl done/b1_double_150__Akshay.jsonl
python -m src.nlp.ner_build_gold
python -m src.nlp.ner_train --split template --curve
python -m src.nlp.ner_train --split random
```

Records on which annotators disagree are left out of the gold set until an agreed version is saved in `adjudicated/` (same JSONL format). The disagreement reports in `agreement/` list them.

## Folders

| Folder | What it holds |
|---|---|
| `ner_to_annotate.jsonl` | The 1,200-description pool (do not edit) |
| `batches/` | Files to annotate, each with rule suggestions (not gold) |
| `done/` | Your exports: the only source of gold |
| `agreement/`, `adjudicated/` | Disagreement reports and agreed versions |
| `gold/` | Built by `src.nlp.ner_build_gold`; do not edit |
