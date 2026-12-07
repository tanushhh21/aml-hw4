# HW4: Who Should Be in the Room

Shared 16-dimensional vectors for the 197 stocks and 200 investors, scored by cosine similarity.

## Reproduce the tables (offline)

Put the course's `data/` folder next to these files, then:

```
pip install -r requirements.txt
python make_vectors.py --data data --ext external.parquet --out .
python check_tables.py stocks.csv managers.csv   # the course's format check
```

`make_vectors.py` reads only `data/*.csv` and `external.parquet`, fixes every seed, runs BLAS single-threaded, fits each stage from 8 seeded starts keeping the lowest loss, and rewrites `stocks.csv` and `managers.csv` (about 3 minutes).

## Files

| File | What it is |
|---|---|
| `make_vectors.py` | Fits the two-stage model and writes the two tables (offline, a few minutes on a laptop). |
| `external.parquet` | The one extra data file: for each company the SEC filing used (form, accession number, filing date), its SIC code and state from that filing's EDGAR header, the business-description passage, the passage with the company's own names masked, and its bge-base-en-v1.5 embedding. |
| `fetch_external.py` | How `external.parquet` was built (needs internet; not needed to reproduce the tables). |
| `stocks.csv`, `managers.csv` | The submitted tables. |

## Sources and cutoffs

* Holdings: only reports filed before 2 March 2026 (all four 2025 quarter-ends qualify).
* 2025 and 2026 listings: the last S-1/F-1 (or amendment) filed before the listing date; an amendment without a prospectus is skipped for the previous one.
* Established stocks: the last 10-K/20-F filed before 2 March 2026.
* Language model: `BAAI/bge-base-en-v1.5` at revision `70e8c52057794ed37381f7da00a03097927500a7`, run locally on filing text only, with the company's own names replaced by "the Company".
* SEC requests carried a User-Agent with name and email and stayed below 10 per second.
