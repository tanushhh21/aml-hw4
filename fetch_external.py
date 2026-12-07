"""fetch_external.py: builds external.parquet, the one extra data file used by make_vectors.py.

What it collects, for each of the 197 companies, from public SEC EDGAR filings only:
  * the filing used and its filing date (every row is dated);
  * the SIC code, state of incorporation and business-address state/country taken from that
    filing's own EDGAR header (so the industry code is the one on record at the filing date);
  * a passage describing the business:
      - 2025/2026 listings: the latest S-1/F-1 (or amendment) filed BEFORE the listing date,
        "Prospectus Summary" (falls back to "Business");
      - established stocks: the latest 10-K/20-F/40-F filed before the cutoff, "Item 1. Business"
        (20-F: "Item 4 Information on the Company");
  * the same passage with the company's own names and ticker replaced by "the Company";
  * a sentence embedding of that masked passage from BAAI/bge-base-en-v1.5 at the pinned revision,
    run locally.  The model only ever sees filing text, never a question about a company, and the
    masking keeps whatever it may know about a name out of the vector.

Versions (one row per stock and version):
  final      cutoff 2026-03-02 for established and 2025 listings; listing date for 2026 listings
  bt_2507    cutoff 2025-07-01 (historical test, Q3-2025 cohort)
  bt_2511    cutoff 2025-11-04 (historical test, Q4-2025 cohort)
  Listings always use their own pre-IPO prospectus, which is dated before their listing date.

Usage:
  python fetch_external.py --data data --out external.parquet \
      --ua "Tanush Kalhan Tanush.Kalhan.ug24@plaksha.edu.in" [--cache edgar_cache]
SEC fair-access rules: a User-Agent with name and email, and fewer than 10 requests/second
(this script waits 0.15 s between requests).
"""
import argparse
import gzip
import html as html_lib
import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests

CUTOFF_FINAL = "2026-03-02"
BT_CUTOFFS = {"bt_2507": "2025-07-01", "bt_2511": "2025-11-04"}
ANNUAL = ["10-K", "20-F", "40-F", "10-KT"]
REGISTR = ["S-1/A", "S-1", "F-1/A", "F-1", "S-11/A", "S-11", "10-12B/A", "10-12B", "10-12G/A",
           "10-12G", "20-FR12B/A", "20-FR12B", "F-4/A", "F-4", "S-4/A", "S-4", "1-A/A", "1-A",
           "424B4", "424B1", "424B3"]
MODELS = {
    # name: (repo, revision, pooling, prefix, max_tokens)
    "bge": ("BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7", "cls", "", 512),
    "e5": ("intfloat/e5-large-v2", "b322e09026e4ea05f42beadf4d661fb4e101d311", "mean", "query: ", 512),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "5681fe04da6e48e851d5dd1af673670cdb299753", "mean", "", 384),
    "gte": ("thenlper/gte-base", "7cb59c7765dcf58720e0e63bdbbf8c10cbba8668", "mean", "", 512),
}


# ------------------------------------------------------------------ EDGAR access
class Edgar:
    def __init__(self, ua, cache):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
        self.cache = cache
        self.last = 0.0
        os.makedirs(cache, exist_ok=True)

    def get(self, url, key, max_bytes=None, binary=False):
        path = os.path.join(self.cache, key)
        if os.path.exists(path):
            with gzip.open(path, "rb") as fh:
                data = fh.read()
            return data if binary else data.decode("utf-8", errors="replace")
        for attempt in range(6):
            wait = 0.15 - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                r = self.s.get(url, timeout=60, stream=True)
                if r.status_code == 404:
                    return None
                if r.status_code in (403, 429, 500, 502, 503):
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()
                buf = bytearray()
                for chunk in r.iter_content(65536):
                    buf.extend(chunk)
                    if max_bytes and len(buf) >= max_bytes:
                        break
                r.close()
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with gzip.open(path, "wb") as fh:
                    fh.write(bytes(buf))
                data = bytes(buf)
                return data if binary else data.decode("utf-8", errors="replace")
            except requests.RequestException:
                time.sleep(2 ** attempt)
        raise RuntimeError(f"failed: {url}")

    def filings(self, cik, older=False):
        """filing list from the submissions API; `older` also loads the archived pages."""
        cik10 = f"{int(cik):010d}"
        j = json.loads(self.get(f"https://data.sec.gov/submissions/CIK{cik10}.json", f"sub/{cik10}.json.gz"))
        frames = [pd.DataFrame(j["filings"]["recent"])]
        if older:
            for extra in j["filings"].get("files", []):
                jj = json.loads(self.get(f"https://data.sec.gov/submissions/{extra['name']}", f"sub/{extra['name']}.gz"))
                frames.append(pd.DataFrame(jj))
        df = pd.concat(frames, ignore_index=True)
        return j, df[["accessionNumber", "filingDate", "form", "primaryDocument"]].copy()

    def header(self, cik, acc):
        nod = acc.replace("-", "")
        for name in (f"{acc}-index-headers.html", f"{acc}.hdr.sgml"):
            t = self.get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{nod}/{name}", f"hdr/{acc}_{name}.gz")
            if t:
                return t
        return ""

    def document(self, cik, acc, doc):
        nod = acc.replace("-", "")
        return self.get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{nod}/{doc}",
                        f"doc/{acc}_{doc}.gz", max_bytes=8_000_000)


def candidates(fl, forms, before):
    x = fl[fl.form.isin(forms) & (fl.filingDate < before)].copy()
    x["pref"] = x.form.map({f: i for i, f in enumerate(forms)})
    return x.sort_values(["filingDate", "pref"], ascending=[False, True])


def choose(fl, forms, before):
    """latest filing among `forms` with filingDate < before, preferring earlier entries of `forms`
    only to break same-day ties."""
    x = fl[fl.form.isin(forms) & (fl.filingDate < before)].copy()
    if x.empty:
        return None
    x["pref"] = x.form.map({f: i for i, f in enumerate(forms)})
    x = x.sort_values(["filingDate", "pref"], ascending=[False, True])
    return x.iloc[0]


# ------------------------------------------------------------------ parsing
def parse_header(t):
    def grab(pat):
        m = re.search(pat, t)
        return m.group(1).strip() if m else ""
    sic_line = grab(r"STANDARD INDUSTRIAL CLASSIFICATION:\s*([^\n<]+)")
    m = re.search(r"\[(\d{4})\]", sic_line)
    sic = m.group(1) if m else grab(r"<ASSIGNED-SIC>\s*(\d{4})")
    sic_desc = html_lib.unescape(re.sub(r"\s*\[\d{4}\]\s*$", "", sic_line).strip())
    inc = grab(r"STATE OF INCORPORATION:\s*([A-Z0-9]{2})")
    biz = ""
    m = re.search(r"BUSINESS ADDRESS:(.*?)(?:MAIL ADDRESS:|FORMER COMPANY:|</|$)", t, re.S)
    if m:
        mm = re.search(r"STATE:\s*([A-Z0-9]{2})", m.group(1))
        biz = mm.group(1) if mm else ""
    return dict(sic=sic, sic_desc=sic_desc, state_inc=inc, biz_state=biz)


BLOCK = {"p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "ul", "ol", "center",
         "blockquote", "pre", "section", "article", "td", "th", "dt", "dd", "font_block"}


def html_to_text(html):
    """one line per block element; inline spans are joined as rendered."""
    import warnings
    import lxml.html
    warnings.filterwarnings("ignore")
    if not html.strip():
        return ""
    try:
        doc = lxml.html.fromstring(html.encode("utf-8", errors="replace"))
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)
    for el in doc.xpath("//script|//style|//head|//title"):
        el.drop_tree()
    for el in doc.xpath("//*[@style]"):
        st = el.get("style", "").replace(" ", "").lower()
        if "display:none" in st:
            el.drop_tree()
    for el in doc.iter():
        tag = el.tag if isinstance(el.tag, str) else ""
        tag = tag.split("}")[-1].lower()
        if tag == "br":
            el.tail = "\n" + (el.tail or "")
        elif tag in BLOCK:
            el.text = "\n" + (el.text or "")
            el.tail = "\n" + (el.tail or "")
    text = doc.text_content()
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(reflow([ln for ln in lines if ln]))


END = re.compile(r"[\.\!\?\:\;\"\'\)\]]$")


def reflow(lines):
    """many filings break every printed line into its own block; glue lines back into paragraphs
    when the sentence clearly continues (no closing punctuation and a lowercase/long continuation)."""
    out, cur = [], ""
    for ln in lines:
        if cur:
            cw = len(cur.split())
            cont = (not END.search(cur)) and (ln[:1].islower() or ln[:1] in ",;)" or (cw >= 8 and len(ln.split()) >= 3))
            if cont and not re.search(r"\.{6,}", ln + cur[-12:]):
                cur = cur + " " + ln
                continue
            out.append(cur)
        cur = ln
    if cur:
        out.append(cur)
    return out


BOILER = re.compile(r"(forward-looking|except where the context|private securities litigation|safe harbor|including zip code|agent for service|"
                    r"approximate date of commencement|registration statement|securities act of 1933|emerging growth company|"
                    r"accelerated filer|copies to|esg goals|sustainability strategy|this summary highlights|does not contain all (?:of )?the information|you should read the (?:entire|following)|"
                    r"unless the context|unless otherwise (?:indicated|stated|noted)|references in this (?:prospectus|annual report)|as used in this|"
                    r"forward-looking statements|we use the terms?|the terms? .{0,60}refers? to|in this (?:prospectus|annual report),? (?:we|the|all)|"
                    r"market and industry data|trademarks|basis of presentation|certain defined terms|this (?:annual )?report (?:on form|contains)|"
                    r"the following (?:discussion|description) |incorporated (?:herein )?by reference)", re.I)


def nwords(s):
    return len(s.split())


def prose_after(lines, i, look=30, need=2, minw=35):
    return sum(1 for ln in lines[i:i + look] if nwords(ln) >= minw) >= need


def find_heading(lines, patterns, start_frac=0.0, maxw=14):
    """first standalone heading line (also 'Item 1.' + next line) matching one of the patterns
    and followed by prose (this skips the table of contents)."""
    n0 = int(len(lines) * start_frac)
    for pat in patterns:
        rx = re.compile(pat, re.I)
        for i in range(n0, len(lines)):
            ln = lines[i]
            cand = [(ln, i + 1)]
            if i + 1 < len(lines) and nwords(ln) <= 4:
                cand.append((ln + " " + lines[i + 1], i + 2))
            for txt, nxt in cand:
                if nwords(txt) <= maxw and rx.search(txt) and prose_after(lines, nxt):
                    return nxt
    return None


STOP = re.compile(r"^(?:item\s*1a\b|item\s*2\b|risk factors|summary (?:of )?risk factors|summary of (?:principal|material|key) risks?|"
                  r"the offering|summary (?:consolidated |historical |selected )?(?:financial|operating)|risks? (?:related|associated) |"
                  r"implications of being|corporate information|our corporate (?:structure|information))", re.I)


def take_words(lines, start, n_words=1100, min_par_words=15):
    out, n = [], 0
    for ln in lines[start:]:
        w = nwords(ln)
        if w <= 12 and STOP.search(ln) and n >= 350:
            break
        if w < min_par_words or BOILER.search(ln[:400]):
            continue
        if re.search(r"\.{6,}|_{6,}", ln):      # leader dots: table of contents
            continue
        out.append(ln)
        n += w
        if n >= n_words:
            break
    return " ".join(out)


OVERVIEW = [r"^(?:business )?overview\.?$", r"^our company\.?$", r"^company overview\.?$", r"^general\.?$", r"^who we are\.?$",
            r"^our business\.?$", r"^about (?:us|the company)\.?$", r"^introduction\.?$"]


def extract(text, form, name=""):
    lines = text.split("\n")
    form = form.upper()
    pos = None
    if form.startswith("10-K"):
        pos = find_heading(lines, [r"^(?:part\s*i[\s,\.\-–—]*)?items?\s*1\s*\.?\s*(?:and\s*2\.?\s*)?[\-–—:\.]?\s*(?:business|description of (?:the )?business)\b"])
    elif form.startswith("20-F"):
        pos = find_heading(lines, [r"^item\s*4\s*\.?\s*[\-–—:\.]?\s*information\s+on\s+the\s+company"])
        if pos is not None:
            p2 = find_heading(lines[pos:pos + 3000], [r"^(?:[a-d]\.\s*)?business\s+overview"])
            if p2 is not None:
                pos += p2
    elif form.startswith("40-F"):
        pos = find_heading(lines, [r"description of the business", r"general development of the business", r"^our business"])
    else:
        pos = find_heading(lines, [r"^(?:prospectus|offering circular|information statement|offering memorandum)\s+summary\.?$",
                                   r"^summary\.?$"])
        if pos is None:
            pos = find_heading(lines, [r"^business\.?$", r"^our business\.?$"], start_frac=0.02)
    how = "section"
    if pos is None:
        pos = find_identity(lines, name)
        how = "identity"
    if pos is None:
        pos = find_heading(lines, OVERVIEW + [r"^business\.?$"], start_frac=0.01)
        how = "overview"
    if pos is None:
        pos, how = int(len(lines) * 0.05), "fallback"
    elif how == "section":   # jump to an Overview subheading if one follows closely
        p2 = find_heading(lines[pos:pos + 60], OVERVIEW)
        if p2 is not None:
            pos += p2
    passage = take_words(lines, pos)
    return passage, how


def ident_regex(name):
    first = re.sub(r"[^A-Za-z0-9 ]", " ", name or "").split()
    first = [w for w in first if len(w) >= 2][:1]
    alt = "|" + re.escape(first[0]) + r"[\w\.,&\- ]{0,40}?" if first else ""
    return re.compile(r"^(?:we are|we're|we were founded|we operate|we provide|we design|we develop|we offer|we own|founded in|"
                      r"(?:the company" + alt + r"),? (?:is|are) (?:a|an|the|one of)\b)", re.I)


def find_identity(lines, name="", start_frac=0.02):
    """first substantial paragraph that introduces the company ("We are a ...", "<Name> is a ...")."""
    rx = ident_regex(name)
    for i in range(int(len(lines) * start_frac), len(lines)):
        ln = lines[i]
        if nwords(ln) >= 30 and rx.search(ln) and not BOILER.search(ln[:400]):
            return i
    return None


def offering_terms(text):
    t = text[:400000]
    out = {}
    m = re.search(r"between\s+\$\s?(\d+(?:\.\d+)?)\s+and\s+\$\s?(\d+(?:\.\d+)?)\s+per\s+(?:share|ADS|American Depositary Share|unit)", t, re.I)
    if m:
        out["price_low"], out["price_high"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"(?:we are|are)\s+offering\s+([\d,]{5,})\s+(?:shares|American Depositary|ADSs|units)", t, re.I)
    if m:
        out["shares_offered"] = float(m.group(1).replace(",", ""))
    m = re.search(r"(Nasdaq Global Select Market|Nasdaq Global Market|Nasdaq Capital Market|NYSE American|New York Stock Exchange|NYSE Texas|NYSE)", t)
    if m:
        out["exchange"] = m.group(1)
    return out


# ------------------------------------------------------------------ name masking
SUFFIX = re.compile(r"\b(?:incorporated|inc|corporation|corp|company|co|ltd|limited|llc|l\.l\.c|plc|n\.v|nv|s\.a|sa|ag|se|"
                    r"lp|l\.p|holdings?|group|/hk|/de|/new|/md|/the)\b\.?", re.I)
COMMON = {"commercial", "first", "central", "national", "american", "united", "general", "international", "global",
          "applied", "advanced", "digital", "smart", "black", "silver", "rare", "space", "guardian", "sunshine", "pattern",
          "park", "one", "new", "north", "south", "east", "west", "golden", "green", "blue", "royal", "capital", "bank"}
GENERIC = {"the company", "company", "we", "us", "our", "the registrant", "registrant", "the issuer", "issuer", "the group",
           "group", "the corporation", "corporation", "the bank", "bank", "the partnership", "the firm", "this prospectus",
           "you", "your", "the business", "management", "the board", "board", "parent", "the parent", "subsidiaries"}


def name_variants(company_name, ticker, full_text, passage=""):
    """the company's own names: its conformed name without legal suffixes, its ticker, and the short
    names the filing defines next to "we"/"us" (e.g. 'Figma, Inc. ("Figma," "we," "us" or "our")')."""
    out = set()
    core = SUFFIX.sub(" ", re.sub(r"[,\.]", " ", company_name or ""))
    core = re.sub(r"\s+", " ", core).strip()
    if len(core) >= 3:
        out.add(core)
        first = core.split()[0]
        if len(core.split()) > 1 and len(first) >= 4 and first.lower() not in COMMON and \
                not re.search(r"\b" + re.escape(first.lower()) + r"\b", passage):
            out.add(first)                       # e.g. "Berkshire", "Fervo", but not "Space" or "First"
    if isinstance(ticker, str) and len(ticker) >= 2:
        out.add(ticker)
    q = r"[\"\u201c]([^\"\u201d]{2,40}?)[,\.]?[\"\u201d]"
    for m in re.finditer(r"[\"\u201c](?:we|us|our|the company)[,\.]?[\"\u201d]", full_text[:800000], re.I):
        win = full_text[max(0, m.start() - 160):m.end() + 80]
        for t in re.findall(q, win):
            t = t.strip(" ,.")
            if (t and t.lower() not in GENERIC and t[0].isupper() and len(t.split()) <= 4 and len(t) >= 3
                    and not re.search(r"\b(?:act|agreement|plan|notes?|units?|shares?|stock|offering|program|facility|"
                                      r"transactions?|reorgani[sz]ation|separation|distribution|merger|spin-?off)\b", t, re.I)):
                out.add(t)
    return sorted(out, key=lambda x: (-len(x), x))          # deterministic order


def mask_names(text, names):
    """replace the company's own names by "the Company".  Matching is case-sensitive (as written,
    Title Case or UPPER CASE) so that ordinary words such as "via" survive when a name is "Via"."""
    forms = []
    for n in names:
        for v in {n, n.title() if n.isupper() and len(n) > 4 else n, n.upper() if len(n) > 4 else n}:
            forms.append(v)
    for v in sorted(set(forms), key=lambda x: (-len(x), x)):
        text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?![A-Za-z0-9])", "the Company", text)
    return text


# ------------------------------------------------------------------ embeddings
def embed_texts(texts, model_key, device="cpu"):
    import torch
    from transformers import AutoModel, AutoTokenizer
    repo, rev, pooling, prefix, maxlen = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    mod = AutoModel.from_pretrained(repo, revision=rev).to(device).eval()
    torch.manual_seed(0)
    out = []
    for t in texts:
        words = t.split()
        step = 280 if maxlen >= 512 else 200          # words per chunk, fits the token limit
        chunks = [" ".join(words[i:i + step]) for i in range(0, max(len(words), 1), step)] or [""]
        vecs, wts = [], []
        for ch in chunks:
            enc = tok(prefix + ch, truncation=True, max_length=maxlen, return_tensors="pt").to(device)
            with torch.no_grad():
                h = mod(**enc).last_hidden_state[0]
            if pooling == "cls":
                v = h[0]
            else:
                msk = enc["attention_mask"][0].unsqueeze(-1).float()
                v = (h * msk).sum(0) / msk.sum()
            v = torch.nn.functional.normalize(v, dim=0)
            vecs.append(v.cpu().numpy().astype(np.float64))
            wts.append(len(ch.split()))
        v = np.average(np.array(vecs), axis=0, weights=np.array(wts, float))
        out.append(v / np.linalg.norm(v))
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="external.parquet")
    ap.add_argument("--ua", required=True)
    ap.add_argument("--cache", default="edgar_cache")
    ap.add_argument("--models", default="bge")      # also tried: gte, mpnet (weaker in validation)
    ap.add_argument("--skip-embed", action="store_true")
    a = ap.parse_args()
    comp = pd.read_csv(os.path.join(a.data, "companies.csv"), dtype={"stock_id": str, "sec_cik": str})
    ed = Edgar(a.ua, a.cache)
    rows = []
    for i, r in comp.iterrows():
        sub, fl = ed.filings(r.sec_cik)
        if r.status == "established":
            plan = {"final": (ANNUAL, CUTOFF_FINAL)}
            plan.update({v: (ANNUAL, d) for v, d in BT_CUTOFFS.items()})
        else:
            plan = {"final": (REGISTR, r.listing_date)}
        picked = {}
        for ver, (forms, before) in plan.items():
            cands = candidates(fl, forms, before)
            if cands.empty:
                sub, fl = ed.filings(r.sec_cik, older=True)
                cands = candidates(fl, forms, before)
            if cands.empty:
                print(f"  !! {r.stock_id} {r.ticker} {ver}: no {forms[0]}-type filing before {before}")
                continue
            best = None
            for _, f in cands.head(5).iterrows():      # newest first; skip exhibit-only amendments
                if f.accessionNumber not in picked:
                    hdr = parse_header(ed.header(r.sec_cik, f.accessionNumber))
                    html = ed.document(r.sec_cik, f.accessionNumber, f.primaryDocument) or ""
                    text = html_to_text(html) if f.primaryDocument.lower().endswith((".htm", ".html", ".xml")) else html
                    passage, how = extract(text, f.form, r.company_name)
                    terms = offering_terms(text) if r.status != "established" else {}
                    names = name_variants(r.company_name, r.ticker, text, passage)
                    picked[f.accessionNumber] = dict(form=f.form, accession=f.accessionNumber, filing_date=f.filingDate,
                                                     document=f.primaryDocument, parse=how, text=passage,
                                                     n_words=len(passage.split()), names="|".join(names),
                                                     text_masked=mask_names(passage, names), **hdr, **terms)
                rec = picked[f.accessionNumber]
                if best is None or (best["parse"] in ("fallback", "overview") and rec["parse"] in ("section", "identity")):
                    best = rec
                if rec["parse"] in ("section", "identity") and rec["n_words"] >= 300:
                    break
            rows.append(dict(stock_id=r.stock_id, version=ver, cutoff=before, **best))
        print(f"{i + 1:3d}/{len(comp)} {r.stock_id} {str(r.ticker):6s} " +
              " ".join(f"{rw['version']}:{rw['form']}@{rw['filing_date']}({rw['parse']},{rw['n_words']}w,SIC {rw['sic']})" for rw in rows if rw['stock_id'] == r.stock_id))
    df = pd.DataFrame(rows)
    # embed each distinct passage once per model
    if not a.skip_embed:
        uniq = df.drop_duplicates("accession")[["accession", "text_masked"]].reset_index(drop=True)
        for mk in a.models.split(","):
            print("embedding with", mk, MODELS[mk][0], "@", MODELS[mk][1])
            ev = embed_texts(uniq.text_masked.tolist(), mk)
            m1 = dict(zip(uniq.accession, ev))
            df[f"emb_{mk}"] = df.accession.map(lambda x: m1[x].astype(np.float32).tolist())
            df.to_parquet(a.out, index=False)          # save after each model
    keep = ["stock_id", "version", "cutoff", "form", "accession", "filing_date", "document", "parse", "sic", "sic_desc",
            "state_inc", "biz_state", "exchange", "price_low", "price_high", "shares_offered", "names", "n_words", "text",
            "text_masked"] + [c for c in df.columns if c.startswith("emb_")]
    df = df.reindex(columns=keep)
    df.to_parquet(a.out, index=False)
    print("wrote", a.out, df.shape, f"{os.path.getsize(a.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
