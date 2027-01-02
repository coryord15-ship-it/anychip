#!/usr/bin/env python3
"""
harvest_anychip.py — AnyChip research harvester (dumb collector, no sorting).

Pulls fresh material from GitHub, arXiv, RSS feeds, and Hacker News into a
local folder of plain markdown files, so a research corpus builds up on THIS
machine over time. It does NOT rank, summarize, or judge anything — it just
collects, dedupes, and files. Sorting is a later job, done by a human or an AI
reading the folder.

Runs on stock Python 3.10+ (standard library only, nothing to install).
Works on Windows and Linux.

USAGE
    python harvest_anychip.py                # one harvest run
    python harvest_anychip.py --days 3       # GitHub: only items updated in last N days (default 2)
    python harvest_anychip.py --out D:\\corpus  # custom output folder (default: ./anychip-corpus)

Optional: set a GITHUB_TOKEN environment variable to raise the GitHub API
limit from 60 requests/hour to 5,000/hour. Not required — one run uses ~20.

Output layout:
    <out>/YYYY-MM-DD/github/<repo>.md     new issues/PRs/commits since last run
    <out>/YYYY-MM-DD/arxiv/<query>.md     new papers
    <out>/YYYY-MM-DD/feeds/<feed>.md      new feed items
    <out>/YYYY-MM-DD/hn/<term>.md         new Hacker News stories
    <out>/_seen.json                      dedupe index (do not delete)
    <out>/_harvest.log                    one line per run

Edit the lists below to change what gets harvested.
"""

import argparse
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from pathlib import Path

# --------------------------------------------------------------------------
# CONFIG — edit freely. Everything in these lists is harvested every run.
# --------------------------------------------------------------------------

GITHUB_REPOS = [
    "ROCm/rocm-libraries",      # hipBLASLt / rocBLAS / Tensile live here now
    "ROCm/rocm-systems",
    "ROCm/aiter",
    "ROCm/ROCm",
    "ggml-org/llama.cpp",
    "pytorch/pytorch",
    "triton-lang/triton",
    "sgl-project/sglang",
    "vllm-project/vllm",
    "ROCm/AMDMIGraphX",         # watch only (Cory: write-ups stay in his repo)
]

ARXIV_QUERIES = [
    "fp8 quantization",
    "low precision inference GPU",
    "GEMM kernel optimization",
    "mixed precision neural network",
    "GPU kernel autotuning",
    "number formats machine learning",
]

RSS_FEEDS = {
    "phoronix":        "https://www.phoronix.com/rss.php",
    "chipsandcheese":  "https://chipsandcheese.com/feed/",
    "servethehome":    "https://www.servethehome.com/feed/",
    "tomshardware":    "https://www.tomshardware.com/feeds/all",
    # NOTE: rocm.blogs.amd.com publishes no RSS feed (feed/feed.xml/rss.xml
    # all 404, verified Jan 1, 2027) — ROCm news arrives via the GitHub repos.
    "bleepingcomputer": "https://www.bleepingcomputer.com/feed/",
}

HN_TERMS = ["GPU", "ROCm", "FP8", "quantization", "llama.cpp", "AMD RDNA"]

# Light keyword tagger: if any of these appear in a title/body, the word is
# recorded in the item header as "tags: ..." — metadata only, no filtering.
KEYWORDS = [
    "fp8", "fp4", "bf16", "fp16", "tf32", "int8", "quantiz", "gemm",
    "hipblaslt", "rocblas", "tensile", "wmma", "gfx1201", "gfx1010",
    "rdna", "rocm", "kernel", "vram", "bandwidth", "nan", "perplexity",
]

USER_AGENT = "anychip-harvest/1.0 (personal research collector)"
HTTP_PAUSE_S = 0.7          # be polite between requests
PER_SOURCE_LIMIT = 50       # max new items filed per source per run

# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def fetch(url, accept="application/json"):
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Accept": accept})
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token and "api.github.com" in url:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "item"


def clean_text(raw, limit=4000):
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def tags_for(text):
    low = text.lower()
    return sorted({k for k in KEYWORDS if k in low})


def item_key(source, ident):
    return hashlib.sha256(f"{source}|{ident}".encode()).hexdigest()[:24]


class Corpus:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.seen_path = self.out / "_seen.json"
        self.seen = {}
        if self.seen_path.exists():
            try:
                self.seen = json.loads(self.seen_path.read_text(encoding="utf-8"))
            except Exception:
                self.seen = {}
        today = datetime.now().strftime("%Y-%m-%d")
        self.day_dir = self.out / today
        self.added = 0

    def add(self, section, source_slug, ident, title, url, date, body, tags):
        key = item_key(f"{section}/{source_slug}", ident)
        if key in self.seen:
            return False
        folder = self.day_dir / section
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{source_slug}.md"
        header = f"\n\n---\n## {title}\n- source: {section}/{source_slug}\n- date: {date}\n- link: {url}\n"
        if tags:
            header += f"- tags: {', '.join(tags)}\n"
        with path.open("a", encoding="utf-8") as f:
            f.write(header + "\n" + body.strip() + "\n")
        self.seen[key] = {"title": title, "url": url,
                          "filed": datetime.now(timezone.utc).isoformat()}
        self.added += 1
        return True

    def save(self):
        self.seen_path.write_text(json.dumps(self.seen, indent=1), encoding="utf-8")
        line = (f"{datetime.now(timezone.utc).isoformat()}  "
                f"run complete: {self.added} new items, {len(self.seen)} total seen\n")
        with (self.out / "_harvest.log").open("a", encoding="utf-8") as f:
            f.write(line)

# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------

def harvest_github(corpus, days):
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    for repo in GITHUB_REPOS:
        rs = slug(repo)
        try:
            raw = fetch(f"https://api.github.com/repos/{repo}/issues"
                        f"?state=all&sort=updated&direction=desc&per_page={PER_SOURCE_LIMIT}")
            for it in json.loads(raw):
                if it.get("updated_at", "") < since:
                    continue
                kind = "PR" if "pull_request" in it else "issue"
                body = (f"[{kind} #{it['number']}] state: {it['state']}\n\n"
                        + clean_text(it.get("body") or ""))
                corpus.add("github", rs, f"issue-{it['number']}-{it['updated_at']}",
                           f"{repo} #{it['number']}: {it['title']}",
                           it["html_url"], it["updated_at"], body,
                           tags_for(it["title"] + " " + (it.get("body") or "")))
            time.sleep(HTTP_PAUSE_S)
            raw = fetch(f"https://api.github.com/repos/{repo}/commits?per_page=25")
            for c in json.loads(raw):
                msg = (c.get("commit", {}).get("message") or "").strip()
                date = c.get("commit", {}).get("author", {}).get("date", "")
                corpus.add("github", rs, f"commit-{c['sha']}",
                           f"{repo} commit: {msg.splitlines()[0] if msg else c['sha'][:8]}",
                           c["html_url"], date, clean_text(msg, 1500),
                           tags_for(msg))
        except Exception as e:
            print(f"  github {repo}: FAILED ({e})", file=sys.stderr)
        time.sleep(HTTP_PAUSE_S)


def harvest_arxiv(corpus):
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for q in ARXIV_QUERIES:
        qs = slug(q)
        try:
            url = ("http://export.arxiv.org/api/query?search_query=all:"
                   + urllib.request.quote(q)
                   + f"&sortBy=submittedDate&sortOrder=descending&max_results=25")
            root = ET.fromstring(fetch(url, accept="application/atom+xml"))
            for entry in root.findall("a:entry", ns):
                title = clean_text(entry.findtext("a:title", "", ns), 300)
                link = entry.findtext("a:id", "", ns)
                date = entry.findtext("a:published", "", ns)
                summary = clean_text(entry.findtext("a:summary", "", ns))
                corpus.add("arxiv", qs, link, title, link, date, summary,
                           tags_for(title + " " + summary))
        except Exception as e:
            print(f"  arxiv '{q}': FAILED ({e})", file=sys.stderr)
        time.sleep(HTTP_PAUSE_S)


def harvest_feeds(corpus):
    for name, url in RSS_FEEDS.items():
        try:
            root = ET.fromstring(fetch(url, accept="application/rss+xml, application/atom+xml"))
            items = root.iter("item")
            count = 0
            for it in items:
                if count >= PER_SOURCE_LIMIT:
                    break
                title = clean_text(it.findtext("title") or "", 300)
                link = (it.findtext("link") or "").strip()
                date = it.findtext("pubDate") or it.findtext(
                    "{http://www.w3.org/2005/Atom}published") or ""
                desc = clean_text(it.findtext("description") or "")
                if not link:
                    continue
                if corpus.add("feeds", name, link, title, link, date, desc,
                              tags_for(title + " " + desc)):
                    count += 1
            # Atom feeds use <entry> instead of <item>
            for entry in root.iter("{http://www.w3.org/2005/Atom}entry"):
                if count >= PER_SOURCE_LIMIT:
                    break
                title = clean_text(entry.findtext(
                    "{http://www.w3.org/2005/Atom}title") or "", 300)
                link = ""
                for lnk in entry.iter("{http://www.w3.org/2005/Atom}link"):
                    if lnk.get("rel") in (None, "alternate"):
                        link = lnk.get("href", "")
                        break
                date = entry.findtext("{http://www.w3.org/2005/Atom}published") or ""
                desc = clean_text(entry.findtext(
                    "{http://www.w3.org/2005/Atom}summary") or "")
                if link and corpus.add("feeds", name, link, title, link, date,
                                       desc, tags_for(title + " " + desc)):
                    count += 1
        except Exception as e:
            print(f"  feed {name}: FAILED ({e})", file=sys.stderr)
        time.sleep(HTTP_PAUSE_S)


def harvest_hn(corpus):
    since = int((datetime.now(timezone.utc) - timedelta(days=2)).timestamp())
    for term in HN_TERMS:
        ts = slug(term)
        try:
            url = ("https://hn.algolia.com/api/v1/search_by_date?tags=story"
                   f"&numericFilters=created_at_i>{since}&hitsPerPage=25"
                   f"&query={urllib.request.quote(term)}")
            data = json.loads(fetch(url))
            for hit in data.get("hits", []):
                title = hit.get("title") or hit.get("story_title") or ""
                link = hit.get("url") or (
                    f"https://news.ycombinator.com/item?id={hit.get('objectID')}")
                body = (f"points: {hit.get('points')}  comments: {hit.get('num_comments')}\n"
                        f"HN thread: https://news.ycombinator.com/item?id={hit.get('objectID')}")
                corpus.add("hn", ts, str(hit.get("objectID")), title, link,
                           hit.get("created_at", ""), body, tags_for(title))
        except Exception as e:
            print(f"  hn '{term}': FAILED ({e})", file=sys.stderr)
        time.sleep(HTTP_PAUSE_S)

# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="AnyChip research harvester (collector only)")
    ap.add_argument("--out", default=str(Path(__file__).parent / "anychip-corpus"),
                    help="output folder (default: ./anychip-corpus next to this script)")
    ap.add_argument("--days", type=int, default=2,
                    help="GitHub lookback window in days (default 2)")
    args = ap.parse_args()

    corpus = Corpus(args.out)
    print(f"Harvesting into {corpus.out} ...")
    harvest_github(corpus, args.days)
    print("  github done")
    harvest_arxiv(corpus)
    print("  arxiv done")
    harvest_feeds(corpus)
    print("  feeds done")
    harvest_hn(corpus)
    print("  hn done")
    corpus.save()
    print(f"Done: {corpus.added} new items filed under {corpus.day_dir}")


if __name__ == "__main__":
    main()
