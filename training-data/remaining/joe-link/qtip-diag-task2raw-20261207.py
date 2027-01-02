import json, collections

PATH = r"~\joe-link-output\qtip-grading\task2-normal-raw.json"

try:
    with open(PATH, encoding="utf-8", errors="replace") as f:
        raw = f.read()
    d = json.loads(raw)
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    markers = {}
    for m in ("</think>", "<think>", "im_end", "endoftext", "Reasoning effort", "The system"):
        markers[m] = reasoning.count(m) + content.count(m)
    tail = reasoning[-300:] if reasoning else ""
    reps = reasoning.count(tail) if tail else 0
    words = reasoning.split()
    top = [w for w, c in collections.Counter(words).most_common(8)]
    out = {
        "file_bytes": len(raw),
        "message_keys": sorted(msg.keys()),
        "finish_reason": ch.get("finish_reason"),
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "marker_counts": markers,
        "tail_300char_occurrences": reps,
        "top_words": top,
        "reasoning_head": reasoning[:800],
        "reasoning_tail": reasoning[-1500:],
    }
    print(json.dumps(out))
except Exception as e:
    print(json.dumps({"ok": False, "error": str(e)[:200]}))
