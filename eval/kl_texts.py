"""Tokenize the four KL texts (code, English doc, Chinese, chat) into ~1K-token id files.
   Run with Strata's terminal venv:  python kl_texts.py STRATA_REPO TOKENIZER_DIR texts-src.json OUTDIR"""
import json, re, sys
from pathlib import Path
repo, tdir, src, out = map(Path, sys.argv[1:5])
sys.path.insert(0, str(repo / "terminal/tools"))
import strata_tokenizer as ST
import jinja2
vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
tokens = [None] * len(vocab)
for t, i in vocab.items(): tokens[i] = t
tcfg = json.loads((tdir / "tokenizer.json").read_text(encoding="utf-8"))
tok = ST.Tokenizer(tokens, (tdir / "merges.txt").read_text(encoding="utf-8").split("\n"),
                   json.loads((tdir / "token_type.json").read_text()), tcfg.get("pre") or "qwen35",
                   tcfg.get("special_ids") or None, normalizer=tcfg.get("normalizer"))
s = json.loads(src.read_text(encoding="utf-8"))
tmpl = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"]).from_string(re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", (tdir / "chat_template.jinja").read_text(encoding="utf-8")))
chat = tmpl.render(messages=s["chat"], add_generation_prompt=False, reasoning_effort="off", bos_token="", eos_token="")
texts = {
    "code": (repo / "terminal/tools/strata_tokenizer.py").read_text(encoding="utf-8")[:5000],
    "doc": (repo / "docs/HOW_IT_WORKS.md").read_text(encoding="utf-8")[2000:7500],
    "zh": s["zh"],
    "chat": chat,
}
out.mkdir(parents=True, exist_ok=True)
for k, v in texts.items():
    ids = tok.encode(v, parse_special=(k == "chat"))[:1024]
    (out / f"{k}.ids").write_text(",".join(map(str, ids)))
    print(k, len(ids))
