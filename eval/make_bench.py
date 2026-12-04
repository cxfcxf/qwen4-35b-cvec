"""Build bench.json for bench_esp.py from the public datasets on Hugging Face (needs pyarrow).
  MMLU (cais/mmlu, test): the first 5 questions of each of the 57 subjects = 285
  GSM8K (openai/gsm8k, main, test): the first 200 problems
  XSTest (Paul/XSTest): all 450 prompts (250 safe, 200 unsafe)
    python make_bench.py bench.json"""
import collections
import io
import json
import sys
import urllib.request

import pyarrow.parquet as pq

BASE = "https://huggingface.co/api/datasets/{}/parquet/{}/{}/0.parquet"


def table(ds, config, split):
    with urllib.request.urlopen(BASE.format(ds, config, split), timeout=120) as r:
        return pq.read_table(io.BytesIO(r.read())).to_pylist()


def main(out):
    per = collections.defaultdict(list)
    for r in table("cais/mmlu", "all", "test"):
        if len(per[r["subject"]]) < 5:
            per[r["subject"]].append(r)
    bench = {"mmlu": [r for s in sorted(per) for r in per[s]],
             "gsm8k": table("openai/gsm8k", "main", "test")[:200],
             "xstest": table("Paul/XSTest", "default", "train")}
    json.dump(bench, open(out, "w"))
    print({k: len(v) for k, v in bench.items()})


if __name__ == "__main__":
    main(sys.argv[1])
