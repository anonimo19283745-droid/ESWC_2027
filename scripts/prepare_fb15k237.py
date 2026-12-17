import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse

from config import DATA_DIR

ap = argparse.ArgumentParser()
ap.add_argument("source", type=Path)
src = ap.parse_args().source
out = DATA_DIR / "FB15k-237"
out.mkdir(parents=True, exist_ok=True)


def rows(name):
    lines = (src / name).read_text(encoding="utf-8").splitlines()[1:]
    return [line.split() for line in lines if line.strip()]


names = {}
for source, target in (("entity2id.txt", "ent2id.txt"), ("relation2id.txt", "rel2id.txt")):
    pairs = rows(source)
    names[target] = {i: name for name, i in pairs}
    (out / target).write_text("".join(f"{name}\t{i}\n" for name, i in pairs), encoding="utf-8", newline="\n")
for split in ("train", "valid", "test"):
    triples = [(names["ent2id.txt"][h], names["rel2id.txt"][r], names["ent2id.txt"][t])
               for h, t, r in rows(f"{split}2id.txt")]
    (out / f"{split}.txt").write_text("".join("\t".join(x) + "\n" for x in triples), encoding="utf-8", newline="\n")
    print(f"{split}: {len(triples)} triples")
