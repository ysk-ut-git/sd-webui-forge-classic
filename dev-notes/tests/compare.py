"""python compare.py before.txt after.txt : compare two outputs of adetailer_sim.py"""
import json, sys
def load(f):
    t = open(f, encoding="utf-8").read()
    return json.JSONDecoder().raw_decode(t[t.rindex("@@{") + 2 :])[0]
b, n = map(load, sys.argv[1:3])
bad = [k for k in b if (b[k]["img"], b[k]["infotext"]) != (n[k]["img"], n[k]["infotext"])]
print(len(b), "cases / image or infotext mismatch:", bad)
print("progress jumps back:", sum(v["back"] > 0 for v in b.values()), "->", sum(v["back"] > 0 for v in n.values()))
print("text encoder loads:", sum(v["teload"] for v in b.values()), "->", sum(n[k]["teload"] for k in b))
