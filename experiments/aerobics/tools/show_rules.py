import json, sys
J = json.load(open(sys.argv[1]))
for i, it in enumerate(J):
    print(i, f"C{it['combo']}E{it['eight']} b{it['beats']} {it['part']} {it['temporal']} | {it['text'][:46]}")
    for p in it.get("predicates", []):
        print("     P:", p.get("signal"), p.get("args"), p.get("op"), p.get("value"), p.get("tol"))
    if it.get("visual"): print("     V:", it["visual"][:80])
    if it.get("ambiguity"): print("     A:", it["ambiguity"][:100])
