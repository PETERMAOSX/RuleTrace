"""FineDiving driver for drs_dump (dive_eval's own __main__ is a separate namespace, so call run() from the imported module)."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dive_eval as E
RU, PD, SPLIT, OUT = sys.argv[1:5]
E.run(json.load(open(RU))["rules"], PD, SPLIT, OUT)
