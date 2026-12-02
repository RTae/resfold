"""A stand-in for US-align -outfmt 2 in tests/accuracy/test_port_accuracy_entity_map.py: it prints the TM-score of
usalign_stub.json for the run with no chain map, or for the map that -chainmap names."""
import json
import sys
from pathlib import Path

args = sys.argv[1:]
pred, ref = args[0], args[1]
table = json.loads(Path(__file__).with_name("usalign_stub.json").read_text())
if "-chainmap" in args:
    pairs = [x.split("\t") for x in Path(args[args.index("-chainmap") + 1]).read_text().splitlines() if x]
    tm = table["maps"][" ".join(f"{p}>{r}" for p, r in pairs)]
else:
    tm, text = table["free"]
    pairs = [x.split(">") for x in text.split()]
print("#PDBchain1\tPDBchain2\tTM1\tTM2\tRMSD\tID1\tID2\tIDali\tL1\tL2\tLali")
print(f"{pred}:{':'.join('1,' + p for p, _ in pairs)}\t{ref}:{':'.join('1,' + r for _, r in pairs)}\t0.8000\t{tm}"
      "\t1.00\t0.900\t0.900\t0.900\t12\t12\t12")
