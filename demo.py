import glob, os
from triage import triage
attempts = {"job-102.log": 2}  # this job already had two automatic restarts
for path in sorted(glob.glob("data/logs/*.log")):
    name = os.path.basename(path)
    r = triage(open(path).read(), attempts.get(name, 0))
    print(f"{name}  {r['id']:12} risk={r['risk']:7} -> {r['action'].upper():5}  {r['fix']}")
    if r.get("note"):
        print(f"{'':12}{r['note']}")
