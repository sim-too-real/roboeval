import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    d = json.load(f)

print("policy:", d["policy_id"] + "@" + d["policy_revision"])
print("suite:", d["suite_id"] + "@" + d["suite_revision"])
print("episodes:", len(d["episodes"]))
print("wallclock:", round(d["wallclock_s"], 1), "s")
print("git_commit:", d["manifest"]["git_commit"])
print("gpu:", d["manifest"]["gpu_model"])
print("python:", d["manifest"]["python_version"])
print("platform:", d["manifest"]["platform"][:70])
print("pip pkgs:", len(d["manifest"]["pip_freeze"]))
print()
print("--- metrics ---")
for m in d["metrics"]:
    print(f"  {m['name']:20s} = {m['value']:.4f} {m['unit']}")
print()
print("--- per task ---")
tasks = {}
for e in d["episodes"]:
    tasks.setdefault(e["task"], []).append(e["success"])
for t, s in tasks.items():
    print(f"  {t[:65]:65s} {sum(s)}/{len(s)}")
