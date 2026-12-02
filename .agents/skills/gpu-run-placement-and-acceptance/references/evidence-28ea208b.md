b["reserved_gpu_seconds"] = sum(j["reserved_gpu_s"] for j in b["jobs"] if j["state"] in ("reserved", "submitted", "running"))
assert b["reserved_gpu_seconds"] + b["accounted_gpu_seconds"] <= b["gpu_seconds_cap"]
json.dump(b, open(f"{E}/budget.json", "w"), indent=2)
print("accounted", b["accounted_gpu_seconds"], "reserved", b["reserved_gpu_seconds"])
... "note": "guard requeues count cumulatively; each try's run time is accounted"
accounted 20 reserved 5700
The two fuse2 jobs cost 20 GPU-seconds in total; nothing else is spent or reserved.