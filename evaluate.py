"""Honest evaluation: python evaluate.py
Reports BOTH held-out sets. The blind set was written after the model was frozen."""
import json
import time

from voiceops.eval_set import EVAL
from voiceops.eval_set_blind import EVAL_BLIND
from voiceops.nlu import IntentModel

m = IntentModel()


def score(name, data):
    y_true = [y for _, y in data]
    t0 = time.perf_counter()
    y_pred = [m.predict(x).intent for x, _ in data]
    lat = (time.perf_counter() - t0) / len(data) * 1000
    ins = [(a, b) for a, b in zip(y_true, y_pred) if a != "fallback"]
    oos = [(a, b) for a, b in zip(y_true, y_pred) if a == "fallback"]
    r = {"set": name, "utterances": len(data),
         "accuracy": round(sum(a == b for a, b in zip(y_true, y_pred)) / len(data), 4),
         "in_scope_accuracy": round(sum(a == b for a, b in ins) / len(ins), 4),
         "out_of_scope_rejection": round(sum(b == "fallback" for _, b in oos) / len(oos), 4),
         "mean_nlu_latency_ms": round(lat, 3),
         "errors": [(x, t, p) for (x, t), p in zip(data, y_pred) if t != p]}
    return r


out = {"train_utterances": m.n_train, "threshold": m.threshold,
       "dev_set": score("dev (used while tuning)", EVAL), "blind_set": score("blind (written after freezing)", EVAL_BLIND)}
for k in ("dev_set", "blind_set"):
    r = out[k]
    print(f"{r['set']}: n={r['utterances']} acc={r['accuracy']} in-scope={r['in_scope_accuracy']} "
          f"OOS-reject={r['out_of_scope_rejection']} latency={r['mean_nlu_latency_ms']}ms")
    for e in r["errors"]: print("   miss:", e)
json.dump(out, open("eval_results.json", "w"), indent=2)
