"""INT8 quantization of the pooled 43-subject CNN (deployment block).

Loads results/cnn_full43.pt. Reports for FP32 and INT8:
  serialized size, within-day + cross-day window/trial accuracy,
  single-window latency on this VM's CPU (indicative only, x86).
Tries static PTQ first (QuantStub, conv+bn+relu fusion, calibration on
Session-1 train windows); falls back to dynamic quantization if the
quantized 1D ops are unavailable, and says so in the output.
Writes results/quantization.json.
"""
import io
import json
import time
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from train_cnn import Net, WinDS, evaluate, trial_acc  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache"
PARTS = list(range(1, 44))


class QuantNet(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.base = base
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        return self.dequant(self.base(self.quant(x)))


def load_norm(session, lo, hi, mu, sd, parts):
    xs, ys, ks = [], [], []
    for p in parts:
        d = np.load(CACHE / f"s{session}_p{p}.npz")
        m = (d["trial"] >= lo) & (d["trial"] <= hi)
        xs.append(((d["raw"][m].astype(np.float32) - mu) / sd).astype(np.float16))
        ys.append(d["label"][m])
        ks.append(d["label"][m] * 10 + d["trial"][m] + p * 10000)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ks)


@torch.no_grad()
def evaluate_session(model, session, mu, sd):
    model.eval()
    preds, ys, ks = [], [], []
    for p in PARTS:
        d = np.load(CACHE / f"s{session}_p{p}.npz")
        X = ((d["raw"].astype(np.float32) - mu) / sd).astype(np.float16)
        y = d["label"]
        k = y * 10 + d["trial"] + p * 10000
        loader = DataLoader(WinDS(X, y, k), batch_size=512)
        for xb, yb, kb in loader:
            preds.append(model(xb).argmax(1).numpy())
            ys.append(np.array(yb))
            ks.append(np.array(kb))
        del X
    pred = np.concatenate(preds)
    y = np.concatenate(ys)
    k = np.concatenate(ks)
    return {"win_acc": float((pred == y).mean()),
            "trial_acc": trial_acc(pred, k, y)}


def size_kb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024.0


@torch.no_grad()
def latency_ms(model, X, reps=200):
    model.eval()
    x = torch.from_numpy(X[:1].astype(np.float32))
    for _ in range(20):
        model(x)
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    return (time.perf_counter() - t0) / reps * 1000.0


def full_eval(model, mu, sd, Xva, yva, kva):
    va = DataLoader(WinDS(Xva, yva, kva), batch_size=512)
    return {"within_day": evaluate(model, va),
            "cross_day_s2": evaluate_session(model, 2, mu, sd),
            "cross_day_s3": evaluate_session(model, 3, mu, sd)}


def main():
    ck = torch.load(ROOT / "results" / "cnn_full43.pt", weights_only=False)
    mu, sd = ck["mu"], ck["sd"]
    Xva, yva, kva = load_norm(1, 6, 7, mu, sd, PARTS)
    Xcal, _, _ = load_norm(1, 1, 5, mu, sd, PARTS[:6])  # calibration subset

    fp32 = Net()
    fp32.load_state_dict(ck["state_dict"])
    fp32.eval()
    out = {"fp32": {"size_kb": size_kb(fp32),
                    "latency_ms_per_window": latency_ms(fp32, Xva),
                    **full_eval(fp32, mu, sd, Xva, yva, kva)}}
    print("FP32 done:", json.dumps(out["fp32"]["within_day"]), flush=True)

    # ---- static PTQ attempt
    try:
        qbase = Net()
        qbase.load_state_dict(ck["state_dict"])
        qm = QuantNet(qbase)
        qm.eval()
        qm.qconfig = torch.ao.quantization.get_default_qconfig("fbgemm")
        # fuse conv+bn+relu inside each block of qbase.net
        mods = list(qbase.net)
        fuse_list = []
        for i in range(0, len(mods) - 1, 4):
            if isinstance(mods[i], nn.Conv1d):
                fuse_list.append([f"net.{i}", f"net.{i+1}", f"net.{i+2}"])
        torch.ao.quantization.fuse_modules_qat if False else None
        from torch.ao.quantization import fuse_modules
        fuse_modules(qbase, fuse_list, inplace=True)
        torch.ao.quantization.prepare(qm, inplace=True)
        cal = DataLoader(WinDS(Xcal, np.zeros(len(Xcal), dtype=int),
                               np.zeros(len(Xcal), dtype=int)), batch_size=256)
        with torch.no_grad():
            for xb, _, _ in cal:
                qm(xb)
        torch.ao.quantization.convert(qm, inplace=True)
        qm.eval()
        out["int8_static"] = {"size_kb": size_kb(qm),
                              "latency_ms_per_window": latency_ms(qm, Xva),
                              **full_eval(qm, mu, sd, Xva, yva, kva)}
        print("INT8 static done:", json.dumps(out["int8_static"]["within_day"]),
              flush=True)
    except Exception as e:  # noqa: BLE001
        out["int8_static_error"] = f"{type(e).__name__}: {e}"
        print("static PTQ failed:", out["int8_static_error"], flush=True)
        dyn = torch.ao.quantization.quantize_dynamic(
            fp32, {nn.Linear}, dtype=torch.qint8)
        dyn.eval()
        out["int8_dynamic"] = {"size_kb": size_kb(dyn),
                               "latency_ms_per_window": latency_ms(dyn, Xva),
                               **full_eval(dyn, mu, sd, Xva, yva, kva)}
        print("INT8 dynamic done:", json.dumps(out["int8_dynamic"]["within_day"]),
              flush=True)

    outp = ROOT / "results" / "quantization.json"
    outp.write_text(json.dumps(out, indent=2))
    print("wrote", outp, flush=True)


if __name__ == "__main__":
    main()
