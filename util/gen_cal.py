"""Generate a standard calibration tensor with a standalone tokenizer bridge.

Usage: python util/gen_cal.py <tekken.json> <out.safetensors>
"""
import argparse, os, struct, subprocess, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from exllamav3.conversion.calibration_data import get_default_calibration
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
BRIDGE = os.path.join(HERE, "tok_tekken_bridge")


class BridgeTokenizer:
    actual_vocab_size = 262144

    def __init__(self, tekken):
        self.p = subprocess.Popen(
            [BRIDGE, tekken],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def encode(self, text, add_bos=False, add_eos=False):
        b = text.encode("utf-8")
        if len(b) == 0:
            ids = []
        else:
            self.p.stdin.write(struct.pack("<I", len(b))); self.p.stdin.write(b); self.p.stdin.flush()
            n = struct.unpack("<I", self.p.stdout.read(4))[0]
            raw = self.p.stdout.read(4 * n)
            ids = list(struct.unpack("<" + "i" * n, raw)) if n else []
        if add_bos: ids = [1] + ids
        if add_eos: ids = ids + [2]
        return torch.tensor([ids], dtype=torch.long)

    def close(self):
        self.p.stdin.write(struct.pack("<I", 0)); self.p.stdin.flush(); self.p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tekken")
    ap.add_argument("output")
    ap.add_argument("--rows", type=int, default=250)
    ap.add_argument("--cols", type=int, default=2048)
    args = ap.parse_args()

    tok = BridgeTokenizer(args.tekken)
    rows = get_default_calibration({"cal_rows": args.rows, "cal_cols": args.cols}, tok)
    print("rows", len(rows), rows[0].shape)
    x = torch.cat([r if r.shape[1] == args.cols else r for r in rows], dim=0)
    print("stack", tuple(x.shape), "max", int(x.max()), "min", int(x.min()))
    save_file({"input_ids": x}, args.output)
    print("saved")
    tok.close()


if __name__ == "__main__":
    main()
