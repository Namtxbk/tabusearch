"""Tong hop anh huong cua kich thuoc tabu co so (tau0) toi hieu qua thuat toan.

Doc cac file report/report_<mode>_sample<N>_tabu<K>_seed<S>_*.txt sinh ra boi scripts/run_tabu_size.ps1,
nhom theo kich thuoc bai toan n (6, 10, 12, 20, 50, 100) + dong Tong, va theo tung gia tri tau0.

Cach dung: python report/tong_hop_tabu_size.py [mode] [sample] [tabu1,tabu2,...] [seed1,seed2,...]
Vi du:     python report/tong_hop_tabu_size.py seq 1000 3,5,7,9,11,15 1,2,3,4,5
Ket qua: report/so_sanh_tabu_size.csv, report/so_sanh_tabu_size.md
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODE = sys.argv[1] if len(sys.argv) > 1 else "seq"
SAMPLE = sys.argv[2] if len(sys.argv) > 2 else "1000"
TABUS = (sys.argv[3] if len(sys.argv) > 3 else "3,5,7,9,11,15").split(",")
SEEDS = (sys.argv[4] if len(sys.argv) > 4 else "1,2,3,4,5").split(",")
ROW = re.compile(r"^\d+\.\d+\.\d+\s")


def parse(path):
    rows = {}
    in_table = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("BANG TONG HOP"):
                in_table = True
            elif line.startswith("CHI TIET"):
                break
            if in_table and ROW.match(line):
                tok = line.split()
                feas = tok[-8]
                rows[tok[0]] = {"n": int(tok[1]), "time": float(tok[4]),
                                "ok": feas != "-", "z": float(feas) if feas != "-" else None}
    return rows


def latest(tb, seed):
    files = sorted(glob.glob(os.path.join(HERE, f"report_{MODE}_sample{SAMPLE}_tabu{tb}_seed{seed}_*.txt")))
    if not files:
        sys.exit(f"Khong tim thay report cho mode={MODE} tabu={tb} seed={seed}")
    return files[-1]


data = {tb: [parse(latest(tb, s)) for s in SEEDS] for tb in TABUS}
names = list(data[TABUS[0]][0].keys())
groups = sorted({data[TABUS[0]][0][x]["n"] for x in names})


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def summarize(insts):
    """Tra ve dict cac cot cho mot tap instance (mot nhom hoac toan bo)."""
    R = len(SEEDS)
    valid = [x for x in insts if all(data[tb][r][x]["ok"] for tb in TABUS for r in range(R))]
    out = {"inst": len(insts), "valid": len(valid)}
    for tb in TABUS:
        sums = [sum(data[tb][r][x]["z"] for x in valid) for r in range(R)]
        out[tb + "_best"] = min(sums) if valid else None
        out[tb + "_avg"] = mean(sums) if valid else None
        out[tb + "_std"] = (
            (mean([(s - mean(sums)) ** 2 for s in sums])) ** 0.5 if valid and len(sums) > 1 else 0.0
        )
        out[tb + "_infeas"] = sum(not data[tb][r][x]["ok"] for x in insts for r in range(R))
        out[tb + "_time"] = mean([sum(data[tb][r][x]["time"] for x in insts) for r in range(R)])
    # tau0 co tong makespan trung binh nho nhat trong nhom nay
    ranked = sorted(TABUS, key=lambda tb: out[tb + "_avg"] if out[tb + "_avg"] is not None else float("inf"))
    out["best_tabu"] = ranked[0] if valid else None
    return out


rows = [(str(n), summarize([x for x in names if data[TABUS[0]][0][x]["n"] == n])) for n in groups]
rows.append(("Tong", summarize(names)))


def f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


hdr = ["n", "So_inst", "Inst_tinh_tong"]
for tb in TABUS:
    hdr += [f"tau0={tb}_best", f"tau0={tb}_avg", f"tau0={tb}_std", f"tau0={tb}_time(s)", f"tau0={tb}_khong_hople"]
hdr += ["tau0_tot_nhat"]

lines = []
for n, o in rows:
    row = [n, str(o["inst"]), str(o["valid"])]
    for tb in TABUS:
        row += [f(o[tb + "_best"]), f(o[tb + "_avg"]), f(o[tb + "_std"]), f(o[tb + "_time"]), str(o[tb + "_infeas"])]
    row.append(str(o["best_tabu"]))
    lines.append(row)

with open(os.path.join(HERE, "so_sanh_tabu_size.csv"), "w", encoding="utf-8-sig") as fp:
    fp.write(",".join(hdr) + "\n")
    for l in lines:
        fp.write(",".join(l) + "\n")

with open(os.path.join(HERE, "so_sanh_tabu_size.md"), "w", encoding="utf-8") as fp:
    fp.write(f"# Anh huong kich thuoc tabu tau0 (mode={MODE}, sample={SAMPLE}, "
             f"tau0 in {{{','.join(TABUS)}}}, seeds={','.join(SEEDS)})\n\n")
    fp.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
    for l in lines:
        fp.write("| " + " | ".join(l) + " |\n")
    fp.write("\nInstance bi loai khoi tong (co lan chay khong hop le o it nhat 1 gia tri tau0):\n")
    R = len(SEEDS)
    for x in names:
        bad = {tb: sum(not data[tb][r][x]["ok"] for r in range(R)) for tb in TABUS}
        if any(bad.values()):
            detail = ", ".join(f"tau0={tb}: {c}/{R}" for tb, c in bad.items() if c)
            fp.write(f"- {x}: {detail}\n")

print(open(os.path.join(HERE, "so_sanh_tabu_size.md"), encoding="utf-8").read())
