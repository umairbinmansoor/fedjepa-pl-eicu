# Measure PhysioNet download throughput from Kaggle: single stream vs segmented (aria2c) vs parallel files.
import subprocess, time, os
def sh(c): return subprocess.run(c, shell=True, text=True, capture_output=True)
sh("apt-get install -y -qq aria2 > /dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq aria2 > /dev/null)")
U = "https://physionet.org/files/eicu-crd-demo/2.0.1/"
os.makedirs("/tmp/t", exist_ok=True)
def timed(label, cmd, files):
    for f in files:
        if os.path.exists(f"/tmp/t/{f}"): os.remove(f"/tmp/t/{f}")
    t = time.time(); r = sh(cmd); dt = time.time() - t
    mb = sum(os.path.getsize(f"/tmp/t/{f}") for f in files if os.path.exists(f"/tmp/t/{f}")) / 1e6
    print(f"{label}: {mb:.1f} MB in {dt:.0f} s = {mb/dt:.2f} MB/s  rc={r.returncode}", flush=True)
timed("single wget", f"wget -q -O /tmp/t/vitalPeriodic.csv.gz {U}vitalPeriodic.csv.gz", ["vitalPeriodic.csv.gz"])
for x in (8, 16):
    timed(f"aria2c -x{x} -s{x}", f"aria2c -q -x{x} -s{x} -k1M -d /tmp/t -o vitalPeriodic.csv.gz {U}vitalPeriodic.csv.gz", ["vitalPeriodic.csv.gz"])
fs = ["nurseCharting.csv.gz", "lab.csv.gz", "vitalPeriodic.csv.gz", "intakeOutput.csv.gz"]
open("/tmp/t/list", "w").write("".join(f"{U}{f}\n  out={f}\n" for f in fs))
timed("aria2c 4 files x8 each", "aria2c -q -j4 -x8 -s8 -k1M -d /tmp/t -i /tmp/t/list", fs)
