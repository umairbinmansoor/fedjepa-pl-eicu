# Python driver: Kaggle API no longer accepts R kernels, so install R here and run cohort.R.
# MODE "demo": open eICU demo (no credentials).  MODE "full": eICU-CRD 2.0 with PhysioNet login from Kaggle Secrets.
import os, shutil, subprocess, sys, time
MODE = "__MODE__"
t0 = time.time()
def sh(cmd, check=True, show=True, env=None):
    if show: print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True, env=env)
    tail = (r.stdout + r.stderr).strip().splitlines()[-8:]
    print("\n".join(tail), flush=True)
    if check and r.returncode: sys.exit(f"command failed ({r.returncode})")
    return r
codename = sh("bash -c '. /etc/os-release; echo $VERSION_CODENAME'").stdout.strip()
if not shutil.which("Rscript"):
    sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq r-base-core r-base-dev "
       "libcurl4-openssl-dev libssl-dev libxml2-dev > /dev/null")
open(os.path.expanduser("~/.Rprofile"), "w").write(f'''options(repos = c(ethmds = "https://eth-mds.r-universe.dev",
  P3M = "https://packagemanager.posit.co/cran/__linux__/{codename}/latest"), Ncpus = 4,
  HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(), paste(getRversion(), R.version["platform"], R.version["arch"], R.version["os"])))
''')
DATA = "/tmp/ricu/eicu_demo" if MODE == "demo" else "/tmp/ricu/eicu"
os.makedirs(DATA, exist_ok=True)
if MODE == "demo":
    url, auth = "https://physionet.org/files/eicu-crd-demo/2.0.1/", ""
else:
    from kaggle_secrets import UserSecretsClient
    sec = UserSecretsClient()
    os.environ["PN_USER"] = sec.get_secret("PHYSIONET_USER")
    os.environ["PN_PASS"] = sec.get_secret("PHYSIONET_PASS")
    url, auth = "https://physionet.org/files/eicu-crd/2.0/", '--user="$PN_USER" --password="$PN_PASS"'
print("downloading", url, flush=True)
import re, urllib.request, base64
req = urllib.request.Request(url)
if MODE != "demo":
    tok = base64.b64encode(f"{os.environ['PN_USER']}:{os.environ['PN_PASS']}".encode()).decode()
    req.add_header("Authorization", "Basic " + tok)
listing = urllib.request.urlopen(req, timeout=120).read().decode()
files = sorted(set(re.findall(r'href="([A-Za-z]+\.csv\.gz)"', listing)))
print("tables listed:", len(files), flush=True)
tot = 0.0
for f in files:
    t1 = time.time()
    sh(f'wget -q -c --tries=5 {auth} -O {DATA}/{f} {url}{f}', show=False)
    mb = os.path.getsize(f"{DATA}/{f}") / 1e6; dt = time.time() - t1; tot += mb
    print(f"{f}: {mb:.1f} MB in {dt:.0f} s ({mb / max(dt, 1e-3):.2f} MB/s)", flush=True)
print(f"total {tot:.0f} MB", flush=True)
sh(f"ls {DATA} | head -40; du -sh {DATA}")
print("download done after", round((time.time() - t0) / 60, 1), "min", flush=True)
os.environ.pop("PN_USER", None); os.environ.pop("PN_PASS", None)
open("/kaggle/working/cohort.R", "w").write(R_CODE)
env = dict(os.environ, RICU_DATA_PATH="/tmp/ricu", RICU_SRC="eicu_demo" if MODE == "demo" else "eicu")
r = subprocess.run("Rscript /kaggle/working/cohort.R", shell=True, text=True, env=env)
print("Rscript exit", r.returncode, "after", round((time.time() - t0) / 60, 1), "min", flush=True)
rep = "/kaggle/working/report.json"
if os.path.exists(rep):
    print("REPORT", open(rep).read())
