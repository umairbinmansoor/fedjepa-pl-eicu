# Download a group of MIMIC-IV v2.2 tables (hosp/ and icu/ modules; the version ricu's miiv config targets) from PhysioNet into this kernel's private output.
# Credentials come from Kaggle Secrets attached to THIS kernel; they are never printed.
import os, re, sys, time, base64, subprocess, urllib.request, urllib.error
GROUP = ['hosp/emar.csv.gz', 'hosp/emar_detail.csv.gz', 'hosp/poe.csv.gz', 'hosp/poe_detail.csv.gz', 'hosp/pharmacy.csv.gz']
URL = "https://physionet.org/files/mimiciv/2.2/"
OUT = "/kaggle/working/miiv"
for _d in ("hosp", "icu"): os.makedirs(f"{OUT}/{_d}", exist_ok=True)
def get_secrets():
    from kaggle_secrets import UserSecretsClient
    last = None
    for attempt in range(6):
        try:
            c = UserSecretsClient()
            return c.get_secret("PHYSIONET_USER"), c.get_secret("PHYSIONET_PASS")
        except Exception as e:
            last = e
            ctx = e.__cause__ or e.__context__
            body = ""
            try: body = ctx.read().decode()[:300] if ctx is not None and hasattr(ctx, "read") else ""
            except Exception: pass
            print(f"secrets attempt {attempt+1}: {type(e).__name__}; underlying: {type(ctx).__name__ if ctx else None} {str(ctx)[:120] if ctx else ''} | service says: {body}", flush=True)
            if attempt >= 1: break
            time.sleep(10)
    print("secret-related env vars present:", sorted(k for k in os.environ if "SECRET" in k or "KAGGLE" in k))
    print("KAGGLE_URL_BASE:", os.environ.get("KAGGLE_URL_BASE"))
    sys.exit(0)
user, pw = get_secrets()
print("secrets loaded", flush=True)
UA = "Wget/1.21.4"
req = urllib.request.Request(URL, headers={"User-Agent": UA})
req.add_header("Authorization", "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode())
print("username looks like an email address:", "@" in user, flush=True)
try:
    listing = urllib.request.urlopen(req, timeout=120).read().decode()
except Exception as e:
    print("PhysioNet listing with basic auth failed:", type(e).__name__, getattr(e, "code", ""), flush=True)
    r = subprocess.run(f'wget -q -S -O /tmp/listing.html --user="$PN_USER" --password="$PN_PASS" {URL}', shell=True,
                       env=dict(os.environ, PN_USER=user, PN_PASS=pw), text=True, capture_output=True)
    codes = [l.strip() for l in r.stderr.splitlines() if l.strip().startswith("HTTP/")]
    print("wget fallback HTTP status sequence:", codes, "rc", r.returncode, flush=True)
    if r.returncode != 0:
        sys.exit(1)
    listing = open("/tmp/listing.html").read()
files = []
for mod in ("hosp", "icu"):   # each module is its own directory listing
    rq = urllib.request.Request(URL + mod + "/", headers={"User-Agent": UA}); rq.add_header("Authorization", req.get_header("Authorization"))
    files += [f"{mod}/{f}" for f in sorted(set(re.findall(r'href="([A-Za-z_]+\.csv\.gz)"', urllib.request.urlopen(rq, timeout=120).read().decode())))]
print("tables listed:", len(files), "(hosp + icu)", flush=True)
EXCLUDE = set(['icu/chartevents.csv.gz', 'hosp/labevents.csv.gz', 'hosp/emar.csv.gz', 'hosp/emar_detail.csv.gz', 'hosp/poe.csv.gz', 'hosp/poe_detail.csv.gz', 'hosp/pharmacy.csv.gz'])
want = [f for f in files if (f in GROUP)] if GROUP != "REST" else [f for f in files if f not in EXCLUDE]
print("this kernel downloads:", want, flush=True)
subprocess.run("apt-get install -y -qq aria2 > /dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq aria2 > /dev/null 2>&1)", shell=True)
env = dict(os.environ, PN_USER=user, PN_PASS=pw)
AUTH = "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k): return None
opener = urllib.request.build_opener(NoRedirect)
def resolve(f):
    """Return (status, location) for a protected file without following redirects."""
    r = urllib.request.Request(URL + f, method="HEAD", headers={"User-Agent": UA, "Authorization": AUTH})
    try:
        resp = opener.open(r, timeout=60)
        return resp.status, None, int(resp.headers.get("Content-Length") or 0)
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Location"), 0
t0 = time.time(); failed = []
for f in want:
    t = time.time()
    code, loc, size = resolve(f)
    if loc:   # signed cloud URL: segmented download, no PhysioNet credentials sent
        cmd = f'aria2c -q -c -x16 -s16 -k4M --max-tries=20 --retry-wait=30 -U "{UA}" -d {OUT} -o {f} "$SIGNED"'
        r = subprocess.run(cmd, shell=True, env=dict(os.environ, SIGNED=loc), text=True, capture_output=True)
        how = "redirect"
    else:     # served directly: resumable, segmented aria2c with auth; retried until the size matches
        how = "direct"; attempt = 0; dest = f"{OUT}/{f}"
        while True:
            attempt += 1
            cmd = (f'aria2c -q -c -x8 -s8 -k8M --max-tries=0 --retry-wait=20 --timeout=60 --lowest-speed-limit=1K '
                   f'-U "{UA}" --http-user="$PN_USER" --http-passwd="$PN_PASS" -d {OUT} -o {f} {URL}{f}')
            r = subprocess.run(cmd, shell=True, env=env, text=True, capture_output=True)
            if r.returncode:   # fall back to wget, which also resumes
                r = subprocess.run(f'wget -q -c --tries=0 --read-timeout=60 --waitretry=30 -U "{UA}" --user="$PN_USER" '
                                   f'--password="$PN_PASS" -O {dest} {URL}{f}', shell=True, env=env, text=True, capture_output=True)
            have = os.path.getsize(dest) if os.path.exists(dest) else 0
            print(f"  {f} attempt {attempt}: {have/1e6:.0f}/{size/1e6:.0f} MB after {(time.time()-t)/60:.0f} min "
                  f"({have/1e6/max(time.time()-t,1):.2f} MB/s) rc={r.returncode}", flush=True)
            if size and have >= size and not os.path.exists(dest + ".aria2"): r = subprocess.CompletedProcess(cmd, 0); break
            if not size and r.returncode == 0: break
            if time.time() - t0 > 11 * 3600: print("  time budget exhausted", flush=True); break
            time.sleep(30)
    mb = os.path.getsize(f"{OUT}/{f}") / 1e6 if os.path.exists(f"{OUT}/{f}") else 0
    if r.returncode or mb == 0: failed.append(f)
    print(f"{f}: HEAD {code} via {how}: {mb:.0f} MB in {time.time()-t:.0f} s rc={r.returncode} ({mb/max(time.time()-t,1):.2f} MB/s)", flush=True)
    if len(failed) >= 3 and not any(os.path.exists(f"{OUT}/{x}") for x in want[:len(failed)]):
        print("stopping: first downloads all failed", flush=True); sys.exit(1)
# verify checksums against PhysioNet's SHA256SUMS
req2 = urllib.request.Request(URL + "SHA256SUMS.txt", headers={"User-Agent": UA}); req2.add_header("Authorization", req.get_header("Authorization"))
sums = dict(l.split()[::-1] for l in urllib.request.urlopen(req2, timeout=120).read().decode().splitlines() if l.strip())
import hashlib
bad = []
for f in want:
    if f in failed or not os.path.exists(f"{OUT}/{f}"): bad.append(f); continue
    hs = hashlib.sha256()
    with open(f"{OUT}/{f}", "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""): hs.update(chunk)
    if sums.get(f) != hs.hexdigest(): bad.append(f)
print("checksum failures:", bad, flush=True)
print(f"done in {(time.time()-t0)/3600:.2f} h", flush=True)
# exit 0 even on failures so Kaggle keeps the good files; the cohort kernel re-checks this list
import json; json.dump(bad, open(f"{OUT}/checksum_failures.json", "w"))
