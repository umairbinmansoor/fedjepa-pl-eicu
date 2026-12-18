# Python driver: Kaggle API no longer accepts R kernels, so install R here and run cohort.R.
# MODE "demo": open eICU demo (no credentials).  MODE "full": eICU-CRD 2.0 with PhysioNet login from Kaggle Secrets.
import os, shutil, subprocess, sys, time
MODE = "demo"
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
open("/kaggle/working/cohort.R", "w").write("# FedJEPA-PL eICU cohort builder -- DRY RUN on the open eICU demo (ODbL, no credentials).\n# Prints AGGREGATES ONLY. Writes the hourly feature table to /kaggle/working for later use.\nt0 <- Sys.time()\nlog <- function(...) cat(format(Sys.time(), \"%H:%M:%S\"), ..., \"\\n\")\nSRC <- Sys.getenv(\"RICU_SRC\", \"eicu\")\nRICU_DIR <- Sys.getenv(\"RICU_DATA_PATH\", \"/tmp/ricu\")\nOUT <- \"/kaggle/working\"\nreport <- list(src = SRC, stage = list())\n\nlog(\"installing ricu + demo data\")\noptions(repos = c(ethmds = \"https://eth-mds.r-universe.dev\", CRAN = \"https://cloud.r-project.org\"), Ncpus = 4)\nfor (p in c(\"ricu\", \"jsonlite\", \"data.table\")) if (!requireNamespace(p, quietly = TRUE)) install.packages(p)\nsuppressPackageStartupMessages({ library(ricu); library(data.table); library(jsonlite) })\nreport$ricu_version <- as.character(packageVersion(\"ricu\"))\nlog(\"ricu\", report$ricu_version)\nlog(\"importing eICU csv files into ricu format\")\nimport_src(SRC, data_dir = file.path(RICU_DIR, SRC), force = TRUE, verbose = FALSE)\nattach_src(SRC, data_dir = file.path(RICU_DIR, SRC))\nlog(\"import done\")\n\n# --- stays, hospitals -------------------------------------------------------\npat <- as.data.table(load_src(\"patient\", SRC, cols = c(\"patientunitstayid\", \"uniquepid\", \"hospitalid\",\n                                                       \"age\", \"unitdischargeoffset\")))\npat[, age_num := suppressWarnings(as.numeric(ifelse(age == \"> 89\", \"90\", age)))]\npat[, los_h := unitdischargeoffset / 60]\nreport$stage$all <- list(stays = nrow(pat), patients = uniqueN(pat$uniquepid), hospitals = uniqueN(pat$hospitalid))\ncoh <- pat[!is.na(age_num) & age_num >= 18 & los_h >= 6]\nreport$stage$adult_los6 <- list(stays = nrow(coh), hospitals = uniqueN(coh$hospitalid))\nlog(\"cohort after age/LOS filter:\", nrow(coh))\n\n# --- Sepsis-3 and its ingredients ------------------------------------------\nidc <- \"patientunitstayid\"\nget_c <- function(cn, ...) tryCatch({\n    x <- load_concepts(cn, SRC, verbose = FALSE, ...)\n    iv <- if (is_ts_tbl(x)) index_var(x) else NA_character_\n    d <- as.data.table(x)\n    out <- data.table(id = d[[id_vars(x)[1]]],\n                      hour = if (is.na(iv)) NA_real_ else as.numeric(d[[iv]], units = \"hours\"),\n                      value = d[[data_vars(x)[1]]])\n    setnames(out, \"id\", idc); out\n  }, error = function(e) { log(\"concept\", cn, \"FAILED:\", conditionMessage(e)); NULL })\nabx <- get_c(\"abx\", interval = hours(1L))\nsamp <- get_c(\"samp\", interval = hours(1L))\n# Sepsis-3 under two suspected-infection definitions:\n#   strict = antibiotics AND body-fluid sampling (standard Sepsis-3)\n#   abx    = antibiotics only (for hospitals that do not record cultures)\nsofa <- tryCatch(load_concepts(\"sofa\", SRC, interval = hours(1L), verbose = FALSE),\n                 error = function(e) { log(\"sofa FAILED:\", conditionMessage(e)); NULL })\nsep_onset <- function(mode) tryCatch({\n  si <- load_concepts(\"susp_inf\", SRC, si_mode = mode, interval = hours(1L), verbose = FALSE)\n  x <- sep3(sofa = sofa, susp_inf = si, interval = hours(1L))\n  d <- as.data.table(x); iv <- index_var(x)\n  out <- d[get(data_vars(x)[1]) == TRUE, .(onset_h = min(as.numeric(get(iv), units = \"hours\"))), by = c(id_vars(x)[1])]\n  setnames(out, 1, idc); out\n}, error = function(e) { log(\"sep3\", mode, \"FAILED:\", conditionMessage(e)); NULL })\non_strict <- sep_onset(\"and\")\non_abx <- sep_onset(\"abx\")\nif (is.null(on_strict)) {   # fall back to ricu's default sep3 concept for the strict definition\n  s3 <- get_c(\"sep3\", interval = hours(1L))\n  on_strict <- s3[value == TRUE, .(onset_h = min(hour)), by = idc]\n}\ncoh <- merge(coh, on_strict, by = idc, all.x = TRUE)\nsetnames(coh, \"onset_h\", \"onset_strict\")\nif (!is.null(on_abx)) { coh <- merge(coh, on_abx, by = idc, all.x = TRUE); setnames(coh, \"onset_h\", \"onset_abx\") } else coh[, onset_abx := NA_real_]\ncoh[, septic := !is.na(onset_strict)]\ncoh[, septic_abx := !is.na(onset_abx)]\ncoh[, has_abx := patientunitstayid %in% abx[[idc]]]\ncoh[, has_samp := patientunitstayid %in% samp[[idc]]]\nreport$stage$sepsis <- list(septic_strict = sum(coh$septic), septic_abx = sum(coh$septic_abx),\n                            early_strict = sum(coh$septic & coh$onset_strict < 4), early_abx = sum(coh$septic_abx & coh$onset_abx < 4, na.rm = TRUE))\n# stays whose onset is in the first 4 ICU hours cannot be predicted ahead: flag (excluded per definition later)\ncoh[, early_strict := septic & onset_strict < 4]\ncoh[, early_abx := septic_abx & onset_abx < 4]\n\n# --- per-hospital aggregates (eligibility inputs) --------------------------\nq <- function(x) as.list(round(quantile(x, c(0, .1, .25, .5, .75, .9, 1)), 3))\nhosp_stats <- function(def) {\n  sc <- if (def == \"strict\") \"septic\" else \"septic_abx\"; ec <- if (def == \"strict\") \"early_strict\" else \"early_abx\"\n  d <- coh[get(ec) != TRUE | is.na(get(ec))]\n  h <- d[, .(stays = .N, septic = sum(get(sc)), prev = mean(get(sc)), samp_share = mean(has_samp), abx_share = mean(has_abx)), by = hospitalid]\n  elig <- list()\n  for (ms in c(100, 200, 500)) for (mp in c(5, 10, 20)) for (sm in c(0, 0.1, 0.3)) {\n    e <- h[stays >= ms & septic >= mp & samp_share >= sm]\n    elig[[sprintf(\"stays>=%d,septic>=%d,samp>=%.1f\", ms, mp, sm)]] <- list(hospitals = nrow(e), stays = sum(e$stays), septic = sum(e$septic))\n  }\n  list(stays = nrow(d), septic = sum(d[[sc]]), prevalence = round(mean(d[[sc]]), 4), hospitals = nrow(h),\n       hosp_stays_q = q(h$stays), hosp_septic_q = q(h$septic), hosp_prev_q = q(h$prev), hosp_samp_share_q = q(h$samp_share),\n       hosp_abx_share_q = q(h$abx_share), eligibility_grid = elig)\n}\nreport$definitions <- list(strict = hosp_stats(\"strict\"), abx_only = hosp_stats(\"abx\"))\nlog(\"strict septic:\", sum(coh$septic), \" abx-only septic:\", sum(coh$septic_abx))\n\nhospt <- tryCatch(as.data.table(load_src(\"hospital\", SRC)), error = function(e) NULL)\nif (!is.null(hospt)) fwrite(hospt, file.path(OUT, \"hospitals.csv.gz\"))\n\n# --- dynamic features (YAIB concept set; missing concepts are skipped) ------\ndyn <- c(\"alb\",\"alp\",\"alt\",\"ast\",\"be\",\"bicar\",\"bili\",\"bili_dir\",\"bnd\",\"bun\",\"ca\",\"cai\",\"ck\",\"ckmb\",\"cl\",\"crea\",\n         \"crp\",\"dbp\",\"fgn\",\"fio2\",\"glu\",\"hgb\",\"hr\",\"inr_pt\",\"k\",\"lact\",\"lymph\",\"map\",\"mch\",\"mchc\",\"mcv\",\"methb\",\n         \"mg\",\"na\",\"neut\",\"o2sat\",\"pco2\",\"ph\",\"phos\",\"plt\",\"po2\",\"ptt\",\"resp\",\"sbp\",\"temp\",\"tnt\",\"urine\",\"wbc\")\nok <- c(); miss <- c(); cover <- list()\nlong <- list()\nfor (cn in dyn) {\n  d <- get_c(cn, interval = hours(1L))\n  if (is.null(d) || nrow(d) == 0) { miss <- c(miss, cn); next }\n  d <- d[get(idc) %in% coh[[idc]]]\n  cover[[cn]] <- round(uniqueN(d[[idc]]) / nrow(coh), 3)\n  ok <- c(ok, cn); long[[cn]] <- d[, .(stay = get(idc), hour, var = cn, value = as.numeric(value))]\n}\nreport$features <- list(loaded = length(ok), missing = miss, stay_coverage = cover)\nlog(\"features loaded:\", length(ok), \"missing:\", paste(miss, collapse = \",\"))\nlong <- rbindlist(long)\nreport$features$hourly_rows <- nrow(long)\n\n# --- write private outputs (not printed) -----------------------------------\nfwrite(long, file.path(OUT, \"hourly_long.csv.gz\"))\nfwrite(coh[, .(stay = patientunitstayid, patient = uniquepid, hospital = hospitalid, los_h, septic, onset_strict, septic_abx, onset_abx, has_abx, has_samp)],\n       file.path(OUT, \"stays.csv.gz\"))\nreport$minutes <- round(as.numeric(difftime(Sys.time(), t0, units = \"mins\")), 1)\nwrite_json(report, file.path(OUT, \"report.json\"), auto_unbox = TRUE, pretty = TRUE)\nlog(\"done in\", report$minutes, \"min\")\n")
env = dict(os.environ, RICU_DATA_PATH="/tmp/ricu", RICU_SRC="eicu_demo" if MODE == "demo" else "eicu")
r = subprocess.run("Rscript /kaggle/working/cohort.R", shell=True, text=True, env=env)
print("Rscript exit", r.returncode, "after", round((time.time() - t0) / 60, 1), "min", flush=True)
rep = "/kaggle/working/report.json"
if os.path.exists(rep):
    print("REPORT", open(rep).read())
