# FedJEPA-PL eICU cohort builder (full eICU-CRD 2.0 or demo).
# Prints AGGREGATES ONLY. Writes the hourly feature table to /kaggle/working for later use.
t0 <- Sys.time()
log <- function(...) cat(format(Sys.time(), "%H:%M:%S"), ..., "\n")
SRC <- Sys.getenv("RICU_SRC", "eicu")
RICU_DIR <- Sys.getenv("RICU_DATA_PATH", "/tmp/ricu")
OUT <- "/kaggle/working"
report <- list(src = SRC, stage = list())

log("installing ricu + demo data")
options(repos = c(ethmds = "https://eth-mds.r-universe.dev", CRAN = "https://cloud.r-project.org"), Ncpus = 4)
for (p in c("ricu", "jsonlite", "data.table")) if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
suppressPackageStartupMessages({ library(ricu); library(data.table); library(jsonlite) })
report$ricu_version <- as.character(packageVersion("ricu"))
log("ricu", report$ricu_version)
log("importing eICU csv files into ricu format")
import_src(SRC, data_dir = file.path(RICU_DIR, SRC), force = TRUE, verbose = FALSE)
attach_src(SRC, data_dir = file.path(RICU_DIR, SRC))
log("import done")

# --- stays, hospitals -------------------------------------------------------
pat <- as.data.table(load_src("patient", SRC, cols = c("patientunitstayid", "uniquepid", "hospitalid",
                                                       "age", "unitdischargeoffset")))
pat[, age_num := suppressWarnings(as.numeric(ifelse(age == "> 89", "90", age)))]
pat[, los_h := unitdischargeoffset / 60]
report$stage$all <- list(stays = nrow(pat), patients = uniqueN(pat$uniquepid), hospitals = uniqueN(pat$hospitalid))
coh <- pat[!is.na(age_num) & age_num >= 18 & los_h >= 6]
report$stage$adult_los6 <- list(stays = nrow(coh), hospitals = uniqueN(coh$hospitalid))
log("cohort after age/LOS filter:", nrow(coh))

# --- Sepsis-3 and its ingredients ------------------------------------------
idc <- "patientunitstayid"
get_c <- function(cn, ...) tryCatch({
    x <- load_concepts(cn, SRC, verbose = FALSE, ...)
    iv <- if (is_ts_tbl(x)) index_var(x) else NA_character_
    d <- as.data.table(x)
    out <- data.table(id = d[[id_vars(x)[1]]],
                      hour = if (is.na(iv)) NA_real_ else as.numeric(d[[iv]], units = "hours"),
                      value = d[[data_vars(x)[1]]])
    setnames(out, "id", idc); out
  }, error = function(e) { log("concept", cn, "FAILED:", conditionMessage(e)); NULL })
abx <- get_c("abx", interval = hours(1L))
samp <- get_c("samp", interval = hours(1L))
# Sepsis-3 under two suspected-infection definitions:
#   strict = antibiotics AND body-fluid sampling (standard Sepsis-3)
#   abx    = antibiotics only (for hospitals that do not record cultures)
sofa <- tryCatch(load_concepts("sofa", SRC, interval = hours(1L), verbose = FALSE),
                 error = function(e) { log("sofa FAILED:", conditionMessage(e)); NULL })
sep_onset <- function(mode) tryCatch({
  si <- load_concepts("susp_inf", SRC, si_mode = mode, interval = hours(1L), verbose = FALSE)
  x <- sep3(sofa = sofa, susp_inf = si, interval = hours(1L))
  d <- as.data.table(x); iv <- index_var(x)
  out <- d[get(data_vars(x)[1]) == TRUE, .(onset_h = min(as.numeric(get(iv), units = "hours"))), by = c(id_vars(x)[1])]
  setnames(out, 1, idc); out
}, error = function(e) { log("sep3", mode, "FAILED:", conditionMessage(e)); NULL })
on_strict <- sep_onset("and")
on_abx <- sep_onset("abx")
if (is.null(on_strict)) {   # fall back to ricu's default sep3 concept for the strict definition
  s3 <- get_c("sep3", interval = hours(1L))
  on_strict <- s3[value == TRUE, .(onset_h = min(hour)), by = idc]
}
coh <- merge(coh, on_strict, by = idc, all.x = TRUE)
setnames(coh, "onset_h", "onset_strict")
if (!is.null(on_abx)) { coh <- merge(coh, on_abx, by = idc, all.x = TRUE); setnames(coh, "onset_h", "onset_abx") } else coh[, onset_abx := NA_real_]
coh[, septic := !is.na(onset_strict)]
coh[, septic_abx := !is.na(onset_abx)]
coh[, has_abx := patientunitstayid %in% abx[[idc]]]
coh[, has_samp := patientunitstayid %in% samp[[idc]]]
report$stage$sepsis <- list(septic_strict = sum(coh$septic), septic_abx = sum(coh$septic_abx),
                            early_strict = sum(coh$septic & coh$onset_strict < 4, na.rm = TRUE), early_abx = sum(coh$septic_abx & coh$onset_abx < 4, na.rm = TRUE))
# stays whose onset is in the first 4 ICU hours cannot be predicted ahead: flag (excluded per definition later)
coh[, early_strict := septic & onset_strict < 4]
coh[, early_abx := septic_abx & onset_abx < 4]

# --- per-hospital aggregates (eligibility inputs) --------------------------
q <- function(x) as.list(round(quantile(x, c(0, .1, .25, .5, .75, .9, 1)), 3))
hosp_stats <- function(def) {
  sc <- if (def == "strict") "septic" else "septic_abx"; ec <- if (def == "strict") "early_strict" else "early_abx"
  d <- coh[get(ec) != TRUE | is.na(get(ec))]
  h <- d[, .(stays = .N, septic = sum(get(sc)), prev = mean(get(sc)), samp_share = mean(has_samp), abx_share = mean(has_abx)), by = hospitalid]
  elig <- list()
  for (ms in c(100, 200, 500)) for (mp in c(5, 10, 20)) for (sm in c(0, 0.1, 0.3)) {
    e <- h[stays >= ms & septic >= mp & samp_share >= sm]
    elig[[sprintf("stays>=%d,septic>=%d,samp>=%.1f", ms, mp, sm)]] <- list(hospitals = nrow(e), stays = sum(e$stays), septic = sum(e$septic))
  }
  list(stays = nrow(d), septic = sum(d[[sc]]), prevalence = round(mean(d[[sc]]), 4), hospitals = nrow(h),
       hosp_stays_q = q(h$stays), hosp_septic_q = q(h$septic), hosp_prev_q = q(h$prev), hosp_samp_share_q = q(h$samp_share),
       hosp_abx_share_q = q(h$abx_share), eligibility_grid = elig)
}
report$definitions <- list(strict = hosp_stats("strict"), abx_only = hosp_stats("abx"))
log("strict septic:", sum(coh$septic), " abx-only septic:", sum(coh$septic_abx))

hospt <- tryCatch(as.data.table(load_src("hospital", SRC)), error = function(e) NULL)
if (!is.null(hospt)) fwrite(hospt, file.path(OUT, "hospitals.csv.gz"))

# --- dynamic features (YAIB concept set; missing concepts are skipped) ------
dyn <- c("alb","alp","alt","ast","be","bicar","bili","bili_dir","bnd","bun","ca","cai","ck","ckmb","cl","crea",
         "crp","dbp","fgn","fio2","glu","hgb","hr","inr_pt","k","lact","lymph","map","mch","mchc","mcv","methb",
         "mg","na","neut","o2sat","pco2","ph","phos","plt","po2","ptt","resp","sbp","temp","tnt","urine","wbc")
ok <- c(); miss <- c(); cover <- list()
long <- list()
for (cn in dyn) {
  d <- get_c(cn, interval = hours(1L))
  if (is.null(d) || nrow(d) == 0) { miss <- c(miss, cn); next }
  d <- d[get(idc) %in% coh[[idc]]]
  cover[[cn]] <- round(uniqueN(d[[idc]]) / nrow(coh), 3)
  ok <- c(ok, cn); long[[cn]] <- d[, .(stay = get(idc), hour, var = cn, value = as.numeric(value))]
}
report$features <- list(loaded = length(ok), missing = miss, stay_coverage = cover)
log("features loaded:", length(ok), "missing:", paste(miss, collapse = ","))
long <- rbindlist(long)
report$features$hourly_rows <- nrow(long)

# --- write private outputs (not printed) -----------------------------------
fwrite(long, file.path(OUT, "hourly_long.csv.gz"))
fwrite(coh[, .(stay = patientunitstayid, patient = uniquepid, hospital = hospitalid, los_h, septic, onset_strict, septic_abx, onset_abx, has_abx, has_samp)],
       file.path(OUT, "stays.csv.gz"))
report$minutes <- round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1)
write_json(report, file.path(OUT, "report.json"), auto_unbox = TRUE, pretty = TRUE)
log("done in", report$minutes, "min")
