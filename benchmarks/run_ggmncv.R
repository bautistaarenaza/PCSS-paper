#!/usr/bin/env Rscript
# =====================================================================
# run_ggmncv.R — SCAD / MCP penalized-likelihood GGMs via GGMncv.
#
# Route-A companion to run_methods.jl: this reads the same data banks
# (data/p_<p>_<structure>.h5), fits nonconvex-penalized Gaussian graphical
# models with GGMncv, and writes per-method estimation files — SCAD and MCP,
# each with a BIC- and an AIC-selected variant, tagged by the LLA initializer
# (INITIAL below):
#   estimations/{SCAD_BIC,SCAD_AIC,MCP_BIC,MCP_AIC}_<initial>_p<p>_<structure>.h5
# in the SAME on-disk schema the Julia harness uses.  It does no scoring —
# pr_table.jl auto-discovers these files and reports precision/recall alongside
# the other methods with no changes.
#
# Estimate m corresponds to dataset replicate m (paired with truth column m),
# exactly as for the Julia methods.
#
# Method.  GGMncv fits −logdet Θ + <S,Θ> + Σ p_λ(|Θ_ij|) with the SCAD (Fan &
# Li 2001) or MCP (Zhang 2010) penalty, solved by the one-step / LLA approach
# (Zou & Li 2008; Fan, Feng & Wu 2009).  λ is selected per replicate by the
# variant's information criterion (BIC or AIC, matching GLASSO_BIC/GLASSO_AIC);
# the penalty shape γ is left at the package default (3.7 SCAD, 2 MCP).  Fits
# run on the sample
# correlation cor(X), like GLASSO/mBayR, and $P is the partial-correlation
# matrix, stored as R.
#
# initial (INITIAL knob).  The nonconvex one-step solve needs a good starting
# precision to seed the LLA weights; with the default sample-inverse it is
# unreliable when p >= n (most of the grid — n down to 4 at p=128).  Two modes,
# each computed as a matrix and passed via ggmncv(initial = .):
#   "ledoit_wolf"  Ledoit–Wolf shrinkage inverse-correlation (GGMncv's high-dim
#                  recommendation).
#   "glasso"       graphical-lasso precision at rho = sqrt(log(p)/n) — the same
#                  warm-start family mBayR uses, for an apples-to-apples baseline.
# The initializer is baked into the output filename (and stored as the "initial"
# attribute), so both can be produced by running the script once per mode.
#
# Output (estimations/<PREFIX>_p<p>_<structure>.h5), one group per data group:
#   group "<data_group>_fit":
#     R(L×M)          partial correlations, strict upper triangle,
#                     order (i,j) j=2:p, i=1:j−1  (matches utri_pairs / pr_table)
#     lambda_sel(M)   the λ selected by the IC per replicate
#     gamma(M)        the penalty shape γ used per replicate
#     edges(M)        number of selected edges per replicate
#   + attributes structure,p,degree,signal,n,m_edges,M,truth_group,data_group,
#     method,penalty,ic.  Failed replicates are written as NaN columns (skipped
#     by pr_mean, exactly like the Julia harness's NaN-on-failure).
#
# Requirements:  install.packages(c("GGMncv", "hdf5r"))   # glassoFast ships with
#                GGMncv and is used for the "glasso" initializer.  RhpcBLASctl is
#                optional (only used as a BLAS-pinning fallback when sourced).
#
# Performance / operating range.  BLAS is pinned to one thread automatically (a
# one-time self re-exec sets OMP/OPENBLAS/MKL_NUM_THREADS before BLAS loads), so
# the MC_CORES forked workers don't oversubscribe cores — just run the script
# normally.  Configs with n < MIN_N_RATIO·p are skipped: nonconvex penalized
# likelihood carries no usable signal there and (with the ledoit_wolf init) the
# LLA solve can grind for minutes per λ; GGMNCV_MAXIT also caps the LLA loop so
# surviving fits fail fast rather than hang.
#
# Usage:
#   Rscript run_ggmncv.R                # all data banks
#   Rscript run_ggmncv.R 64             # only p = 64
#   Rscript run_ggmncv.R 64 torus       # only p = 64, torus
# =====================================================================

# ---- pin BLAS to 1 thread (before any BLAS-linked package loads) -----
# The forked workers (MC_CORES) each run their own fits; if BLAS is multi-
# threaded every worker spawns BLAS threads too and the cores oversubscribe,
# running slower than serial.  BLAS reads its thread count once, at load, from
# the environment — so setting it in-process after loading GGMncv is too late.
# We therefore set the vars and re-exec this same script once, so the child
# starts with single-threaded BLAS.  Base R only; no env vars needed at the
# call site.  (When sourced interactively there is no --file to re-exec; the
# RhpcBLASctl fallback below handles that case if the package is installed.)
if (Sys.getenv("RUN_GGMNCV_PINNED") != "1") {
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
             MKL_NUM_THREADS = "1", RUN_GGMNCV_PINNED = "1")
  self <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  if (length(self) == 1L) {
    status <- system2("Rscript", c(self, commandArgs(trailingOnly = TRUE)))
    quit(save = "no", status = status)
  }
}

suppressPackageStartupMessages({
  library(GGMncv)
  library(hdf5r)
})

# belt-and-suspenders for the sourced/interactive case (re-exec was skipped)
if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
  RhpcBLASctl::blas_set_num_threads(1L)
  try(RhpcBLASctl::omp_set_num_threads(1L), silent = TRUE)
}

# ---- configuration ---------------------------------------------------
DATA_DIR <- "data/"
EST_DIR  <- "estimations/"

# Initializer for the LLA penalty weights (the nonconvex one-step start point).
# The chosen value is appended to every method prefix, so runs with different
# initializers write to different files and never collide:
#   "ledoit_wolf" -> SCAD_BIC_ledoitwolf_p<p>_<structure>.h5, ...
#   "glasso"      -> SCAD_BIC_glasso_p<p>_<structure>.h5, ...
# "ledoit_wolf": GGMncv's Ledoit–Wolf shrinkage inverse-correlation (its high-dim
# default recommendation).  "glasso": a graphical-lasso precision at the standard
# reference penalty sqrt(log(p)/n), i.e. the same warm-start family mBayR uses —
# the more apples-to-apples comparison.  Run the script once per initializer to
# produce both sets of files.
INITIAL <- "ledoit_wolf"   # "ledoit_wolf" | "glasso"

# Methods to run.  Distinct prefixes -> distinct output files, so BIC and AIC
# selections of the same penalty coexist (mirroring GLASSO_BIC / GLASSO_AIC).
# The INITIAL tag is appended to these at runtime (see above).  γ is left at the
# package default (3.7 SCAD, 2 MCP).  Note: BIC and AIC differ only in how λ is
# picked along the path, but each entry is an independent ggmncv() fit, so the
# SCAD (and MCP) path is refit once per criterion — same convention as
# glasso_select refitting per criterion in run_methods.jl.
METHODS <- list(
  list(prefix = "SCAD_BIC", penalty = "scad", ic = "bic", gamma = NULL),
  list(prefix = "SCAD_AIC", penalty = "scad", ic = "aic", gamma = NULL),
  list(prefix = "MCP_BIC",  penalty = "mcp",  ic = "bic", gamma = NULL),
  list(prefix = "MCP_AIC",  penalty = "mcp",  ic = "aic", gamma = NULL)
)

N_LAMBDA         <- 50L    # GGMncv λ-path length (package default)
LAMBDA_MIN_RATIO <- 0.01   # smallest λ as a fraction of the upper bound
GGMNCV_MAXIT     <- 100L   # cap the LLA iterations (default 1e4) so degenerate
                           # low-n configs fail fast instead of grinding for
                           # minutes at every λ on the path
MIN_N_RATIO      <- 1.0    # skip configs with n < MIN_N_RATIO * p (nonconvex
                           # penalized likelihood has no usable signal at n < p;
                           # set to 0 to attempt every config, 0.25 for n < p/4)
MC_CORES         <- 12L    # replicate-level parallelism (fork; Linux/macOS).
                           # HDF5 writing stays serial; only the fits fork.
                           # BLAS is pinned to 1 thread above so this doesn't
                           # oversubscribe cores.
OVERWRITE        <- FALSE  # refit groups that already exist?
VERBOSE          <- FALSE  # print the error message for each failed replicate?

# ---- helpers ---------------------------------------------------------
stopifnot(INITIAL %in% c("ledoit_wolf", "glasso"))
if (INITIAL == "glasso" && !requireNamespace("glassoFast", quietly = TRUE))
  stop("INITIAL='glasso' needs the glassoFast package (it ships with GGMncv).")

file_dim       <- function(f) as.integer(sub("^p_(\\d+)_.*$", "\\1", f))
file_structure <- function(f) sub("^p_\\d+_(.+)\\.h5$", "\\1", f)

# filename-safe tag for the initializer, appended to every method prefix
initial_tag <- function() gsub("_", "", INITIAL)         # "ledoitwolf" | "glasso"

# initial inverse-correlation / precision matrix seeding the LLA weights.
# Returned as a plain p×p matrix and passed via ggmncv(initial = .), which
# avoids the `initial = <fn>, Y = .` forwarding (version-fragile) entirely.
compute_initial <- function(Xm, Rc, n, p) {
  if (INITIAL == "ledoit_wolf") {
    ledoit_wolf(Xm)                                       # shrinkage inverse-correlation
  } else {
    lam0 <- sqrt(log(p) / n)                              # standard reference penalty
    glassoFast::glassoFast(S = Rc, rho = lam0)$wi         # graphical-lasso precision
  }
}

# precision -> partial correlations, fallback if fit$P is absent
theta_to_pcor <- function(Theta) {
  d <- sqrt(diag(Theta))
  P <- -Theta / (d %o% d)
  diag(P) <- 0
  P
}

# read an attribute list value as a plain scalar of the right R type
att_num <- function(x) as.numeric(x)[1]
att_int <- function(x) as.integer(round(as.numeric(x)[1]))
att_chr <- function(x) as.character(x)[1]

# =====================================================================
# main
# =====================================================================
run_ggmncv <- function(dims = NULL, structure = NULL,
                       data_dir = DATA_DIR, est_dir = EST_DIR,
                       methods = METHODS, overwrite = OVERWRITE) {
  dir.create(est_dir, showWarnings = FALSE, recursive = TRUE)

  files <- list.files(data_dir, pattern = "^p_\\d+_.*\\.h5$")
  if (!is.null(dims))      files <- files[vapply(files, file_dim, 0L) == dims]
  if (!is.null(structure)) files <- files[vapply(files, file_structure, "") == structure]
  files <- sort(files)
  if (length(files) == 0L) { cat("no matching data banks in", data_dir, "\n"); return(invisible()) }

  cat(sprintf("run_ggmncv · methods [%s] · initial=%s · mc.cores=%d · %s\n",
              paste(vapply(methods, `[[`, "", "prefix"), collapse = ", "),
              INITIAL, MC_CORES, format(Sys.time(), "%Y-%m-%d %H:%M:%S")))
  t_start <- Sys.time()
  total_fail <- 0L

  for (f in files) {
    p_f <- file_dim(f)
    s_f <- file_structure(f)
    din <- H5File$new(file.path(data_dir, f), mode = "r")

    # open one estimation file per method, prefix tagged with the initializer
    tag <- initial_tag()
    eff_prefix <- vapply(methods, function(meth) paste0(meth$prefix, "_", tag), "")
    eouts <- lapply(eff_prefix, function(pref)
      H5File$new(file.path(est_dir, sprintf("%s_p%d_%s.h5", pref, p_f, s_f)), mode = "a"))
    names(eouts) <- eff_prefix

    on_exit_close <- function() {
      for (h in eouts) try(h$close_all(), silent = TRUE)
      try(din$close_all(), silent = TRUE)
    }

    tryCatch({
      for (g in names(din)) {
        grp_in <- din[[g]]
        ga <- h5attributes(grp_in)
        p       <- att_int(ga$p)
        n       <- att_int(ga$n)
        M       <- att_int(ga$M)
        degree  <- att_num(ga$degree)
        signal  <- att_num(ga$signal)
        m_edges <- att_int(ga$m_edges)
        struct  <- att_chr(ga$structure)
        tgroup  <- att_chr(ga$truth_group)

        cat(sprintf("── p=%d %s │ degree=%.2f signal=%.3f n=%d │ M=%d ──\n",
                    p, s_f, degree, signal, n, M))

        if (n < MIN_N_RATIO * p) {              # skip the no-signal / hang-prone regime
          cat(sprintf("   (skipped: n < %g·p)\n", MIN_N_RATIO))
          next
        }

        Xs <- grp_in[["Xs"]]$read()             # expect n × p × M
        # cross-library HDF5 dim order: preserved or fully reversed; fix if needed
        if (!identical(dim(Xs), c(n, p, M))) {
          Xs <- aperm(Xs, rev(seq_along(dim(Xs))))
          if (!identical(dim(Xs), c(n, p, M)))
            stop(sprintf("unexpected Xs dims for %s: got %s, expected (%d,%d,%d)",
                         g, paste(dim(Xs), collapse = "x"), n, p, M))
        }

        ut <- which(upper.tri(matrix(0, p, p)), arr.ind = TRUE)  # L×2, utri order
        L  <- nrow(ut)

        for (meth in methods) {
          pref <- paste0(meth$prefix, "_", tag)
          eout <- eouts[[pref]]
          eg <- paste0(g, "_fit")

          if (eout$exists(eg)) {
            if (overwrite) eout$link_delete(eg)
            else { cat(sprintf("   %-18s  (cached)\n", pref)); next }
          }

          pen <- meth$penalty; ic <- meth$ic; gam <- meth$gamma

          fit_rep <- function(m) {
            Xm <- Xs[, , m]
            tryCatch({
              Rc   <- cor(Xm)
              init <- compute_initial(Xm, Rc, n, p)       # p×p matrix, per INITIAL
              fit  <- ggmncv(R = Rc, n = n, penalty = pen, ic = ic, gamma = gam,
                             initial = init, maxit = GGMNCV_MAXIT,
                             n_lambda = N_LAMBDA, lambda_min_ratio = LAMBDA_MIN_RATIO,
                             select = "lambda", store = FALSE, progress = FALSE)
              P  <- if (!is.null(fit$P)) fit$P else theta_to_pcor(fit$Theta)
              Rv <- P[ut]
              list(R = Rv, edges = sum(Rv != 0),
                   lambda = if (!is.null(fit$lambda)) att_num(fit$lambda) else NaN,
                   gamma  = if (!is.null(fit$gamma))  att_num(fit$gamma)  else NaN,
                   ok = TRUE, err = NA_character_)
            }, error = function(e)
              list(R = rep(NaN, L), edges = NaN, lambda = NaN, gamma = NaN,
                   ok = FALSE, err = conditionMessage(e)))
          }

          t0 <- Sys.time()
          results <- if (MC_CORES > 1L)
            parallel::mclapply(seq_len(M), fit_rep, mc.cores = MC_CORES)
          else
            lapply(seq_len(M), fit_rep)

          Rstore     <- matrix(NaN, L, M)
          lambda_sel <- rep(NaN, M)
          gamma_used <- rep(NaN, M)
          edges      <- rep(NaN, M)
          nfail <- 0L
          for (m in seq_len(M)) {
            r <- results[[m]]
            if (inherits(r, "try-error") || is.null(r) || !isTRUE(r$ok)) {
              nfail <- nfail + 1L
              if (VERBOSE && !is.null(r$err) && !is.na(r$err))
                message(sprintf("    %s fit failed (rep %d): %s", meth$prefix, m, r$err))
              next                              # column stays NaN
            }
            Rstore[, m]   <- r$R
            lambda_sel[m] <- r$lambda
            gamma_used[m] <- r$gamma
            edges[m]      <- r$edges
          }
          total_fail <- total_fail + nfail

          og <- eout$create_group(eg)
          og[["R"]]          <- Rstore
          og[["lambda_sel"]] <- lambda_sel
          og[["gamma"]]      <- gamma_used
          og[["edges"]]      <- edges
          h5attr(og, "structure")   <- struct
          h5attr(og, "p")           <- as.integer(p)
          h5attr(og, "degree")      <- as.double(degree)
          h5attr(og, "signal")      <- as.double(signal)
          h5attr(og, "n")           <- as.integer(n)
          h5attr(og, "m_edges")     <- as.integer(m_edges)
          h5attr(og, "M")           <- as.integer(M)
          h5attr(og, "truth_group") <- tgroup
          h5attr(og, "data_group")  <- g
          h5attr(og, "method")      <- pref
          h5attr(og, "penalty")     <- pen
          h5attr(og, "ic")          <- ic
          h5attr(og, "initial")     <- INITIAL
          eout$flush()                          # consistent on-disk state per group

          dt <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
          mean_edges <- if (any(is.finite(edges))) mean(edges[is.finite(edges)]) else NaN
          cat(sprintf("   %-18s  edges/rep %.1f  nfail=%d  (%.1fs)\n",
                      pref, mean_edges, nfail, dt))
        }
        flush.console()
      }
    }, finally = on_exit_close())
  }

  cat(sprintf("done · %.1f min · %d failure(s) · %s\n",
              as.numeric(difftime(Sys.time(), t_start, units = "mins")),
              total_fail, format(Sys.time(), "%Y-%m-%d %H:%M:%S")))
  invisible()
}

# ---- CLI -------------------------------------------------------------
if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  dims_arg   <- if (length(args) >= 1) as.integer(args[1]) else NULL
  struct_arg <- if (length(args) >= 2) args[2] else NULL
  run_ggmncv(dims = dims_arg, structure = struct_arg)
}
