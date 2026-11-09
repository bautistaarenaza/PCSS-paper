#!/usr/bin/env Rscript
# =====================================================================
# run_r_methods.R — fit the estimators available only in R to the datasets.
#
# Reads data/p_<p>_<structure>.h5 and truths/p_<p>_<structure>.h5, and writes
# estimations/<PREFIX>_p<p>_<structure>.h5 in the same format as
# run_methods.jl.  Every estimator selects its hyperparameter by EBIC,
#     n (tr SΘ − logdet Θ) + |E| log n + 4 γ_ebic |E| log p,   γ_ebic = GAMMA_EBIC.
#
# Estimators (METHODS):
#   SCAD_EBIC_lla, MCP_EBIC_lla   GGMncv, with the local linear approximation
#                                 (USE_LLA).  Every n by default
#                                 (GGM_MIN_N_RATIO).
#   PCGLASSO_EBIC                 pcglassoFast, warm-started along the grid.
#   SPACE_EBIC                    space::space.joint with weight = NULL.
# The λ sweeps of GGMncv and pcglassoFast go from the sparse end and stop after
# PATIENCE consecutive values that do not improve the EBIC.  A GGMncv sweep
# also stops, keeping the best fit so far, when it has used GGM_SWEEP_BUDGET_S
# seconds or when GGMncv raises an error at some λ.  The field "stop" records
# why each sweep ended (1 patience, 2 end of the grid, 3 time budget, 4 error).
#
# R stores the partial correlations (L × M, upper triangle in the order of
# run_methods.jl), with failed fits as NaN columns.  After each fit the mean
# precision and recall are printed, as in run_methods.jl.
#
# Requirements:
#   install.packages(c("GGMncv", "space", "hdf5r"))
#   devtools::install_github("PrzeChoj/pcglassoFast")
#
# BLAS is pinned to one thread by re-executing the script.
#
# By default only p = 256 and the mean degrees ⟨d⟩ ∈ {2, 17.5} are fit, for
# every structure (DEFAULT_DIMS, DEFAULT_DEGREES).  The mean degrees can be
# changed with the environment variable RUN_DEGREES (e.g. "2,17.5" or "all").
#
# Usage:
#   Rscript run_r_methods.R                # p = 256, every structure
#   Rscript run_r_methods.R 64             # only p = 64
#   Rscript run_r_methods.R 256 torus      # only p = 256, torus
#   Rscript run_r_methods.R all            # every p
#   RUN_DEGREES=all Rscript run_r_methods.R   # every mean degree
# =====================================================================

# ---- pin BLAS to 1 thread (before any BLAS-linked package loads) -----
if (Sys.getenv("RUN_RMETHODS_PINNED") != "1") {
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
             MKL_NUM_THREADS = "1", RUN_RMETHODS_PINNED = "1")
  self <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  if (length(self) == 1L) {
    status <- system2("Rscript", c(self, commandArgs(trailingOnly = TRUE)))
    quit(save = "no", status = status)
  }
}

suppressPackageStartupMessages({
  # GGMncv is called as GGMncv::, so it is loaded only when used
  library(pcglassoFast)
  library(space)
  library(hdf5r)
})

if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {   # when sourced
  RhpcBLASctl::blas_set_num_threads(1L)
  try(RhpcBLASctl::omp_set_num_threads(1L), silent = TRUE)
}

# ---- configuration ---------------------------------------------------
DATA_DIR   <- "data/"
TRUTHS_DIR <- "truths/"
EST_DIR    <- "estimations/"

DEFAULT_DIMS    <- 256L           # NULL = every p
DEFAULT_DEGREES <- {              # NULL = every mean degree
  d <- Sys.getenv("RUN_DEGREES", "2,17.5")
  if (d == "all") NULL else as.numeric(strsplit(d, ",")[[1]])
}
DEGREE_TOL  <- 1e-6   # stored ⟨d⟩ matched to DEFAULT_DEGREES within this
MC_CORES   <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "12"))  # replicates in parallel
OVERWRITE   <- FALSE  # refit existing groups
VERBOSE     <- FALSE  # print the error of each failed fit
GAMMA_EBIC  <- 0.5

# --- GGMncv (SCAD, MCP) ---
# 0 = every n, 1 = only n ≥ p (environment variable GGM_MIN_N_RATIO)
GGM_MIN_N_RATIO  <- as.numeric(Sys.getenv("GGM_MIN_N_RATIO", "0"))
# seconds per replicate, checked after each λ (environment variable GGM_SWEEP_BUDGET_S)
GGM_SWEEP_BUDGET_S <- as.numeric(Sys.getenv("GGM_SWEEP_BUDGET_S", "900"))
USE_LLA         <- TRUE    # FALSE: one-step estimator from INITIAL
INITIAL          <- "ledoit_wolf"  # "ledoit_wolf" | "glasso" | "diagonal" (one-step only)
N_LAMBDA         <- 50L
LAMBDA_MIN_RATIO <- 0.01
GGMNCV_MAXIT     <- 100L    # LLA iterations per λ
GGMNCV_THR       <- 1e-4    # LLA stops when mean |ΔΘ| < GGMNCV_THR
GGM_PATIENCE     <- 3L

# --- PCGLASSO (pcglassoFast) ---
# 0 = every n, 1 = only n ≥ p (environment variable PCG_MIN_N_RATIO)
PCGLASSO_MIN_N_RATIO <- as.numeric(Sys.getenv("PCG_MIN_N_RATIO", "0"))
N_PCG_LAMBDA    <- 20L
PCG_LAM_LO_FRAC <- 0.05     # grid from LO to HI times √(log p / n)
PCG_LAM_HI_FRAC <- 5.0
PCGLASSO_ALPHA  <- NULL     # diagonal penalty α, NULL = 4/n (Carter et al.)
PCG_MAXIT       <- 1000L
PCG_TOL         <- 1e-3
PCG_PATIENCE    <- 3L

# --- SPACE (space::space.joint) ---
SPACE_MIN_N_RATIO    <- 0      # every n
SPACE_ITER           <- 3L     # alternating updates of the partial correlations and σ^ii
N_SPACE_LAMBDA       <- 20L
SPACE_LAM_LO_FRAC    <- 0.5    # grid from LO to HI times λ_ref = √n Φ⁻¹(1 − α_ref/(2p²))
SPACE_LAM_HI_FRAC    <- 5.0
SPACE_PATH_ALPHA_REF <- 0.1

EDGE_TOL <- 1e-8               # |r_ij| above this counts as an edge

# ---- helpers ---------------------------------------------------------
stopifnot(INITIAL %in% c("ledoit_wolf", "glasso", "diagonal"))
if (INITIAL == "glasso" && !requireNamespace("glassoFast", quietly = TRUE))
  stop("INITIAL='glasso' needs the glassoFast package (it ships with GGMncv).")

file_dim       <- function(f) as.integer(sub("^p_(\\d+)_.*$", "\\1", f))
file_structure <- function(f) sub("^p_\\d+_(.+)\\.h5$", "\\1", f)

att_num <- function(x) as.numeric(x)[1]
att_int <- function(x) as.integer(round(as.numeric(x)[1]))
att_str <- function(x) as.character(x)[1]

theta_to_pcor <- function(Theta) {
  d <- sqrt(diag(Theta)); P <- -Theta / (d %o% d); diag(P) <- 0; P
}

# columns with mean 0 and unit variance (the scale of the space.joint examples)
standardize_unit <- function(X) {
  apply(X, 2, function(x) { x <- x - mean(x); s <- sd(x); if (s > 0) x / s else x })
}

compute_initial <- function(Xm, Rc, n, p) {
  if (INITIAL == "ledoit_wolf") GGMncv::ledoit_wolf(Xm)
  else if (INITIAL == "glasso") glassoFast::glassoFast(S = Rc, rho = sqrt(log(p) / n))$wi
  else diag(nrow = p)
}

# EBIC of Θ, with the p diagonal entries counted (a constant).  Inf if Θ is not PD.
ggm_ebic <- function(S, Theta, n, edges, p, gamma_ebic = GAMMA_EBIC) {
  ld <- determinant(Theta, logarithm = TRUE)
  if (as.numeric(ld$sign) <= 0) return(Inf)
  n * (sum(S * Theta) - as.numeric(ld$modulus)) +
    log(n) * (edges + p) + 4 * gamma_ebic * edges * log(p)
}

# mean precision and recall over the replicates, as in run_methods.jl
pr_mean <- function(Rstore, utriRs, M) {
  if (is.null(utriRs)) return(c(NaN, NaN))
  Mt <- min(M, ncol(Rstore), ncol(utriRs))
  psum <- 0; pcnt <- 0L; rsum <- 0; rcnt <- 0L
  for (m in seq_len(Mt)) {
    if (any(is.nan(Rstore[, m]))) next
    e <- Rstore[, m] != 0; t <- utriRs[, m] != 0
    tp <- sum(e & t); fp <- sum(e & !t); fn <- sum(!e & t)
    if (tp + fp > 0) { psum <- psum + tp / (tp + fp); pcnt <- pcnt + 1L }
    rsum <- rsum + if (tp + fn > 0) tp / (tp + fn) else 0
    rcnt <- rcnt + 1L
  }
  c(if (pcnt == 0L) NaN else psum / pcnt, if (rcnt == 0L) NaN else rsum / rcnt)
}

fmt_metric <- function(x) if (is.nan(x) || is.na(x)) "  -  " else sprintf("%.3f", x)
print_pr <- function(pref, prec, rec, tag)
  cat(sprintf("   %-20s  precision %s   recall %s   %s\n",
              pref, fmt_metric(prec), fmt_metric(rec), tag))

# =====================================================================
# Method registry
# =====================================================================
make_ggmncv_method <- function(prefix, penalty, ic) {
  list(prefix = prefix, tagged = TRUE, min_n_ratio = GGM_MIN_N_RATIO,
    scalar_fields = c("lambda_sel", "gamma", "edges", "stop", "n_lambda_fit"),
    attrs = list(method = "ggmncv", penalty = penalty, ic = ic,
                 ebic_gamma = GAMMA_EBIC, initial = INITIAL, lla = USE_LLA,
                 maxit = GGMNCV_MAXIT, thr = GGMNCV_THR, patience = GGM_PATIENCE,
                 sweep_budget_s = GGM_SWEEP_BUDGET_S,
                 stop_codes = "1 patience, 2 end of grid, 3 time budget, 4 GGMncv error"),
    fit = function(Xm, n, p, ut) {
      Rc  <- cor(Xm)
      # With LLA, GGMncv ignores `initial`, but without one it computes
      # solve(Rc), which fails when Rc is singular, so the identity is passed.
      init <- if (USE_LLA) diag(p) else compute_initial(Xm, Rc, n, p)
      # GGMncv's grid, one λ at a time from the sparse end.  Each λ is fit
      # independently, so stopping early only skips the slow dense end.
      lmax <- max(abs(Rc - diag(p)))
      lams <- exp(seq(log(lmax), log(LAMBDA_MIN_RATIO * lmax), length.out = N_LAMBDA))
      best <- NULL; best_ic <- Inf; best_lam <- NaN; worse <- 0L
      stop_code <- 2L; nfit <- 0L; t0 <- Sys.time()
      for (lam in lams) {
        # At small λ and n < p, GGMncv can fail inside its LLA loop.  Smaller λ
        # are harder still, so the sweep ends there and keeps the best fit.
        f <- tryCatch(
          GGMncv::ggmncv(R = Rc, n = n, penalty = penalty, ic = ic, gamma = NULL,
                         ebic_gamma = GAMMA_EBIC, initial = init, lambda = lam,
                         LLA = USE_LLA, maxit = GGMNCV_MAXIT, thr = GGMNCV_THR,
                         select = "lambda", store = FALSE, progress = FALSE),
          error = function(e) NULL)
        if (is.null(f)) { stop_code <- 4L; break }
        nfit <- nfit + 1L
        e   <- sum(f$adj[upper.tri(f$adj)] != 0)
        icv <- f$fit$ic
        if (is.finite(icv) && icv < best_ic) {
          best <- f; best_ic <- icv; best_lam <- lam; worse <- 0L
        } else if (e > 0) {                # empty fits do not count
          worse <- worse + 1L
          if (worse >= GGM_PATIENCE) { stop_code <- 1L; break }
        }
        if (as.numeric(difftime(Sys.time(), t0, units = "secs")) > GGM_SWEEP_BUDGET_S) {
          stop_code <- 3L; break
        }
      }
      if (is.null(best)) return(list(R = rep(NaN, nrow(ut)), edges = NaN,
                                     lambda_sel = NaN, gamma = NaN,
                                     stop = stop_code, n_lambda_fit = nfit))
      P  <- if (!is.null(best$P)) best$P else theta_to_pcor(best$Theta)
      Rv <- P[ut]
      list(R = Rv, edges = sum(Rv != 0), lambda_sel = best_lam,
           gamma = if (!is.null(best$fit$gamma)) att_num(best$fit$gamma) else NaN,
           stop = stop_code, n_lambda_fit = nfit)
    })
}

make_pcglasso_method <- function(prefix) {
  list(prefix = prefix, tagged = FALSE, min_n_ratio = PCGLASSO_MIN_N_RATIO,
    scalar_fields = c("lambda_sel", "alpha", "edges"),
    attrs = list(method = "pcglassoFast", ic = "ebic", ebic_gamma = GAMMA_EBIC,
                 path = "warm", patience = PCG_PATIENCE),
    fit = function(Xm, n, p, ut) {
      S     <- cov(Xm)
      alpha <- if (is.null(PCGLASSO_ALPHA)) 4 / n else PCGLASSO_ALPHA
      lref  <- sqrt(log(p) / n)
      lams  <- exp(seq(log(PCG_LAM_HI_FRAC * lref), log(PCG_LAM_LO_FRAC * lref),
                       length.out = N_PCG_LAMBDA))
      # warm starts, as in pcglassoPath: from R = I, then from the previous fit
      R0 <- diag(p); R0i <- diag(p); D0 <- 1 / sqrt(diag(S))
      best_ic <- Inf; best_T <- NULL; best_lam <- NaN; best_edges <- NaN
      worse <- 0L
      for (lam in lams) {
        res <- tryCatch(pcglassoFast(S = S, lambda = lam, alpha = alpha,
                                     R0 = R0, R0_inv = R0i, D0 = D0,
                                     max_iter = PCG_MAXIT, tolerance = PCG_TOL),
                        error = function(e) NULL)
        if (is.null(res) || is.null(res$R)) break   # smaller λ are harder still
        R0 <- res$R; diag(R0) <- 1; R0i <- res$R_inv; D0 <- as.numeric(res$D)
        Dvec  <- if (is.matrix(res$D)) diag(res$D) else as.numeric(res$D)
        Theta <- (Dvec %o% Dvec) * res$R
        edges <- sum(abs(res$R[ut]) > EDGE_TOL)
        ic    <- ggm_ebic(S, Theta, n, edges, p)
        if (is.finite(ic) && ic < best_ic) {
          best_ic <- ic; best_T <- Theta; best_lam <- lam; best_edges <- edges
          worse <- 0L
        } else if (edges > 0) {            # empty fits do not count
          worse <- worse + 1L
          if (worse >= PCG_PATIENCE) break
        }
      }
      if (is.null(best_T)) return(list(R = rep(NaN, nrow(ut)), lambda_sel = NaN,
                                       alpha = alpha, edges = NaN))
      list(R = theta_to_pcor(best_T)[ut], lambda_sel = best_lam,
           alpha = alpha, edges = best_edges)
    })
}

# SPACE (space.joint returns the partial correlations as ParCor)
make_space_ebic_method <- function() {
  list(prefix = "SPACE_EBIC", tagged = FALSE, min_n_ratio = SPACE_MIN_N_RATIO,
    scalar_fields = c("lambda_sel", "edges"),
    attrs = list(method = "space", selection = "ebic", ebic_gamma = GAMMA_EBIC,
                 weight = "NULL", iter = SPACE_ITER),
    fit = function(Xm, n, p, ut) {
      Ys   <- standardize_unit(Xm)
      S    <- cor(Xm)
      lref <- sqrt(n) * qnorm(1 - SPACE_PATH_ALPHA_REF / (2 * p^2))
      lams <- exp(seq(log(SPACE_LAM_LO_FRAC * lref), log(SPACE_LAM_HI_FRAC * lref),
                      length.out = N_SPACE_LAMBDA))
      best_ic <- Inf; best_R <- NULL; best_lam <- NaN; best_edges <- NaN
      for (lam in lams) {
        cap <- capture.output(
          fit <- tryCatch(space.joint(Ys, lam1 = lam, lam2 = 0, weight = NULL, iter = SPACE_ITER),
                          error = function(e) NULL))
        if (is.null(fit) || is.null(fit$ParCor)) next
        Pc <- fit$ParCor; sig <- fit$sig.fit
        if (any(!is.finite(sig)) || any(sig <= 0)) next
        Rv    <- Pc[ut]; edges <- sum(abs(Rv) > EDGE_TOL)
        ssig  <- sqrt(sig)
        Theta <- -Pc * (ssig %o% ssig); diag(Theta) <- sig
        ic    <- ggm_ebic(S, Theta, n, edges, p)
        if (is.finite(ic) && ic < best_ic) {
          best_ic <- ic; best_R <- Rv; best_lam <- lam; best_edges <- edges
        }
      }
      if (is.null(best_R)) return(list(R = rep(NaN, nrow(ut)), lambda_sel = NaN, edges = NaN))
      list(R = best_R, lambda_sel = best_lam, edges = best_edges)
    })
}

# every entry ends with a comma, and the final NULL is dropped by Filter
METHODS <- Filter(Negate(is.null), list(
  make_ggmncv_method("SCAD_EBIC", "scad", "ebic"),
  make_ggmncv_method("MCP_EBIC",  "mcp",  "ebic"),
  make_pcglasso_method("PCGLASSO_EBIC"),
  make_space_ebic_method(),
  NULL
))

# =====================================================================
# main
# =====================================================================
run_r_methods <- function(dims = DEFAULT_DIMS, structure = NULL, degrees = DEFAULT_DEGREES,
                          data_dir = DATA_DIR, truths_dir = TRUTHS_DIR, est_dir = EST_DIR,
                          methods = METHODS, overwrite = OVERWRITE) {
  dir.create(est_dir, showWarnings = FALSE, recursive = TRUE)
  tag <- if (USE_LLA) "lla" else gsub("_", "", INITIAL)   # suffix of the GGMncv prefixes
  eff_prefix <- vapply(methods, function(m)
    if (isTRUE(m$tagged)) paste0(m$prefix, "_", tag) else m$prefix, "")
  group_min_ratio <- min(vapply(methods, function(m) m$min_n_ratio, numeric(1)))

  files <- list.files(data_dir, pattern = "^p_\\d+_.*\\.h5$")
  if (!is.null(dims))      files <- files[vapply(files, file_dim, 0L) %in% dims]
  if (!is.null(structure)) files <- files[vapply(files, file_structure, "") %in% structure]
  files <- sort(files)
  if (length(files) == 0L) { cat("no matching data banks in", data_dir, "\n"); return(invisible()) }

  cat(sprintf("run_r_methods · [%s] · initial=%s · γ_eBIC=%g · mc.cores=%d · %s\n",
              paste(eff_prefix, collapse = ", "), INITIAL, GAMMA_EBIC, MC_CORES,
              format(Sys.time(), "%Y-%m-%d %H:%M:%S")))
  t_start <- Sys.time(); total_fail <- 0L

  for (f in files) {
    p_f <- file_dim(f); s_f <- file_structure(f)
    din <- H5File$new(file.path(data_dir, f), mode = "r")
    tfile <- file.path(truths_dir, f)
    tin <- if (file.exists(tfile)) H5File$new(tfile, mode = "r") else NULL
    if (is.null(tin)) warning(sprintf("no truths bank %s — precision/recall will show '-'", tfile))
    eouts <- lapply(eff_prefix, function(pref) {
      h <- H5File$new(file.path(est_dir, sprintf("%s_p%d_%s.h5", pref, p_f, s_f)), mode = "a")
      h$flush()          # valid on disk even if the job is killed before any group
      h
    })
    names(eouts) <- eff_prefix

    tryCatch({
      truth_cache <- list()
      for (g in names(din)) {
        grp_in <- din[[g]]
        ga <- h5attributes(grp_in)
        p <- att_int(ga$p); n <- att_int(ga$n); M <- att_int(ga$M)
        degree <- att_num(ga$degree); signal <- att_num(ga$signal)
        m_edges <- att_int(ga$m_edges); struct <- att_str(ga$structure)
        tgroup <- att_str(ga$truth_group)
        if (!is.null(degrees) && !any(abs(degree - degrees) < DEGREE_TOL)) next

        cat(sprintf("── p=%d %s │ degree=%.2f signal=%.3f n=%d │ M=%d ──\n",
                    p, s_f, degree, signal, n, M))
        if (n < group_min_ratio * p) {
          cat(sprintf("   (all methods skip: n < %g·p)\n", group_min_ratio)); next
        }

        Xs <- grp_in[["Xs"]]$read()
        if (!identical(dim(Xs), c(n, p, M))) {
          Xs <- aperm(Xs, rev(seq_along(dim(Xs))))
          if (!identical(dim(Xs), c(n, p, M)))
            stop(sprintf("unexpected Xs dims for %s: got %s, expected (%d,%d,%d)",
                         g, paste(dim(Xs), collapse = "x"), n, p, M))
        }
        ut <- which(upper.tri(matrix(0, p, p)), arr.ind = TRUE)
        L  <- nrow(ut)

        if (is.null(truth_cache[[tgroup]])) {
          u <- if (!is.null(tin) && tin$exists(tgroup)) tin[[tgroup]][["utriRs"]]$read() else NULL
          if (!is.null(u) && nrow(u) != L) u <- t(u)
          truth_cache[[tgroup]] <- if (is.null(u)) NA else u
        }
        utriRs <- truth_cache[[tgroup]]
        if (length(utriRs) == 1L && is.na(utriRs)) utriRs <- NULL

        for (mi in seq_along(methods)) {
          meth <- methods[[mi]]; pref <- eff_prefix[mi]; eout <- eouts[[pref]]
          eg <- paste0(g, "_fit")

          if (n < meth$min_n_ratio * p) {
            cat(sprintf("   %-20s  (skipped: n < %g·p)\n", pref, meth$min_n_ratio)); next
          }
          if (eout$exists(eg)) {
            if (overwrite) eout$link_delete(eg)
            else {
              Rc <- tryCatch(eout[[eg]][["R"]]$read(), error = function(e) NULL)
              pr <- if (!is.null(Rc)) pr_mean(Rc, utriRs, M) else c(NaN, NaN)
              print_pr(pref, pr[1], pr[2], "(cached)"); next
            }
          }

          fitfun <- meth$fit
          fit_rep <- function(m) tryCatch({
            r <- fitfun(Xs[, , m], n, p, ut); r$ok <- TRUE; r$err <- NA_character_; r
          }, error = function(e) list(ok = FALSE, err = conditionMessage(e)))

          t0 <- Sys.time()
          results <- if (MC_CORES > 1L)
            parallel::mclapply(seq_len(M), fit_rep, mc.cores = MC_CORES)
          else lapply(seq_len(M), fit_rep)

          Rstore <- matrix(NaN, L, M)
          scal <- setNames(lapply(meth$scalar_fields, function(x) rep(NaN, M)), meth$scalar_fields)
          nfail <- 0L
          for (m in seq_len(M)) {
            r <- results[[m]]
            if (inherits(r, "try-error") || is.null(r) || !isTRUE(r$ok)) {
              nfail <- nfail + 1L
              if (VERBOSE && !is.null(r$err) && !is.na(r$err))
                message(sprintf("    %s fit failed (rep %d): %s", pref, m, r$err))
              next
            }
            Rstore[, m] <- r$R
            for (fld in meth$scalar_fields) scal[[fld]][m] <- r[[fld]]
          }
          total_fail <- total_fail + nfail

          og <- eout$create_group(eg)
          og[["R"]] <- Rstore
          for (fld in meth$scalar_fields) og[[fld]] <- scal[[fld]]
          h5attr(og, "structure")   <- struct
          h5attr(og, "p")           <- as.integer(p)
          h5attr(og, "degree")      <- as.double(degree)
          h5attr(og, "signal")      <- as.double(signal)
          h5attr(og, "n")           <- as.integer(n)
          h5attr(og, "m_edges")     <- as.integer(m_edges)
          h5attr(og, "M")           <- as.integer(M)
          h5attr(og, "truth_group") <- tgroup
          h5attr(og, "data_group")  <- g
          for (nm in names(meth$attrs)) h5attr(og, nm) <- meth$attrs[[nm]]
          eout$flush()

          dt <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
          pr <- pr_mean(Rstore, utriRs, M)
          tag_i <- if (nfail > 0) sprintf("(%.1fs, nfail=%d)", dt, nfail) else sprintf("(%.1fs)", dt)
          if ("stop" %in% meth$scalar_fields) {     # why the sweeps ended, e.g. "stop 1:15 3:1"
            sc <- table(scal$stop[is.finite(scal$stop)])
            if (length(sc) > 0)
              tag_i <- paste(tag_i, "stop", paste(names(sc), sc, sep = ":", collapse = " "))
          }
          print_pr(pref, pr[1], pr[2], tag_i)
        }
        flush.console()
      }
    }, finally = {
      for (h in eouts) try(h$close_all(), silent = TRUE)
      if (!is.null(tin)) try(tin$close_all(), silent = TRUE)
      try(din$close_all(), silent = TRUE)
    })
  }

  cat(sprintf("done · %.1f min · %d failure(s) · %s\n",
              as.numeric(difftime(Sys.time(), t_start, units = "mins")),
              total_fail, format(Sys.time(), "%Y-%m-%d %H:%M:%S")))
  invisible()
}

# ---- CLI -------------------------------------------------------------
if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  dims_arg   <- if (length(args) < 1) DEFAULT_DIMS else if (args[1] == "all") NULL else as.integer(args[1])
  struct_arg <- if (length(args) >= 2 && args[2] != "all") args[2] else NULL
  run_r_methods(dims = dims_arg, structure = struct_arg)
}
