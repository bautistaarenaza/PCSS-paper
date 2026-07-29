#!/usr/bin/env Rscript
# =====================================================================
# run_r_methods.R — R-based benchmark estimators over every generated dataset.
#
# Route-A companion to run_methods.jl: reads the same data banks
# (data/p_<p>_<structure>.h5), fits the R-only methods, scores each against the
# paired ground truth (truths/p_<p>_<structure>.h5), and writes per-method
# estimation files (estimations/<PREFIX>_p<p>_<structure>.h5) in the SAME
# on-disk schema the Julia harness uses.  pr_table.jl discovers these files.
#
# Model selection uses the Extended BIC (Foygel & Drton 2010) throughout —
# EBIC = −2ℓ + |E|·log n + 4·γ_eBIC·|E|·log p — with γ_eBIC = GAMMA_EBIC (0.5).
# EBIC's log-p complexity charge keeps the selectors conservative when p ≫ n,
# where plain BIC under-penalizes the ~p²/2 candidate edges.  (SPACE_a<α> is the
# one exception: it uses a fixed finite-sample penalty, not an IC.)
#
# Methods (registry below; each carries its own `fit` and `min_n_ratio`):
#   SCAD_EBIC / MCP_EBIC     nonconvex penalised GGM (GGMncv), λ by EBIC
#       (ic="ebic", ebic_gamma=GAMMA_EBIC); initial per the INITIAL knob (tag
#       appended to the prefix).  Skipped for n < MIN_N_RATIO·p (they hang there).
#   PCGLASSO_EBIC            pcglassoFast, λ by an EBIC sweep.  Runs at n < p.
#   SPACE_EBIC               space::space.joint (weight=NULL), λ₁ swept, EBIC-selected.
#   SPACE_a<α>               space::space.joint (weight=NULL) at the fixed
#       finite-sample penalty λ₁ = SPACE_LAM_SCALE·√n·Φ⁻¹(1−α/2p²) (√n, not the
#       SPACE doc's n^{3/2} — a known typo); α is the SPACE_ALPHA knob, baked into
#       the prefix (e.g. SPACE_a0p01).  NOT an IC method — unaffected by EBIC.
#   PCGLASSO and SPACE run at n < p by default (high-dim, low-sample regime).
#
# Conventions.  All methods store R (L×M partial correlations, strict upper
# triangle, order (i,j) j=2:p, i=1:j−1), with the same sign as the truth
# (ρ_ij = −Θ_ij/√(Θ_ii Θ_jj)).  SPACE returns ρ directly; pcglassoFast returns
# −ρ (mapped via Θ = D R D → theta_to_pcor); GGMncv returns ρ via $P.  Failed
# replicates are NaN columns (skipped by pr_mean).
#
# After each fit the mean precision/recall over the config's replicates is
# printed (empty-prediction / failure convention identical to run_methods.jl:
# empty predictions drop out of the precision mean; "-" only if no replicate
# predicted an edge).  Cached groups are re-scored from disk and shown "(cached)".
#
# Requirements:
#   install.packages(c("GGMncv", "space", "hdf5r"))         # glassoFast ships w/ GGMncv
#   devtools::install_github("PrzeChoj/pcglassoFast")       # needs a C++/Fortran toolchain
#
# BLAS is pinned to one thread automatically (self re-exec).  Launch normally.
#
# Usage:
#   Rscript run_r_methods.R                # all data banks
#   Rscript run_r_methods.R 64             # only p = 64
#   Rscript run_r_methods.R 64 torus       # only p = 64, torus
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
  library(GGMncv)
  library(pcglassoFast)
  library(space)
  library(hdf5r)
})

if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {   # sourced-case fallback
  RhpcBLASctl::blas_set_num_threads(1L)
  try(RhpcBLASctl::omp_set_num_threads(1L), silent = TRUE)
}

# ---- configuration ---------------------------------------------------
DATA_DIR   <- "data/"
TRUTHS_DIR <- "truths/"
EST_DIR    <- "estimations/"

MIN_N_RATIO <- 1.0    # default per-method skip: skip on configs with n < ratio·p
MC_CORES    <- 12L    # replicate-level parallelism (fork; Linux/macOS)
OVERWRITE   <- FALSE  # refit groups that already exist?
VERBOSE     <- FALSE  # print the error message for each failed replicate?
GAMMA_EBIC  <- 0.5    # Foygel–Drton EBIC parameter, shared by every IC-selected
                      # method (γ=0 ⇒ BIC; 0.5 is the standard robust default)

# --- GGMncv (SCAD / MCP) knobs ---
INITIAL          <- "ledoit_wolf"  # "ledoit_wolf" | "glasso" | "diagonal"  (tag -> filename)
USE_LLA          <- FALSE
N_LAMBDA         <- 50L
LAMBDA_MIN_RATIO <- 0.01
GGMNCV_MAXIT     <- 100L

# --- PCGLASSO (pcglassoFast) knobs ---
PCGLASSO_MIN_N_RATIO <- 0     # 0 = attempt every n (incl. n < p); set 1.0 to skip
N_PCG_LAMBDA    <- 20L
PCG_LAM_LO_FRAC <- 0.05
PCG_LAM_HI_FRAC <- 5.0
PCGLASSO_ALPHA  <- NULL        # diagonal penalty α; NULL = 4/n (Carter et al.)
PCG_MAXIT       <- 1000L
PCG_TOL         <- 1e-3

# --- SPACE (space::space.joint) knobs ---
SPACE_MIN_N_RATIO    <- 0      # SPACE targets n < p; attempt every n
SPACE_ITER           <- 3L     # JSRM iterations (>=2 since sig is estimated)
SPACE_ALPHA          <- 0.01   # KNOB: level for the fixed-penalty variant (baked into prefix)
SPACE_LAM_SCALE      <- 1.0    # constant on the √n·Φ⁻¹(1−α/2p²) penalty (the FWER-threshold
                               # scale — √n, NOT the SPACE doc's n^{3/2}, which is a typo).
                               # Package example used 1.56 (weight=NULL); a validated multiplier
                               # range is ~[0.7,4] — bump this if the fixed-α variant is dense.
N_SPACE_LAMBDA       <- 20L    # EBIC λ-path length
SPACE_LAM_LO_FRAC    <- 0.5    # EBIC path spans [LO,HI]·λ_ref, brackets the validated ~[0.7,4]
SPACE_LAM_HI_FRAC    <- 5.0
SPACE_PATH_ALPHA_REF <- 0.1    # α to centre the EBIC λ-path (matches the reference implementation)

EDGE_TOL <- 1e-8              # |partial corr| above this counts as a selected edge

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

# columns to mean 0, unit variance.  SPACE penalises the scale-free partial
# correlations, so standardization only fixes the λ₁ scale — and unit variance
# matches the working scale of the space.joint package example, whereas
# L2-norm-1 columns would need a λ₁ that is ~n² different.
standardize_unit <- function(X) {
  apply(X, 2, function(x) { x <- x - mean(x); s <- sd(x); if (s > 0) x / s else x })
}

compute_initial <- function(Xm, Rc, n, p) {
  if (INITIAL == "ledoit_wolf") ledoit_wolf(Xm)
  else if (INITIAL == "glasso") glassoFast::glassoFast(S = Rc, rho = sqrt(log(p) / n))$wi
  else diag(nrow = p)
}

# Gaussian Extended BIC (Foygel & Drton 2010) of a precision estimate Θ on
# sample covariance S (n samples):
#   n·(tr SΘ − logdet Θ) + (edges + p)·log n + 4·γ_eBIC·edges·log p
# The last term is the EBIC extension (γ_eBIC = 0 recovers plain BIC); the +p·log n
# is the diagonal, a constant across λ.  Returns Inf if Θ is not PD.
ggm_ebic <- function(S, Theta, n, edges, p, gamma_ebic = GAMMA_EBIC) {
  ld <- determinant(Theta, logarithm = TRUE)
  if (as.numeric(ld$sign) <= 0) return(Inf)
  n * (sum(S * Theta) - as.numeric(ld$modulus)) +
    log(n) * (edges + p) + 4 * gamma_ebic * edges * log(p)
}

# mean precision / recall over a config's replicates (run_methods.jl convention)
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
  list(prefix = prefix, tagged = TRUE, min_n_ratio = MIN_N_RATIO,
    scalar_fields = c("lambda_sel", "gamma", "edges"),
    attrs = list(method = "ggmncv", penalty = penalty, ic = ic,
                 ebic_gamma = GAMMA_EBIC, initial = INITIAL, lla = USE_LLA),
    fit = function(Xm, n, p, ut) {
      Rc  <- cor(Xm)
      fit <- ggmncv(R = Rc, n = n, penalty = penalty, ic = ic, gamma = NULL,
                    ebic_gamma = GAMMA_EBIC,
                    initial = compute_initial(Xm, Rc, n, p),
                    LLA = USE_LLA, maxit = GGMNCV_MAXIT,
                    n_lambda = N_LAMBDA, lambda_min_ratio = LAMBDA_MIN_RATIO,
                    select = "lambda", store = FALSE, progress = FALSE)
      P  <- if (!is.null(fit$P)) fit$P else theta_to_pcor(fit$Theta)
      Rv <- P[ut]
      list(R = Rv, edges = sum(Rv != 0),
           lambda_sel = if (!is.null(fit$lambda)) att_num(fit$lambda) else NaN,
           gamma      = if (!is.null(fit$gamma))  att_num(fit$gamma)  else NaN)
    })
}

make_pcglasso_method <- function(prefix) {
  list(prefix = prefix, tagged = FALSE, min_n_ratio = PCGLASSO_MIN_N_RATIO,
    scalar_fields = c("lambda_sel", "alpha", "edges"),
    attrs = list(method = "pcglassoFast", ic = "ebic", ebic_gamma = GAMMA_EBIC),
    fit = function(Xm, n, p, ut) {
      S     <- cov(Xm)
      alpha <- if (is.null(PCGLASSO_ALPHA)) 4 / n else PCGLASSO_ALPHA
      lref  <- sqrt(log(p) / n)
      lams  <- exp(seq(log(PCG_LAM_LO_FRAC * lref), log(PCG_LAM_HI_FRAC * lref),
                       length.out = N_PCG_LAMBDA))
      best_ic <- Inf; best_T <- NULL; best_lam <- NaN; best_edges <- NaN
      for (lam in lams) {
        res <- tryCatch(pcglassoFast(S = S, lambda = lam, alpha = alpha,
                                     max_iter = PCG_MAXIT, tolerance = PCG_TOL),
                        error = function(e) NULL)
        if (is.null(res) || is.null(res$R)) next
        Dvec  <- if (is.matrix(res$D)) diag(res$D) else as.numeric(res$D)
        Theta <- (Dvec %o% Dvec) * res$R
        edges <- sum(abs(res$R[ut]) > EDGE_TOL)
        ic    <- ggm_ebic(S, Theta, n, edges, p)
        if (is.finite(ic) && ic < best_ic) {
          best_ic <- ic; best_T <- Theta; best_lam <- lam; best_edges <- edges
        }
      }
      if (is.null(best_T)) return(list(R = rep(NaN, nrow(ut)), lambda_sel = NaN,
                                       alpha = alpha, edges = NaN))
      list(R = theta_to_pcor(best_T)[ut], lambda_sel = best_lam,
           alpha = alpha, edges = best_edges)
    })
}

# SPACE, EBIC-selected λ₁ (space.joint returns ParCor = ρ directly)
make_space_ebic_method <- function() {
  list(prefix = "SPACE_EBIC", tagged = FALSE, min_n_ratio = SPACE_MIN_N_RATIO,
    scalar_fields = c("lambda_sel", "edges"),
    attrs = list(method = "space", selection = "ebic", ebic_gamma = GAMMA_EBIC,
                 weight = "NULL", iter = SPACE_ITER),
    fit = function(Xm, n, p, ut) {
      Ys   <- standardize_unit(Xm)
      S    <- cor(Xm)                        # cov of the unit-variance data (matches sig.fit scale)
      lref <- sqrt(n) * qnorm(1 - SPACE_PATH_ALPHA_REF / (2 * p^2))  # √n, not n^{3/2} (SPACE-doc typo)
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
        Theta <- -Pc * (ssig %o% ssig); diag(Theta) <- sig   # Θ from ρ and diag σ^ii
        ic    <- ggm_ebic(S, Theta, n, edges, p)
        if (is.finite(ic) && ic < best_ic) {
          best_ic <- ic; best_R <- Rv; best_lam <- lam; best_edges <- edges
        }
      }
      if (is.null(best_R)) return(list(R = rep(NaN, nrow(ut)), lambda_sel = NaN, edges = NaN))
      list(R = best_R, lambda_sel = best_lam, edges = best_edges)
    })
}

# SPACE at the fixed finite-sample penalty for level SPACE_ALPHA (NOT an IC method)
make_space_fixed_method <- function() {
  atag <- sub("\\.", "p", format(SPACE_ALPHA, scientific = FALSE))
  list(prefix = paste0("SPACE_a", atag), tagged = FALSE, min_n_ratio = SPACE_MIN_N_RATIO,
    scalar_fields = c("lambda_sel", "edges"),
    attrs = list(method = "space", selection = "alpha", alpha = SPACE_ALPHA,
                 weight = "NULL", iter = SPACE_ITER),
    fit = function(Xm, n, p, ut) {
      Ys   <- standardize_unit(Xm)
      lam1 <- SPACE_LAM_SCALE * sqrt(n) * qnorm(1 - SPACE_ALPHA / (2 * p^2))  # √n (SPACE-doc typo)
      cap  <- capture.output(
        fit <- space.joint(Ys, lam1 = lam1, lam2 = 0, weight = NULL, iter = SPACE_ITER))
      Rv   <- fit$ParCor[ut]
      list(R = Rv, lambda_sel = lam1, edges = sum(abs(Rv) > EDGE_TOL))
    })
}

METHODS <- list(
  make_ggmncv_method("SCAD_EBIC", "scad", "ebic"),
  make_ggmncv_method("MCP_EBIC",  "mcp",  "ebic"),
  make_pcglasso_method("PCGLASSO_EBIC"),
  make_space_ebic_method(),
  make_space_fixed_method()
)

# =====================================================================
# main
# =====================================================================
run_r_methods <- function(dims = NULL, structure = NULL,
                          data_dir = DATA_DIR, truths_dir = TRUTHS_DIR, est_dir = EST_DIR,
                          methods = METHODS, overwrite = OVERWRITE) {
  dir.create(est_dir, showWarnings = FALSE, recursive = TRUE)
  tag <- gsub("_", "", INITIAL)
  eff_prefix <- vapply(methods, function(m)
    if (isTRUE(m$tagged)) paste0(m$prefix, "_", tag) else m$prefix, "")
  group_min_ratio <- min(vapply(methods, function(m) m$min_n_ratio, numeric(1)))

  files <- list.files(data_dir, pattern = "^p_\\d+_.*\\.h5$")
  if (!is.null(dims))      files <- files[vapply(files, file_dim, 0L) == dims]
  if (!is.null(structure)) files <- files[vapply(files, file_structure, "") == structure]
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
    eouts <- lapply(eff_prefix, function(pref)
      H5File$new(file.path(est_dir, sprintf("%s_p%d_%s.h5", pref, p_f, s_f)), mode = "a"))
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

        # ground truth for this config (cached per truth_group)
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
            else {                                        # re-score cached from disk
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
  dims_arg   <- if (length(args) >= 1) as.integer(args[1]) else NULL
  struct_arg <- if (length(args) >= 2) args[2] else NULL
  run_r_methods(dims = dims_arg, structure = struct_arg)
}
