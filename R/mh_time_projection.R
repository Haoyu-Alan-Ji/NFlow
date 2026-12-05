# Standalone timing benchmark for the B.5 hard-DSS component-wise MH kernel.
# Uses the exact r_input.csv files saved by the completed R ESS experiments.
# The projected 50,000-sweep time is NOT an executed MCMC chain or a convergence result.
# Usage: Rscript run_mh_time_projection_extra.R [results_dir] [bench_sweeps] [target_sweeps] [seed]

args <- commandArgs(trailingOnly = TRUE)
results_dir <- if (length(args) >= 1L) args[1L] else "results/ratflow"
bench_sweeps <- if (length(args) >= 2L) as.integer(args[2L]) else 1000L
target_sweeps <- if (length(args) >= 3L) as.integer(args[3L]) else 50000L
seed <- if (length(args) >= 4L) as.integer(args[4L]) else 400L
warmup_target <- 10000L
thin_target <- 10L
proposal_scale <- 0.10
adapt_every <- 100L
target_accept <- 0.44
split_seed <- 12345L
if (bench_sweeps < 1L || target_sweeps <= warmup_target)
  stop("Need a positive benchmark and target_sweeps > 10000 warm-up sweeps.")

cases <- data.frame(
  setting = c("AR(1) rho=0.25", "AR(1) rho=0.50", "AR(1) rho=0.75",
              "Poisson", "Boston +12 noise", "GSE32448 +30 noise"),
  cache = c("baseline_rho0.25", "baseline_rho0.5", "baseline_rho0.75",
            "poisson_baseline", "boston_noise12",
            "logistic_gse32448_tumor_genes40_noise30"),
  family = c("gaussian", "gaussian", "gaussian", "poisson", "gaussian", "logistic"),
  stringsAsFactors = FALSE
)

out_csv <- file.path(results_dir, paste0("mh_time_projected_seed", seed, ".csv"))
results <- list()

for (i in seq_len(nrow(cases))) {
  job <- cases[i, ]
  path <- file.path("data/ratflow", "_mcmc_original_R", job$cache,
                    paste0("seed_", seed), "r_input.csv")
  if (!file.exists(path)) stop("Missing completed ESS input: ", path,
                                "\nPass the directory used as COMMON['output'] to this script.")
  raw <- read.csv(path, check.names = FALSE)
  set.seed(split_seed)
  train <- sample.int(nrow(raw))[seq_len(floor(0.6 * nrow(raw)))]
  X <- as.matrix(raw[train, setdiff(names(raw), "y"), drop = FALSE])
  y <- as.numeric(raw$y[train])
  p <- ncol(X)
  d <- 2L * p + 1L
  n_train <- nrow(X)
  sigma2 <- 1.0  # All six existing runs: Gaussian variance fixed at one.
  poisson_constant <- if (job$family == "poisson") sum(lgamma(y + 1)) else 0

  log_post <- function(b) {
    V <- b[seq_len(p)]
    W <- b[p + seq_len(p)]
    W0 <- b[d]
    theta <- V * as.numeric(W > W0)
    eta <- as.numeric(X %*% theta)
    ll <- switch(job$family,
      gaussian = -0.5 * (sum((y - eta)^2) / sigma2 + n_train * log(2 * pi * sigma2)),
      poisson = sum(y * eta - exp(eta)) - poisson_constant,
      logistic = sum(y * eta - pmax(eta, 0) - log1p(exp(-abs(eta))))
    )
    ll - 0.5 * (sum(b^2) + d * log(2 * pi))
  }

  # One independent-prior-initialized chain, matching chain 1 in the uploaded MH code.
  set.seed(seed + 100000L)
  b <- rnorm(d)
  lp <- log_post(b)
  proposal_sd <- rep(proposal_scale, d)
  adapt_accept <- integer(d)
  cat(sprintf("[%d/%d] %-21s  family=%-8s  n_train=%d  p=%d  benchmark=%d sweeps\n",
              i, nrow(cases), job$setting, job$family, n_train, p, bench_sweeps))
  flush.console()

  t0 <- proc.time()[["elapsed"]]
  for (iter in seq_len(bench_sweeps)) {
    for (k in seq_len(d)) {
      candidate <- b
      candidate[k] <- rnorm(1L, mean = b[k], sd = proposal_sd[k])
      next_lp <- log_post(candidate)
      if (is.finite(next_lp) && log(runif(1L)) < next_lp - lp) {
        b <- candidate
        lp <- next_lp
        adapt_accept[k] <- adapt_accept[k] + 1L
      }
    }
    if (iter <= warmup_target && iter %% adapt_every == 0L) {
      rate <- adapt_accept / adapt_every
      step <- 0.5 / sqrt(iter / adapt_every)
      proposal_sd <- pmin(pmax(proposal_sd * exp(step * (rate - target_accept)), 1e-4), 2)
      adapt_accept[] <- 0L
    }
  }
  measured_s <- proc.time()[["elapsed"]] - t0
  projected_s <- measured_s * target_sweeps / bench_sweeps
  results[[i]] <- data.frame(
    setting = job$setting, family = job$family, method = "MH hard-DSS (projected)",
    seed = seed, n_train = n_train, p = p, benchmark_sweeps = bench_sweeps,
    target_sweeps = target_sweeps, warmup_target = warmup_target,
    thin_target = thin_target, draws_if_full_run = (target_sweeps - warmup_target) / thin_target,
    measured_s = round(measured_s, 4), multiplier = target_sweeps / bench_sweeps,
    projected_MH_s = round(projected_s, 2),
    input_csv = normalizePath(path, winslash = "/"),
    stringsAsFactors = FALSE
  )
  write.csv(do.call(rbind, results), out_csv, row.names = FALSE)
  cat(sprintf("  measured %.3f s x %.1f = projected %.2f s (NOT a completed MH run)\n",
              measured_s, target_sweeps / bench_sweeps, projected_s))
  flush.console()
}

cat("\nSaved:", normalizePath(out_csv, winslash = "/"), "\n")
print(do.call(rbind, results)[, c("setting", "family", "n_train", "p",
                                  "measured_s", "multiplier", "projected_MH_s")],
      row.names = FALSE)
