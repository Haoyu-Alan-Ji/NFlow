# Fixed-length known-variance hard-DSS component-wise random-walk MH.
# Eight chains run sequentially.
# Each chain runs a fixed number of iterations without convergence diagnostics.

rm(list = ls())

resolve_path <- function(x) {
  if (grepl("^(/|[A-Za-z]:[/\\\\])", x)) {
    return(normalizePath(
      x,
      winslash = "/",
      mustWork = FALSE
    ))
  }

  normalizePath(
    file.path(getwd(), x),
    winslash = "/",
    mustWork = FALSE
  )
}

make_split <- function(
  n,
  split_seed,
  train_frac = 0.6,
  val_frac = 0.2
) {
  set.seed(as.integer(split_seed))
  idx <- sample.int(n)

  n_train <- floor(train_frac * n)
  n_val <- floor(val_frac * n)

  list(
    train = idx[seq_len(n_train)],
    val = idx[(n_train + 1L):(n_train + n_val)],
    test = idx[(n_train + n_val + 1L):n],
    n_train = n_train,
    n_val = n_val,
    n_test = n - n_train - n_val
  )
}

read_data_csv <- function(job, split_seed) {
  dat <- read.csv(
    resolve_path(job$data_path),
    check.names = FALSE
  )

  beta_tbl <- read.csv(
    resolve_path(job$beta_path),
    check.names = FALSE
  )

  X_full <- as.matrix(
    dat[, setdiff(names(dat), "y"), drop = FALSE]
  )

  split <- make_split(
    n = nrow(X_full),
    split_seed = split_seed
  )

  list(
    X = X_full[split$train, , drop = FALSE],
    y = dat$y[split$train],
    beta_true = as.numeric(beta_tbl$beta_true),
    n = nrow(X_full),
    p = ncol(X_full),
    n_train = split$n_train,
    n_val = split$n_val,
    n_test = split$n_test
  )
}

new_chain <- function(
  initial_state,
  log_post,
  proposal_scale
) {
  list(
    state = initial_state,
    log_post = log_post(initial_state),
    proposal_sd = rep(
      proposal_scale,
      length(initial_state)
    ),
    accept_total = integer(length(initial_state)),
    adapt_accept = integer(length(initial_state)),
    adapt_count = 0L,
    runtime_s = 0
  )
}

run_chain <- function(
  chain,
  log_post,
  n_iter,
  warmup,
  chain_id,
  adapt_every = 100L,
  target_accept = 0.44,
  print_every = 5000L
) {
  d <- length(chain$state)
  t0 <- proc.time()[["elapsed"]]

  for (iter in seq_len(n_iter)) {
    accepted <- integer(d)

    for (k in seq_len(d)) {
      proposal <- chain$state

      proposal[k] <- rnorm(
        1L,
        mean = chain$state[k],
        sd = chain$proposal_sd[k]
      )

      proposal_log_post <- log_post(proposal)

      if (
        is.finite(proposal_log_post) &&
        log(runif(1L)) <
          proposal_log_post - chain$log_post
      ) {
        chain$state <- proposal
        chain$log_post <- proposal_log_post
        accepted[k] <- 1L
      }
    }

    chain$accept_total <-
      chain$accept_total + accepted

    if (iter <= warmup) {
      chain$adapt_accept <-
        chain$adapt_accept + accepted

      chain$adapt_count <-
        chain$adapt_count + 1L

      if (iter %% adapt_every == 0L) {
        acceptance_rate <-
          chain$adapt_accept / chain$adapt_count

        step <-
          0.5 / sqrt(iter / adapt_every)

        chain$proposal_sd <-
          chain$proposal_sd *
          exp(
            step *
              (acceptance_rate - target_accept)
          )

        chain$proposal_sd <- pmin(
          pmax(chain$proposal_sd, 1e-4),
          2
        )

        chain$adapt_accept[] <- 0L
        chain$adapt_count <- 0L
      }
    }

    if (
      iter %% print_every == 0L ||
      iter == n_iter
    ) {
      cat(
        "[mh] chain", chain_id,
        "iteration", iter,
        "acceptance",
        round(
          mean(chain$accept_total / iter),
          3
        ),
        "\n"
      )
    }
  }

  chain$runtime_s <-
    proc.time()[["elapsed"]] - t0

  chain
}

run_mh_one <- function(
  job,
  n_chains = 8L,
  n_iter = 50000L,
  warmup = 10000L,
  proposal_scale = 0.10,
  split_seed = 12345L,
  print_every = 5000L
) {
  dat <- read_data_csv(
    job = job,
    split_seed = split_seed
  )

  p <- dat$p
  d <- 2L * p + 1L

  sigma2 <- if (
    "sigma2" %in% names(job) &&
    !is.na(job$sigma2)
  ) {
    as.numeric(job$sigma2)
  } else {
    1
  }

  log_post <- function(b) {
    V <- b[seq_len(p)]
    W <- b[p + seq_len(p)]
    W0 <- b[2L * p + 1L]

    beta <- V * as.numeric(W > W0)
    mu <- as.numeric(dat$X %*% beta)

    -0.5 * (
      sum((dat$y - mu)^2) / sigma2 +
      dat$n_train * log(2 * pi * sigma2) +
      sum(b^2) +
      d * log(2 * pi)
    )
  }

  chains <- vector("list", n_chains)
  total_t0 <- proc.time()[["elapsed"]]

  for (chain_id in seq_len(n_chains)) {
    chain_seed <-
      as.integer(job$seed) +
      100000L * chain_id

    set.seed(chain_seed)

    initial_state <- rnorm(d)

    chain <- new_chain(
      initial_state = initial_state,
      log_post = log_post,
      proposal_scale = proposal_scale
    )

    cat(
      "[mh] starting chain", chain_id,
      "seed", chain_seed,
      "\n"
    )

    chains[[chain_id]] <- run_chain(
      chain = chain,
      log_post = log_post,
      n_iter = n_iter,
      warmup = warmup,
      chain_id = chain_id,
      print_every = print_every
    )
  }

  total_runtime_s <-
    proc.time()[["elapsed"]] - total_t0

  mh_runtime_s <- sum(vapply(
    chains,
    function(x) x$runtime_s,
    numeric(1)
  ))

  chain_summary <- do.call(
    rbind,
    lapply(
      seq_len(n_chains),
      function(chain_id) {
        chain <- chains[[chain_id]]

        data.frame(
          chain = chain_id,
          chain_seed =
            as.integer(job$seed) +
            100000L * chain_id,
          n_iter = n_iter,
          warmup = warmup,
          postwarmup = n_iter - warmup,
          mean_acceptance = mean(
            chain$accept_total / n_iter
          ),
          mean_proposal_sd = mean(
            chain$proposal_sd
          ),
          min_proposal_sd = min(
            chain$proposal_sd
          ),
          max_proposal_sd = max(
            chain$proposal_sd
          ),
          runtime_s = chain$runtime_s
        )
      }
    )
  )

  summary <- data.frame(
    method = "naive_componentwise_rwm",
    setting = as.character(job$setting),
    seed = as.integer(job$seed),
    n = dat$n,
    p = p,
    n_train = dat$n_train,
    n_chains = n_chains,
    initialization = "independent_prior_draws",
    execution = "sequential_chains",
    stopping_rule = "fixed_iterations",
    n_iter_per_chain = n_iter,
    warmup_per_chain = warmup,
    postwarmup_per_chain = n_iter - warmup,
    thinning = 1L,
    proposal_scale_initial = proposal_scale,
    target_acceptance = 0.44,
    mean_acceptance = mean(
      chain_summary$mean_acceptance
    ),
    full_log_posterior_evaluations =
      as.numeric(n_chains) *
      (
        1 +
        as.numeric(n_iter) * d
      ),
    mh_runtime_s = mh_runtime_s,
    overhead_runtime_s =
      total_runtime_s - mh_runtime_s,
    total_runtime_s = total_runtime_s
  )

  dir.create(
    job$out_dir,
    recursive = TRUE,
    showWarnings = FALSE
  )

  write.csv(
    summary,
    file.path(
      job$out_dir,
      "mh_runtime_summary.csv"
    ),
    row.names = FALSE
  )

  write.csv(
    chain_summary,
    file.path(
      job$out_dir,
      "mh_chain_summary.csv"
    ),
    row.names = FALSE
  )

  summary
}

args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 3L) {
  stop(
    paste(
      "Usage: Rscript run_mh_hard_dss.R",
      "manifest row_id output_root",
      "[n_chains] [n_iter] [warmup]",
      "[proposal_scale] [split_seed] [print_every]"
    )
  )
}

manifest_path <- resolve_path(args[[1L]])
row_id <- as.integer(args[[2L]])
output_root <- resolve_path(args[[3L]])

manifest <- read.csv(
  manifest_path,
  stringsAsFactors = FALSE
)

job <- manifest[row_id, ]

job$out_dir <- file.path(
  output_root,
  as.character(job$setting),
  paste0(
    "seed_",
    as.integer(job$seed)
  )
)

n_chains <- if (length(args) >= 4L) {
  as.integer(args[[4L]])
} else {
  8L
}

n_iter <- if (length(args) >= 5L) {
  as.integer(args[[5L]])
} else {
  50000L
}

warmup <- if (length(args) >= 6L) {
  as.integer(args[[6L]])
} else {
  10000L
}

proposal_scale <- if (length(args) >= 7L) {
  as.numeric(args[[7L]])
} else {
  0.10
}

split_seed <- if (length(args) >= 8L) {
  as.integer(args[[8L]])
} else {
  12345L
}

print_every <- if (length(args) >= 9L) {
  as.integer(args[[9L]])
} else {
  5000L
}

if (n_chains < 1L) {
  stop("n_chains must be positive.")
}

if (
  warmup < 0L ||
  n_iter <= warmup
) {
  stop(
    "Require 0 <= warmup < n_iter."
  )
}

if (print_every < 1L) {
  stop("print_every must be positive.")
}

cat("[info] method: fixed-length component-wise RWM\n")
cat("[info] chains run sequentially\n")
cat("[info] manifest:", manifest_path, "\n")
cat(
  "[info] setting:",
  job$setting,
  "seed:",
  job$seed,
  "\n"
)
cat(
  "[info] data:",
  resolve_path(job$data_path),
  "\n"
)
cat(
  "[info] beta:",
  resolve_path(job$beta_path),
  "\n"
)
cat(
  "[info] chains:",
  n_chains,
  "iterations per chain:",
  n_iter,
  "warmup:",
  warmup,
  "\n"
)
cat(
  "[info] post-warmup per chain:",
  n_iter - warmup,
  "\n"
)
cat(
  "[info] proposal scale:",
  proposal_scale,
  "\n"
)
cat(
  "[info] out_dir:",
  job$out_dir,
  "\n"
)

result <- run_mh_one(
  job = job,
  n_chains = n_chains,
  n_iter = n_iter,
  warmup = warmup,
  proposal_scale = proposal_scale,
  split_seed = split_seed,
  print_every = print_every
)

print(result)