# ==============================================================================
# 1. FUNCTIONS SHARED BY SIMULATION AND REAL-DATA ANALYSIS ---------------------
# ==============================================================================
library(VGAM)   
library(MASS)
library(nnet)
library(mgcv)
library(Matrix)
library(glmnet)
library(ordinalNet)

# ==============================================================================
# Stratified CV function 
# ==============================================================================
make_folds <- function(y_fac, K, seed = NULL) {
  
  if (!is.null(seed)) set.seed(seed)
  
  fid <- integer(length(y_fac))
  
  for (lvl in levels(y_fac)) {
    idx <- which(y_fac == lvl)
    fid[idx] <- sample(rep(seq_len(K), length.out = length(idx)))
  }
  list(fold_id = fid, fold_list = split(seq_along(y_fac), fid))
}


# ==============================================================================
# Probability correction 
# ==============================================================================
clip_probs <- function(P) {
  P <- pmax(P, 1e-15)
  P / rowSums(P)
}

# ==============================================================================
# Evaluation metrics 
#   MZE = 1 - accuracy (misclassification error)
#   MAE = mean |predicted - true| (mean absolute error)
#   NLL = log-loss (negative log-likelihood)
#   --> how much probability the model assigns to the actual observed category
#   RPS = ranked probability score, divided by (K-1) (ranked probability score)
#   --> difference between predicted cumulative probs and observed cumulative probs
# ==============================================================================
metrics_from_probs <- function(P, y) {
  
  y <- as.integer(y)
  P <- clip_probs(P)
  
  K <- ncol(P)
  
  if (nrow(P) != length(y) ||
      any(y < 1 | y > K)) {
    stop("Incompatible predictions and outcomes.")
  }
  
  # Predicted category
  y_hat <- max.col(P, ties.method = "first")
  
  # Cumulative probabilities
  cumP <- t(apply(P, 1, cumsum))
  
  # Observed cumulative indicators
  cumY <- outer(y, seq_len(K - 1), "<=") * 1
  
  c(
    MZE = mean(y_hat != y),
    MAE = mean(abs(y_hat - y)),
    NLL = -mean(log(P[cbind(seq_along(y), y)])),
    RPS = mean(rowSums(
      (cumP[, -K, drop = FALSE] - cumY)^2
    )) / (K - 1)
  )
}

# ==============================================================================
# Penalized proportional-odds model 
# i.e. ordinal logistic regression with penalization 
# ==============================================================================
pick_lambda <- function(cv_nll, fold_sizes) {          # cv_nll: lambda x fold matrix of per-fold mean NLL
  mean_nll   <- rowMeans(cv_nll, na.rm = TRUE)
  se_nll     <- apply(cv_nll, 1, sd, na.rm = TRUE) / sqrt(ncol(cv_nll))
  pooled_nll <- as.vector(cv_nll %*% fold_sizes) / sum(fold_sizes)
  best_idx   <- which.min(mean_nll)
  idx_1se    <- min(which(mean_nll <= mean_nll[best_idx] + se_nll[best_idx]))
  list(mean_nll = mean_nll, se_nll = se_nll, pooled_nll = pooled_nll,
       best_idx = best_idx, idx_1se = idx_1se)
}

# tune_onet(): fits the standard ordinal model (one common effect per covariate) 
# with a shrinkage penalty (lasso, elastic net or ridge). 
# - The penalty strength λ is tried over a grid of 30 values. 
# - Cross-validation measures how well each λ predicts held-out data. 
# - It returns the fitted path plus two choices of λ: min (best CV score) and 1se 
#   (the strongest penalty still within one standard error of the best, i.e. the simplest model that is nearly as good).

tune_onet <- function(x_mat, y_fac, folds, alpha) {
  tn <- ordinalNetTune(
    x = x_mat,
    y = y_fac,
    folds = folds,
    alpha = alpha,
    standardize = TRUE,
    family = "cumulative",
    link = "logit",
    reverse = TRUE,
    parallelTerms = TRUE,
    nonparallelTerms = FALSE,
    nLambda = 30,
    lambdaMinRatio = 1e-4,
    threshIn = 1e-4,
    threshOut = 1e-4,
    printProgress = FALSE,
    warn = FALSE
  )
  sel <- pick_lambda(sweep(-tn$loglik, 2L, lengths(folds), "/"), lengths(folds))
  c(sel, list(fit_full = tn$fit, lam_grid = tn$lambdaVals,
              edf_min = as.numeric(tn$fit$nNonzero[sel$best_idx]),
              edf_1se = as.numeric(tn$fit$nNonzero[sel$idx_1se]),
              naive_nll_min = sel$pooled_nll[sel$best_idx],
              naive_nll_1se = sel$pooled_nll[sel$idx_1se]))
}

# ==============================================================================
# NPOM (each cut-point gets its own covariate effects)
# ==============================================================================

# cumprobs_to_probs: turns cumulative probabilities into per-class probabilities by differencing.
cumprobs_to_probs <- function(F_raw, level_names = NULL) {
  P <- cbind(F_raw, 1) - cbind(0, F_raw)      # P(Y = k) = F_k - F_{k-1}
  colnames(P) <- level_names
  P
}

# isotonic_repair: fixes the crossing. 
# For any row whose cumulative probabilities are not in increasing order, 
# it finds the closest increasing sequence, so all probabilities are valid.

isotonic_repair <- function(F_raw, level_names = NULL) {
  F_iso <- F_raw
  bad <- which(apply(F_raw, 1L, is.unsorted))
  for (i in bad)
    F_iso[i, ] <- as.numeric(isoreg(F_raw[i, ])$yf)
  F_iso <- pmin(pmax(F_iso, 0), 1)
  P_iso <- cumprobs_to_probs(F_iso, level_names)
  P_iso[P_iso < 0] <- 0
  P_iso / rowSums(P_iso)
}

# ==============================================================================
# Unregularized NPOM
# ==============================================================================
# fit_npom_lcum / predict_npom_lcum: the unpenalized version. 
# It fits one logistic regression for each question "is the class ≤ k?", 
# then combines the answers into class probabilities. 
# Because the K−1 fits are independent, the cumulative curves can cross.

# fit_npom_lcum <- function(X, y_fac) {
#   y_num <- as.integer(y_fac)
#   K <- nlevels(y_fac)
#   Km1 <- K - 1L
#   X_glm <- cbind(1, -X)
#   th <- numeric(Km1)
#   B <- matrix(0, Km1, ncol(X))
#   for (k in seq_len(Km1)) {
#     fk <- suppressWarnings(glm.fit(X_glm, as.numeric(y_num <= k), family = binomial()))
#     th[k]  <- fk$coefficients[1L]
#     B[k, ] <- fk$coefficients[-1L]
#   }
#   B[is.na(B)] <- 0                       # aliased columns (can happen in tiny classes)
#   list(
#     theta = th,
#     beta_mat = B,
#     levels = levels(y_fac),
#     edf = Km1 * (ncol(X) + 1L)
#   )
# }
# 
# predict_npom_lcum <- function(fit, newx, isotonic = TRUE) {
#   eta   <- sweep(-as.matrix(newx) %*% t(fit$beta_mat), 2L, fit$theta, "+")
#   F_raw <- plogis(eta)
#   if (isotonic)
#     isotonic_repair(F_raw, fit$levels)
#   else
#     cumprobs_to_probs(F_raw, fit$levels)
# }
# ==============================================================================
# Unregularized NPOM via VGAM (one set of coefficients per cut-point)
# ==============================================================================
# cumulative(parallel = FALSE, reverse = TRUE): eta_k = logit P(Y >= k+1)
# => P(Y <= k) = 1 - plogis(eta_k). Curves can cross -> negative class probs.
# Raw    : P(Y=k) = F_k - F_{k-1}  (may be negative; clipped later in metrics)
# Iso    : isotonic_repair() projects each row of F onto increasing sequences.

fit_npom_vglm <- function(train, maxit = 100) {
  warn <- character(0)
  fit <- withCallingHandlers(
    VGAM::vglm(
      y ~ .,
      family  = VGAM::cumulative(link = "logitlink", parallel = FALSE, reverse = TRUE),
      data    = train,
      control = VGAM::vglm.control(maxit = maxit)    # default 30 is too low for non-PO with many covariates
    ),
    warning = function(w) {
      warn <<- c(warn, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  list(fit = fit, warn = warn, maxit = maxit)
}
npom_ok <- function(res, coef_max = 50) {
  fit <- res$fit
  b   <- coef(fit)
  iter_ok <- tryCatch(fit@iter < res$maxit, error = function(e) TRUE)
  !anyNA(b) &&
    all(is.finite(b)) &&
    max(abs(b)) < coef_max &&                          # separation / blow-up
    iter_ok &&                                         # hit the iteration limit
    !any(grepl("converge", res$warn, ignore.case = TRUE))
}
predict_npom_vglm <- function(fit, newdata, lv, isotonic = TRUE) {
  eta <- as.matrix(VGAM::predictvglm(fit, newdata = newdata, type = "link"))
  if (anyNA(eta) || any(!is.finite(eta)))
    return(NULL)                                   # degenerate fit -> handled by caller
  F_raw <- 1 - plogis(eta)                         # P(Y <= k), n x (K-1)
  if (isotonic) isotonic_repair(F_raw, lv) else cumprobs_to_probs(F_raw, lv)
}

# ==============================================================================
# Penalized NPOM
# ==============================================================================

# build_telescoping_stack: internal plumbing. 
# It builds the one big stacked dataset that lets a single lasso fit all K−1 cut-points together.
build_telescoping_stack <- function(X_std, Km1) {
  n <- nrow(X_std)
  I_th <- kronecker(Diagonal(Km1), rep(1, n))
  X_v0 <- kronecker(rep(1, Km1), -X_std)
  if (Km1 == 1L)
    return(cbind(I_th, X_v0))
  L_inc <- Matrix(0, nrow = Km1, ncol = Km1 - 1L)
  for (k in 2:Km1)
    L_inc[k, 1:(k - 1L)] <- 1
  cbind(I_th, X_v0, kronecker(L_inc, -X_std))
}

#   "adjacent_diff" (F1-Adj): penalize jumps only; v_0 unpenalized  (shrinks NPOM -> POM)
#   "telescoping"   (F2-Tel): penalize v_0 AND jumps                (also drops covariates)

# fit_npom_lasso_path: fits the penalized NPOM over the whole λ grid. 
# Each cut-point's effect is written as a common baseline effect plus "jumps" between neighbouring cut-points, and the lasso shrinks the jumps to zero. 
# Zero jumps means proportional odds, so the model slides between NPOM and POM. 
# Variant F1 shrinks only the jumps, and F2 also shrinks the baseline, so it can drop covariates entirely. 
# It converts the coefficients back to the original scale.
fit_npom_lasso_path <- function(X,
                                y_fac,
                                reg_type = c("adjacent_diff", "telescoping"),
                                lam_grid = NULL,
                                nLambda = 30L,
                                lambdaMinRatio = 1e-3,
                                thresh = 1e-5,
                                maxit = 1e4) {
  reg_type <- match.arg(reg_type)
  X <- as.matrix(X)
  p <- ncol(X)
  y_levels <- levels(y_fac)
  K <- length(y_levels)
  Km1 <- K - 1L
  if (K < 3)
    stop("Penalized NPOM needs K >= 3.")
  y_num <- as.integer(y_fac)
  
  x_mean <- colMeans(X)
  x_sd   <- apply(X, 2L, sd)
  x_sd[!is.finite(x_sd) | x_sd == 0] <- 1
  X_std   <- scale(X, center = x_mean, scale = x_sd)
  X_stack <- build_telescoping_stack(X_std, Km1)
  z_stack <- as.numeric(unlist(lapply(seq_len(Km1), function(k)
    as.numeric(y_num <= k))))
  
  n_unpen <- if (reg_type == "adjacent_diff")
    Km1 + p
  else
    Km1
  pf      <- c(rep(0, n_unpen), rep(1, ncol(X_stack) - n_unpen))
  
  # lambda_max = smallest lambda that zeroes every penalized coefficient (KKT).
  # FIX: previously multiplied by mean(pf); with 0/1 penalty factors that is wrong.
  if (is.null(lam_grid)) {
    fit_0 <- suppressWarnings(glm.fit(as.matrix(X_stack[, seq_len(n_unpen), drop = FALSE]), z_stack, family = binomial()))
    g_pen <- as.vector(crossprod(X_stack[, -seq_len(n_unpen), drop = FALSE], z_stack - fit_0$fitted.values)) / length(z_stack)
    lmax <- max(abs(g_pen)) * mean(pf) 
    if (!is.finite(lmax) || lmax <= 0)
      lmax <- 0.05
    lam_grid <- exp(seq(log(lmax * 1.02), log(lmax * lambdaMinRatio), length.out = nLambda))
  }
  
  gfit <- glmnet(
    X_stack,
    z_stack,
    family = "binomial",
    alpha = 1,
    penalty.factor = pf,
    intercept = FALSE,
    standardize = FALSE,
    lambda = lam_grid,
    thresh = thresh,
    maxit = maxit
  )
  
  C_mat <- as.matrix(gfit$beta)
  n_lam <- ncol(C_mat)
  thresh_names <- paste0(y_levels[-K], "|", y_levels[-1L])
  feat_names   <- colnames(X)
  th_list <- vector("list", n_lam)
  b_list <- vector("list", n_lam)
  v0_list <- vector("list", n_lam)
  Vi_list <- vector("list", n_lam)
  edf     <- integer(n_lam)
  
  for (l in seq_len(n_lam)) {
    # back to the original covariate scale
    co   <- C_mat[, l]
    th_s <- co[seq_len(Km1)]
    v0_s <- co[(Km1 + 1L):(Km1 + p)]
    Vi_s <- matrix(co[-seq_len(Km1 + p)],
                   nrow = Km1 - 1L,
                   ncol = p,
                   byrow = TRUE)
    
    B_s <- matrix(0, Km1, p)
    B_s[1L, ] <- v0_s
    for (k in 2:Km1)
      B_s[k, ] <- B_s[k - 1L, ] + Vi_s[k - 1L, ]
    
    B_orig  <- sweep(B_s, 2L, x_sd, "/")
    th_orig <- th_s + as.vector(B_orig %*% x_mean)
    v0_orig <- v0_s / x_sd
    Vi_orig <- sweep(Vi_s, 2L, x_sd, "/")
    
    names(th_orig)    <- thresh_names
    names(v0_orig)    <- feat_names
    dimnames(B_orig)  <- list(thresh_names, feat_names)
    dimnames(Vi_orig) <- list(paste0("jump_", thresh_names[-1L]), feat_names)
    
    th_list[[l]] <- th_orig
    b_list[[l]]  <- B_orig
    v0_list[[l]] <- v0_orig
    Vi_list[[l]] <- Vi_orig
    edf[l] <- Km1 + sum(abs(v0_s) > 1e-10) + sum(abs(Vi_s) > 1e-10)
  }
  
  list(
    reg_type = reg_type,
    lambda = gfit$lambda,
    theta_list = th_list,
    beta_list = b_list,
    v0_list = v0_list,
    V_inc_list = Vi_list,
    edf = edf,
    levels = y_levels,
    K = K
  )
}

# predict_npom_lasso: for one chosen λ, turns the coefficients into class probabilities, 
# with or without the isotonic repair.
predict_npom_lasso <- function(path_fit, whichLambda, newx, isotonic = TRUE) {
  eta   <- sweep(-as.matrix(newx) %*% t(path_fit$beta_list[[whichLambda]]),
                 2L,
                 path_fit$theta_list[[whichLambda]],
                 "+")
  F_raw <- plogis(eta)
  if (isotonic)
    isotonic_repair(F_raw, path_fit$levels)
  else
    cumprobs_to_probs(F_raw, path_fit$levels)
}

# tune_npom_lasso: the NPOM counterpart of tune_onet. 
# It uses cross-validation to choose λ, returning the min and 1se choices.
tune_npom_lasso <- function(X,
                            y_fac,
                            folds,
                            reg_type = c("adjacent_diff", "telescoping"),
                            nLambda = 30L,
                            lambdaMinRatio = 1e-3) {
  reg_type <- match.arg(reg_type)
  full_fit <- fit_npom_lasso_path(
    X,
    y_fac,
    reg_type = reg_type,
    nLambda = nLambda,
    lambdaMinRatio = lambdaMinRatio
  )
  lam_grid <- full_fit$lambda
  nl <- length(lam_grid)
  nf <- length(folds)
  cv_nll <- matrix(NA_real_, nl, nf)
  
  for (f in seq_len(nf)) {
    te <- folds[[f]]
    tr <- setdiff(seq_len(nrow(X)), te)
    fp_f <- fit_npom_lasso_path(X[tr, , drop = FALSE], y_fac[tr], reg_type = reg_type, lam_grid = lam_grid)
    y_te <- as.integer(y_fac[te])
    for (l in seq_len(min(nl, length(fp_f$lambda)))) {
      P_c <- clip_probs(predict_npom_lasso(fp_f, l, X[te, , drop = FALSE], isotonic = TRUE))
      cv_nll[l, f] <- mean(-log(P_c[cbind(seq_along(y_te), y_te)]))
    }
  }
  
  sel <- pick_lambda(cv_nll, lengths(folds))
  c(sel, list(reg_type = reg_type, fit_full = full_fit, lam_grid = lam_grid,
              edf_min = full_fit$edf[sel$best_idx], edf_1se = full_fit$edf[sel$idx_1se],
              naive_nll_min = sel$pooled_nll[sel$best_idx],
              naive_nll_1se = sel$pooled_nll[sel$idx_1se]))
}

# extract_npom_preds: a convenience function returning four prediction sets (min or 1se, raw or repaired), 
# so the raw-vs-isotonic comparison comes from the same fit.
extract_npom_preds <- function(tn_res, X_eval) {
  list(
    min_raw  = predict_npom_lasso(tn_res$fit_full, tn_res$best_idx, X_eval, isotonic = FALSE),
    min_iso  = predict_npom_lasso(tn_res$fit_full, tn_res$best_idx, X_eval, isotonic = TRUE),
    p1se_raw = predict_npom_lasso(tn_res$fit_full, tn_res$idx_1se, X_eval, isotonic = FALSE),
    p1se_iso = predict_npom_lasso(tn_res$fit_full, tn_res$idx_1se, X_eval, isotonic = TRUE)
  )
}

# ==============================================================================
# 2. SIMULATION SETUP ----------------------------------------------------------
# ==============================================================================
# DATA-GENERATING PROCESS
# ordinal_data(): train/test data with an ordinal response y (1 < ... < K)
#
#   n_train, n_test  rows in train / test set
#   K                number of ordered categories
#   p0               class balance: vector of K probabilities or
#                    "equi" | "middle" | "extreme" | "skewed"
#   p, p_noise       number of true covariates (V1..Vp) / irrelevant ones (N1..)
#   beta             relative weights of the p covariates (rescaled internally)
#   signal           latent R2 in (0,1): var(eta) / (var(eta) + pi^2/3)
#   relationship     "linear" | "quadratic" | "interaction" | "smooth"
#   rel_strength     share of the signal variance that is non-linear
#   np_strength      violation of proportional odds: 0 = none; a_k spans 1 +/- np/2
#   thresholds       NULL (calibrate) or a previous result's $thresholds
# Model:  P(Y <= k | x) = plogis(theta_k - a_k * eta(x))   (a_k = 1  <=>  PO)

# ordinal_data() (the data generator). 
# It creates a fake dataset where you know the truth. 
# It draws covariates, combines them into one latent score (η), 
# and converts that score into class probabilities through cumulative logits 
# with cut-points chosen so the classes appear in the proportions asked for. 
# Then it samples a class for each row. 
# Along the way it records the true probabilities, which is what makes the Oracle possible. 

# The scenario settings are the knobs:
# - signal controls how predictable y is.
# - relationship and rel_strength control how non-linear the effect is.
# - np_strength breaks proportional odds by letting the effect of η differ across cut-points.
# - p0 controls class balance.
# - p_noise adds useless covariates.
# - K sets the number of classes.

# When np_strength is on, the cumulative curves of some rows would cross, 
# so the function repairs them in the true probabilities and records how many rows 
# were affected (prop_crossing).

ordinal_data <- function(n_train = 1000,
                         n_test = 1000,
                         K = 5,
                         p = 2,
                         p_noise = 0,
                         beta = rep(1, p),
                         relationship = c("linear", "quadratic", "interaction", "smooth"),
                         rel_strength = 0.5,
                         signal = 0.3,
                         p0 = "equi",
                         np_strength = 0,
                         thresholds = NULL,
                         n_ref = 1e5) {
  relationship <- match.arg(relationship)
  if (K < 2)
    stop("K must be >= 2.")
  if (length(beta) != p ||
      all(beta == 0))
    stop("beta needs length p and one non-zero entry.")
  if (relationship == "interaction" &&
      p < 2)
    stop("Interaction requires p >= 2.")
  if (np_strength > 0 &&
      K < 3)
    stop("Non-proportional odds needs K >= 3.")
  if (signal <= 0 ||
      signal >= 1)
    stop("signal (latent R2) must be in (0, 1).")
  if (rel_strength < 0 ||
      rel_strength > 1)
    stop("rel_strength must be in [0, 1].")
  
  # class balance
  if (is.character(p0)) {
    type <- match.arg(p0, c("equi", "middle", "extreme", "skewed"))
    m  <- dnorm(seq(-1.5, 1.5, length.out = K))
    w0 <- switch(
      type,
      equi = rep(1, K),
      middle = m,
      extreme = max(m) + min(m) - m,
      skewed = 0.7^(seq_len(K) - 1)
    )
    p0 <- w0 / sum(w0)
  }
  if (length(p0) != K || any(p0 <= 0) || abs(sum(p0) - 1) > 1e-8)
    stop("p0 must contain K positive probabilities summing to 1.")
  
  # linear predictor with controlled variance (fixed signal-to-noise ratio)
  w <- if (relationship == "linear")
    0
  else
    rel_strength
  V <- signal / (1 - signal) * pi^2 / 3
  beta_true <- sqrt(V * (1 - w)) * beta / sqrt(sum(beta^2))
  
  if (relationship == "smooth") {
    # tanh with its linear part removed
    tc <- integrate(function(z)
      z * tanh(2 * z) * dnorm(z), -Inf, Inf)$value
    tv <- integrate(function(z)
      tanh(2 * z)^2 * dnorm(z), -Inf, Inf)$value - tc^2
  }
  nl <- function(Xs)
    switch(
      relationship,
      # mean 0, var 1, uncorrelated with X
      linear      = 0,
      quadratic   = (Xs[, 1]^2 - 1) / sqrt(2),
      interaction = Xs[, 1] * Xs[, 2],
      smooth      = (tanh(2 * Xs[, 1]) - tc * Xs[, 1]) / sqrt(tv)
    )
  eta_fun <- function(Xs)
    as.vector(Xs %*% beta_true) + sqrt(V * w) * nl(Xs)
  
  # proportional vs non-proportional odds
  a <- 1 + np_strength * seq(-0.5, 0.5, length.out = K - 1)
  
  # thresholds calibrated on the target marginal class probabilities
  if (is.null(thresholds)) {
    eta_ref <- eta_fun(matrix(rnorm(n_ref * p), n_ref, p))
    target  <- cumsum(p0)[-K]
    thresholds <- vapply(seq_len(K - 1), function(k)
      uniroot(
        function(th)
          mean(plogis(th - a[k] * eta_ref)) - target[k],
        interval = c(-50, 50),
        tol = 1e-8
      )$root, numeric(1))
  }
  
  # Thresholds and calibration. 
  # The cut-points depend on the covariate distribution, 
  # so they are found once per scenario by solving for the values 
  # that reproduce the target class proportions on a large reference sample. 
  # They are stored in the scenario so every replicate uses the same ones. 
  # That is why the calibration loop runs once at the start.
  
  draw <- function(n) {
    Xs <- matrix(rnorm(n * p), n, p, dimnames = list(NULL, paste0("V", seq_len(p))))
    X  <- Xs
    if (p_noise > 0)
      X <- cbind(Xs, matrix(rnorm(n * p_noise), n, p_noise, dimnames = list(NULL, paste0(
        "N", seq_len(p_noise)
      ))))
    eta <- eta_fun(Xs)
    cum <- plogis(matrix(thresholds, n, K - 1, byrow = TRUE) - outer(eta, a))
    
    crossing <- rep(FALSE, n)            # non-PO cumulative curves may cross
    if (np_strength > 0) {
      crossing <- rowSums(cum[, -1, drop = FALSE] < cum[, -(K - 1), drop = FALSE]) > 0
      for (j in 2:(K - 1))
        cum[, j] <- pmax(cum[, j], cum[, j - 1])
    }
    y <- 1L + rowSums(runif(n) > cum)    # inverse-CDF sampling
    
    d <- as.data.frame(X)
    d$y <- factor(y, levels = seq_len(K), ordered = TRUE)
    probs <- cbind(cum, 1) - cbind(0, cum)
    colnames(probs) <- seq_len(K)
    attr(d, "eta")           <- eta
    attr(d, "true_probs")    <- probs
    attr(d, "prop_crossing") <- mean(crossing)
    d
  }
  
  list(
    train = draw(n_train),
    test = if (n_test > 0)
      draw(n_test)
    else
      NULL,
    thresholds = thresholds,
    beta_true = beta_true,
    a = a,
    p0 = p0,
    signal = signal,
    V = V
  )
}
n_test <- 1000
# scenarios: a list of settings (base plus the one thing each scenario changes). 
base <- list(
  n_train = 600,
  n_test = n_test,
  K = 5,
  p = 4,
  p_noise = 0,
  beta = c(1, 0.7, 0.5, 0.3),
  p0 = "equi",
  signal = 0.3,
  relationship = "linear",
  rel_strength = 0.5,
  np_strength = 0
)

scenarios <- list(
  baseline      = base,
  # 1. class balance
  p0_middle     = modifyList(base, list(p0 = "middle")),
  p0_extreme    = modifyList(base, list(p0 = "extreme")),
  p0_skewed     = modifyList(base, list(p0 = "skewed")),
  # 2. strength of the effects
  signal_weak   = modifyList(base, list(signal = 0.1)),
  signal_strong = modifyList(base, list(signal = 0.5)),
  # 3. type of relationship 
  rel_quadratic = modifyList(base, list(relationship = "quadratic")),
  rel_smooth    = modifyList(base, list(relationship = "smooth")),
  # 4. irrelevant covariates
  noise_10      = modifyList(base, list(p_noise = 10)),
  # 5. proportional vs non-proportional odds
  nonPO_half    = modifyList(base, list(np_strength = 0.5)),
  nonPO_full    = modifyList(base, list(np_strength = 1))
  
)

# deterministic: the seed fixes the calibration
set.seed(611)
for (nm in names(scenarios)) {
  scenarios[[nm]]$thresholds <- do.call(ordinal_data, modifyList(scenarios[[nm]], list(n_train = 10, n_test = 0)))$thresholds
}

# Model wrappers (m_multinom, m_pom, m_gam, g_onet, g_npom_std, g_npom_lasso). 
# Each wrapper takes a training set and a test set and returns predicted class probabilities. 
# The g_ones return several sets at once (min and 1se, raw and repaired), which is cheaper than refitting.
# Every model, including the ones from ordinal_core, has the same input and output, 
# so the runner can loop over them without knowing what is inside. 
# xs_of and mat_of just pick out the covariates and turn them into a matrix.

xs_of  <- function(d)
  setdiff(names(d), "y")
mat_of <- function(d)
  as.matrix(d[, xs_of(d), drop = FALSE])

m_multinom <- function(train, test) {
  tr <- train
  tr$y <- factor(tr$y, ordered = FALSE)
  fit <- nnet::multinom(
    y ~ .,
    data = tr,
    maxit = 1000,
    MaxNWts = 5000,
    trace = FALSE
  )
  predict(fit, newdata = test, type = "probs")
}

m_pom <- function(train, test) {
  fit <- MASS::polr(y ~ ., data = train, method = "logistic", Hess = FALSE)
  predict(fit, newdata = test, type = "probs")
}

m_gam <- function(train, test, k = 5) {
  tr <- train
  tr$y_int <- as.integer(tr$y)
  te <- test
  te$y_int <- as.integer(test$y)
  xs <- xs_of(train)
  sm <- grep("^V", xs, value = TRUE)
  f  <- as.formula(paste("y_int ~", paste(c(
    sprintf("s(%s, k = %d)", sm, k), setdiff(xs, sm)
  ), collapse = " + ")))
  fit <- mgcv::gam(
    f,
    family = mgcv::ocat(R = nlevels(train$y)),
    data = tr,
    method = "REML"
  )
  predict(fit, newdata = te, type = "response")
}

g_onet <- function(alpha, tag) function(train, test) {
  tn   <- tune_onet(mat_of(train), train$y, make_folds(train$y, 5)$fold_list, alpha)
  pred <- function(idx) predict(tn$fit_full, newx = mat_of(test), whichLambda = idx, type = "response")
  setNames(list(pred(tn$best_idx), pred(tn$idx_1se)), paste0(tag, c("_min", "_1se")))
}

# g_npom_std <- function(train, test) {
#   fit <- fit_npom_lcum(mat_of(train), train$y)
#   Xte <- mat_of(test)
#   list(
#     NPOM_raw = predict_npom_lcum(fit, Xte, isotonic = FALSE),
#     NPOM_iso = predict_npom_lcum(fit, Xte, isotonic = TRUE)
#   )

g_npom_std <- function(train, test) {
  lv   <- levels(train$y)
  na_P <- matrix(NA_real_, nrow(test), length(lv))
  fail <- list(NPOM_raw = na_P, NPOM_iso = na_P)
  
  res <- tryCatch(fit_npom_vglm(train), error = function(e) NULL)
  if (is.null(res) || !npom_ok(res))
    return(fail)
  
  P_raw <- tryCatch(predict_npom_vglm(res$fit, test, lv, isotonic = FALSE), error = function(e) NULL)
  P_iso <- tryCatch(predict_npom_vglm(res$fit, test, lv, isotonic = TRUE),  error = function(e) NULL)
  if (is.null(P_raw) || is.null(P_iso))
    return(fail)
  
  list(NPOM_raw = P_raw, NPOM_iso = P_iso)
}


g_npom_lasso <- function(type, tag)
  function(train, test) {
    tn <- tune_npom_lasso(mat_of(train),
                          train$y,
                          make_folds(train$y, 5)$fold_list,
                          reg_type = type)
    pr <- extract_npom_preds(tn, mat_of(test))      # min_raw, min_iso, p1se_raw, p1se_iso
    setNames(pr, paste0(tag, c(
      "_min_raw", "_min_iso", "_1se_raw", "_1se_iso"
    )))
  }

# models: the list of competitor models.
models <- list(
  Multinom = m_multinom,
  POM      = m_pom,
  GAM      = m_gam,
  Lasso    = g_onet(1, "Lasso"),
  # ENet     = g_onet(0.5, "ENet"),
  # Ridge    = g_onet(0, "Ridge"),
  NPOM     = g_npom_std
  #F1       = g_npom_lasso("adjacent_diff", "F1"),
  #F2       = g_npom_lasso("telescoping", "F2")
)

# one_row() scores one model's predictions on the training and test parts 
# and returns one table row. 
# If the model failed, it returns a row of NAs instead of nothing, 
# so failures stay visible in the results.
one_row <- function(nm, P_tr, P_te, y_tr, y_te, sec = NA_real_) {
  ok  <- is.matrix(P_te) && !anyNA(P_te)
  met <- if (ok) metrics_from_probs(P_te, y_te) else c(MZE = NA, MAE = NA, NLL = NA, RPS = NA)
  data.frame(Model = nm, t(met),
             NLL_train = if (ok) metrics_from_probs(P_tr, y_tr)[["NLL"]] else NA_real_,
             Neg_probs = if (ok) sum(P_te < -1e-6) else NA_real_,
             Sec = sec)
}

# run_one. One cell of the study. 
# It sets the cell's seed, draws a training and a test set, 
# adds the Oracle row (true probabilities), 
# fits each model on the training data, 
# predicts on train and test together, 
# scores everything, and records the time each model took. 
# It is the only function the run loop calls.

run_one <- function(g) {
  # g: one-row data.frame from `grid`
  o  <- do.call(ordinal_data, modifyList(scenarios[[g$scenario]], list(
    n_train = g$n_train, n_test = n_test
  )))
  tr <- o$train
  te <- o$test
  both <- rbind(tr, te)
  itr <- seq_len(nrow(tr))
  
  out <- list(Oracle = one_row(
    "Oracle",
    attr(tr, "true_probs"),
    attr(te, "true_probs"),
    tr$y,
    te$y
  ))
  for (gn in names(models)) {
    t0  <- proc.time()[["elapsed"]]
    res <- tryCatch(
      suppressWarnings(models[[gn]](tr, both)),
      error = function(e) {
        message("Model ", gn, " failed: ", conditionMessage(e))
        NULL
      }
    )
    sec <- proc.time()[["elapsed"]] - t0
    if (is.null(res)) {
      out[[gn]] <- one_row(gn, NULL, NULL, tr$y, te$y, sec)
      next
    }
    if (is.matrix(res))
      res <- setNames(list(res), gn)
    for (nm in names(res))
      out[[nm]] <- one_row(nm, res[[nm]][itr, , drop = FALSE], res[[nm]][-itr, , drop = FALSE], tr$y, te$y, sec)
  }
  cbind(
    g,
    do.call(rbind, out),
    prop_crossing = attr(tr, "prop_crossing"),
    row.names = NULL
  )
}

# SANITY CHECKKK
o <- do.call(ordinal_data, scenarios$baseline)
round(rbind(target = o$p0,
            train  = prop.table(table(o$train$y)),
            test   = prop.table(table(o$test$y))), 3)       # proportions should match the target
eta <- attr(o$test, "eta"); var(eta) / (var(eta) + pi^2/3)  # should be close to 0.30

o2 <- do.call(ordinal_data, scenarios$nonPO_full)

# ==============================================================================
# 3. SIMULATION RUNS
# ==============================================================================
R        <- 500                                    # replicates per cell
main_n   <- 600
sweep_sc <- intersect(c("baseline", "noise_10", "nonPO_full"), names(scenarios))

# Grid: one row per cell (scenario x training size x replicate).
# First block: every scenario at n = 600. Second block: key scenarios at n = 200 and 2000.
grid <- rbind(
  expand.grid(scenario = names(scenarios), n_train = main_n,
              rep = seq_len(R), stringsAsFactors = FALSE),
  expand.grid(scenario = sweep_sc, n_train = c(200, 2000),
              rep = seq_len(R), stringsAsFactors = FALSE)
)
cat("cells to run:", nrow(grid), "\n")

# --- Smoke test: ONE cell. Check the table and the time BEFORE the full run. ---
# Checks: Oracle has the lowest NLL; POM close to it; no NA rows.
i0 <- which(grid$scenario == "baseline" & grid$n_train == main_n)[1]
tm <- system.time(test_out <- run_one(grid[i0, ]))
print(test_out[, c("Model", "NLL", "RPS", "MZE", "Neg_probs", "Sec")], digits = 3, row.names = FALSE)
cat("one baseline cell took", round(tm[["elapsed"]]), "seconds\n")

# --- Full run (only after the smoke test looks right) ---
set.seed(611)                                   # set right before the loop, so it is reproducible
results <- vector("list", nrow(grid))
for (i in seq_len(nrow(grid))) {
  g <- grid[i, ]
  cat(sprintf("[%d/%d] %s | n=%d | rep=%d\n", i, nrow(grid), g$scenario, g$n_train, g$rep))
  results[[i]] <- run_one(g)
}
sim <- do.call(rbind, results)
write.csv(sim, "sim_results.csv", row.names = FALSE)

# ==============================================================================
# 4. COLLECT RESULTS
# ==============================================================================
# sim <- read.csv("sim_results.csv")
# 
# orc <- sim[sim$Model == "Oracle", c("scenario", "n_train", "rep", "NLL")]
# names(orc)[4] <- "NLL_oracle"
# sim <- merge(sim, orc, by = c("scenario", "n_train", "rep"))
# sim$NLL_gap <- sim$NLL - sim$NLL_oracle   # expected excess log-loss vs the truth
# sim <- sim[sim$Model != "Oracle", ]
# 
# cat("rows:", nrow(sim), "| failed fits:", sum(is.na(sim$NLL)), "\n")
# print(table(sim$Model[is.na(sim$NLL)]))           # which models fail
# 
# print(round(with(sim[sim$n_train == main_n, ],
#                  tapply(NLL_gap, list(Model, scenario), mean, na.rm = TRUE)), 3))

sim <- read.csv("sim_results.csv")

# metrics <- c("MZE", "MAE", "NLL", "RPS")
# grp      <- c("scenario", "n_train", "Model")
# 
# metric_means <- aggregate(sim[, metrics], sim[, grp], mean)
# write.csv(metric_means, "metrics_results.csv", row.names=F)
# # metric_means[metric_means$scenario == "noise_10" & metric_means$n_train==2000, ]
# 
# baseline_res200 <- metric_means[metric_means$scenario == "baseline" & metric_means$n_train==200, ]
# baseline_res600 <- metric_means[metric_means$scenario == "baseline" & metric_means$n_train==600, ]
# baseline_res2000 <- metric_means[metric_means$scenario == "baseline" & metric_means$n_train==2000, ]
# 
# p0_middle_res <- metric_means[metric_means$scenario == "p0_middle" , ]
# p0_extreme_res <- metric_means[metric_means$scenario == "p0_extreme" , ]
# 
# signal_weak_res<- metric_means[metric_means$scenario == "signal_weak" , ]
# signal_strong_res<- metric_means[metric_means$scenario == "signal_strong" , ]
# 
# rel_quadratic_res<- metric_means[metric_means$scenario == "rel_quadratic" , ]
# rel_smooth_res<- metric_means[metric_means$scenario == "rel_smooth" , ]
# 
# noise_10_res200<- metric_means[metric_means$scenario == "noise_10" & metric_means$n_train==200, ]
# noise_10_res600<- metric_means[metric_means$scenario == "noise_10" & metric_means$n_train==600, ]
# noise_10_res2000<- metric_means[metric_means$scenario == "noise_10" & metric_means$n_train==2000, ]
# 
# nonPO_half_res<- metric_means[metric_means$scenario == "nonPO_half", ]
# 
# nonPO_full_res200<- metric_means[metric_means$scenario == "nonPO_full" & metric_means$n_train==200, ]
# nonPO_full_res600<- metric_means[metric_means$scenario == "nonPO_full" & metric_means$n_train==600, ]
# nonPO_full_res2000<- metric_means[metric_means$scenario == "nonPO_full" & metric_means$n_train==2000, ]
# 
# normalize_oracle <- function(df, metrics) {
#   oracle <- as.numeric(df[df$Model == "Oracle", metrics])
#   
#   df[, metrics] <- sweep(
#     df[, metrics],
#     2,
#     oracle,
#     FUN = function(x, y) (x - y) / y
#   )
#   
#   return(df)
# }
# 
# res_list <- mget(c(
#   "baseline_res200", "baseline_res600", "baseline_res2000",
#   "p0_middle_res", "p0_extreme_res",
#   "signal_weak_res", "signal_strong_res",
#   "rel_quadratic_res", "rel_smooth_res",
#   "noise_10_res200", "noise_10_res600", "noise_10_res2000",
#   "nonPO_half_res",
#   "nonPO_half_res200", "nonPO_half_res600", "nonPO_half_res2000"
# ))
# 
# res_list <- lapply(res_list, normalize_oracle, metrics = metrics)
# for (nm in names(res)) {
#   View(res[[nm]], title = nm)
# }

# =====================================================================
# analysis_sim_final.R
# Metrics (as in the report): RPS, MZE, MAE  (lower = better for all three)
# Main result : average of each metric over the replicates, per scenario x n x model
# Secondary   : (a) paired difference vs POM with 95% CI, (b) agreement of the rankings
# =====================================================================
library(ggplot2)

sim  <- read.csv("sim_results.csv")
prim <- c("RPS", "MZE", "MAE")
key  <- c("scenario", "n_train", "rep")
grp  <- c("scenario", "n_train", "Model")

# ------------------------------------------------------------------------------
# 1. GAP TO THE ORACLE, PER REPLICATE (model minus Oracle on the same data)
# ------------------------------------------------------------------------------
orc <- sim[sim$Model == "Oracle", c(key, prim)]
names(orc)[4:6] <- paste0(prim, "_orc")
d <- merge(sim[sim$Model != "Oracle", c(key, "Model", prim)], orc, by = key)
for (m in prim) d[[paste0(m, "_gap")]] <- d[[m]] - d[[paste0(m, "_orc")]]

cat("failed fits per model:\n"); print(table(d$Model[is.na(d$RPS)]))

# ---------------------------------------------------------------------
# 2. MAIN TABLE: average over replicates (+ Monte Carlo SE)
# ---------------------------------------------------------------------
summ <- function(df, cols, by) {
  m <- aggregate(df[, cols], df[, by], function(x) mean(x, na.rm = TRUE))
  s <- aggregate(df[, cols], df[, by], function(x) sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))))
  names(s)[-seq_along(by)] <- paste0(cols, "_se")
  merge(m, s, by = by)
}
raw  <- aggregate(sim[, prim], sim[, grp], function(x) mean(x, na.rm = TRUE))  # includes Oracle row
main <- summ(d, paste0(prim, "_gap"), grp)                                      # gap to the Oracle
write.csv(raw,  "sim_means_raw.csv",  row.names = FALSE)
write.csv(main, "sim_means_gap.csv",  row.names = FALSE)

# ---------------------------------------------------------------------
# 3. RESEARCH QUESTIONS: scenarios / sample sizes / models to discuss
#    (decided in advance; the full table stays in the supplement)
# ---------------------------------------------------------------------
plan <- list(
  Q1_ordering  = list(scen = "baseline", 
                      n = c(200, 600, 2000),
                      mods = c("POM", "Multinom")),
  Q2_balance   = list(scen = c("baseline", "p0_middle", "p0_extreme", "p0_skewed"), 
                      n = 600,
                      mods = c("POM", "Multinom")),
  Q3_signal    = list(scen = c("signal_weak", "baseline", "signal_strong"), 
                      n = 600,
                      mods = c("POM", "Multinom", "Lasso_min")),
  Q4_nonlinear = list(scen = c("baseline", "rel_quadratic", "rel_smooth"), 
                      n = 600,
                      mods = c( "POM","Multinomial","GAM")),
  Q5_noise     = list(scen = c("baseline", "noise_10"), 
                      n = c(200, 600, 2000),
                      mods = c("POM", "Multinom", "Lasso_min", "Lasso_1se")),
  Q6_nonPO     = list(scen = c("baseline","nonPO_half", "nonPO_full"), 
                      n = c(200, 600, 2000),
                      mods = c("POM", "Multinom","NPOM_raw","NPOM_iso"))
)

# MAIN TABLES FOR COMPARISONS --------------------------------------------------
raw <- summ(sim, prim, grp)        # mean and _se of RPS, MZE, MAE per scenario x n x Model (Oracle included)

pick_raw <- function(tab, q) {
  t <- tab[tab$scenario %in% q$scen & tab$n_train %in% q$n &
             tab$Model %in% c(q$mods, "Oracle"), ]
  t[order(t$scenario, t$n_train, t$RPS), ]       # best first: the Oracle sits at the top of each block
}

dir.create("tables", showWarnings = FALSE)
for (nm in names(plan)) {
  tab <- pick_raw(raw, plan[[nm]])
  cat("\n=====", nm, "=====  (raw averages; Oracle = best possible)\n")
  print(tab, digits = 3, row.names = FALSE)
  write.csv(tab, file.path("tables", paste0(nm, "_raw.csv")), row.names = FALSE)
}

# ------------------------------------------------------------------------------
# Q6: NA PROPORTION OF EACH MODEL + COMPARISON ON MATCHED REPLICATES
# ------------------------------------------------------------------------------
sim$isNA <- is.na(sim$RPS)                                   # failed fit = NA in every metric
na_tab <- aggregate(isNA ~ scenario + n_train + Model, data = sim, FUN = mean)
names(na_tab)[4] <- "NA_prop"

# (a) metrics together with the NA proportion
q6 <- merge(pick_raw(raw, plan$Q6_nonPO), na_tab,
            by = c("scenario", "n_train", "Model"), all.x = TRUE)
q6$n_valid <- round((1 - q6$NA_prop) * max(sim$rep))
q6 <- q6[order(q6$scenario, q6$n_train, q6$RPS), ]
print(q6, digits = 3, row.names = FALSE)
write.csv(q6, "tables/Q6_nonPO_raw_with_NA.csv", row.names = FALSE)

# (b) same comparison, restricted to the replicates where NPOM fitted
ok    <- sim[sim$Model == "NPOM_raw" & !sim$isNA, key]
sim_m <- merge(sim, ok, by = key)

matched <- aggregate(sim_m[, prim], sim_m[, grp], mean)
q <- plan$Q6_nonPO
q6_matched <- matched[matched$scenario %in% q$scen & matched$n_train %in% q$n &
                        matched$Model %in% c(q$mods, "Oracle"), ]
q6_matched <- q6_matched[order(q6_matched$scenario, q6_matched$n_train, q6_matched$RPS), ]
print(q6_matched, digits = 3, row.names = FALSE)
write.csv(q6_matched, "tables/Q6_nonPO_matched.csv", row.names = FALSE)

################################################################################

# GAP FROM THE ORACLE TABLES ---------------------------------------------------
pick <- function(tab, q) {
  t <- tab[tab$scenario %in% q$scen & tab$n_train %in% q$n & tab$Model %in% q$mods, ]
  t[order(t$scenario, t$n_train, t$RPS_gap), ]
}
for (nm in names(plan)) {
  t_gap <- pick(main, plan[[nm]])
  cat("\n=====", nm, "=====  (gap to the Oracle: 0 = best possible)\n")
  print(t_gap, digits = 3, row.names = FALSE)
  write.csv(t_gap, file.path("tables", paste0(nm, "_gap.csv")), row.names = FALSE)
}


# ---------------------------------------------------------------------
# 4. SECONDARY CHECK (a): paired difference vs POM with 95% CI
#    negative = better than POM; a CI that excludes 0 = the difference is real
# ---------------------------------------------------------------------
paired <- function(q, ref = "POM") {
  dd <- d[d$scenario %in% q$scen & d$n_train %in% q$n & d$Model %in% q$mods, ]
  rf <- dd[dd$Model == ref, c(key, paste0(prim, "_gap"))]
  names(rf)[4:6] <- paste0(prim, "_ref")
  dd <- merge(dd[dd$Model != ref, ], rf, by = key)
  out <- do.call(rbind, lapply(split(dd, list(dd$scenario, dd$n_train, dd$Model), drop = TRUE),
                               function(x) {
                                 row <- data.frame(scenario = x$scenario[1], n_train = x$n_train[1], Model = x$Model[1],
                                                   stringsAsFactors = FALSE)
                                 for (m in prim) {
                                   dg <- x[[paste0(m, "_gap")]] - x[[paste0(m, "_ref")]]
                                   dg <- dg[!is.na(dg)]; se <- sd(dg) / sqrt(length(dg))
                                   row[[paste0(m, "_diff")]] <- mean(dg)
                                   row[[paste0(m, "_lo")]]   <- mean(dg) - 1.96 * se
                                   row[[paste0(m, "_hi")]]   <- mean(dg) + 1.96 * se
                                 }
                                 row
                               }))
  rownames(out) <- NULL
  out[order(out$scenario, out$n_train), ]
}
for (nm in names(plan)) {
  t_pair <- paired(plan[[nm]])
  cat("\n=====", nm, "=====  (paired difference vs POM)\n")
  print(t_pair, digits = 3, row.names = FALSE)
  write.csv(t_pair, file.path("tables", paste0(nm, "_paired.csv")), row.names = FALSE)
}

# ---------------------------------------------------------------------
# 5. SECONDARY CHECK (b): do the three metrics rank the models the same way?
# ---------------------------------------------------------------------
agree <- function(q) {
  t <- pick(main, q)
  for (m in prim)
    t[[paste0(m, "_rank")]] <- ave(t[[paste0(m, "_gap")]], t$scenario, t$n_train, FUN = rank)
  t$same_ranking <- with(t, RPS_rank == MZE_rank & RPS_rank == MAE_rank)
  t[, c("scenario", "n_train", "Model", "RPS_rank", "MZE_rank", "MAE_rank", "same_ranking")]
}
for (nm in names(plan)) {
  t_agree <- agree(plan[[nm]])
  cat("\n=====", nm, "=====  (ranks: 1 = best)\n")
  print(t_agree, row.names = FALSE)
  write.csv(t_agree, file.path("tables", paste0(nm, "_agreement.csv")), row.names = FALSE)
}

# # ---------------------------------------------------------------------
# # 6. FIGURES
# # ---------------------------------------------------------------------
# stack <- function(df, suffix = "_gap") do.call(rbind, lapply(prim, function(m)
#   data.frame(df[, c("scenario", "n_train", "Model")], metric = m,
#              value = df[[paste0(m, suffix)]],
#              se    = df[[paste0(m, "_se")]])))
# sw_raw <- raw[raw$scenario %in% c("baseline", "noise_10", "nonPO_full") &
#                 raw$Model %in% c(sw_mods, "Oracle"), ]
# 
# fig_n <- ggplot(stack(sw_raw, suffix = ""), aes(n_train, value, colour = Model, linetype = Model == "Oracle")) +
#   geom_line() + geom_point() +
#   geom_errorbar(aes(ymin = value - 1.96 * se, ymax = value + 1.96 * se), width = 0) +
#   scale_x_log10(breaks = c(200, 600, 2000)) +
#   scale_linetype_manual(values = c("solid", "dashed"), guide = "none") +
#   facet_grid(metric ~ scenario, scales = "free_y") +
#   labs(x = "Training size (log scale)", y = "Average metric") +
#   theme_minimal(base_size = 11)
# ggsave("fig_raw_vs_n.png", fig_n, width = 9, height = 6.5, dpi = 200)
# 
# rb <- main[main$n_train == 600 & main$Model %in% c("POM", "Multinom", "Lasso_min", "GAM") &
#              main$scenario %in% c("baseline", "rel_quadratic", "rel_smooth", "p0_middle",
#                                   "p0_extreme", "p0_skewed", "signal_weak", "signal_strong"), ]
# fig_600 <- ggplot(stack(rb), aes(Model, gap, fill = Model)) +
#   geom_col() +
#   geom_errorbar(aes(ymin = gap - 1.96 * se, ymax = gap + 1.96 * se), width = 0.2) +
#   facet_grid(metric ~ scenario, scales = "free_y") +
#   labs(x = NULL, y = "Gap to the Oracle") +
#   theme_minimal(base_size = 10) +
#   theme(legend.position = "bottom", axis.text.x = element_blank())
# ggsave("fig_gap_n600.png", fig_600, width = 12, height = 6.5, dpi = 200)


