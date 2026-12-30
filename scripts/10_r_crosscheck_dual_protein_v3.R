#!/usr/bin/env Rscript
# Step 5: Independent R cross-check for dual-protein Act 1 & Act 2 (SAP v3.1)
suppressPackageStartupMessages({
  library(pROC)
})

root <- "/Users/yuantao1998/Desktop/project_ing/edu2/MR_reanalysis_2026"
out_dir <- file.path(root, "05_实验与分析结果/临床基线与分诊_v3")
df <- read.delim(file.path(out_dir, "clinical_elisa_merged_v3.tsv"), check.names = FALSE, na.strings = "NA")
py_tri <- read.delim(file.path(out_dir, "act1_dual_protein_triaxis_v3.tsv"), check.names = FALSE, na.strings = "NA")
py_ct <- read.delim(file.path(out_dir, "act2_dual_closed_testing_v3.tsv"), check.names = FALSE, na.strings = "NA")

rows <- list()
add_chk <- function(name, metric, r_val, py_val, tol = 1e-5) {
  d <- abs(r_val - py_val)
  rows[[length(rows) + 1]] <<- data.frame(
    check_name = name, metric = metric, r_value = round(r_val, 8),
    py_value = round(py_val, 8), abs_diff = signif(d, 4), pass = d <= tol,
    stringsAsFactors = FALSE
  )
}

# 1. Exact manual HC3 covariance check on Act 1 (MH_Full & MH_PRO, CAP axis, unadjusted for day)
hc3_ols <- function(fit) {
  X <- model.matrix(fit)
  e <- residuals(fit)
  h <- hatvalues(fit)
  bread <- solve(crossprod(X))
  meat <- crossprod(X, X * ((e / (1 - h))^2))
  V <- bread %*% meat %*% bread
  sqrt(diag(V))
}

for (pop in c("MH_Full", "MH_PRO")) {
  sub <- if (pop == "MH_Full") df[df$center == "MH", ] else df[df$cohort_group == "MH_PRO", ]
  for (prot in c("log2_MASP1", "log2_NCAN")) {
    d <- sub[complete.cases(sub[, c(prot, "ln_lsm", "cap", "BMI", "age", "sex", "t2dm")]), ]
    z <- function(x) (x - mean(x)) / sqrt(mean((x - mean(x))^2))
    d$y_z <- z(d[[prot]])
    d$ln_lsm_z <- z(d$ln_lsm)
    d$cap_z <- z(d$cap)
    d$BMI_z <- z(d$BMI)
    d$age_z <- z(d$age)
    fit <- lm(y_z ~ ln_lsm_z + cap_z + BMI_z + age_z + sex + t2dm, data = d)
    se3 <- hc3_ols(fit)
    for (ax_pair in list(c("ln_lsm_z", "ln_lsm"), c("cap_z", "cap"), c("BMI_z", "BMI"))) {
      r_term <- ax_pair[1]
      py_term <- ax_pair[2]
      pr <- py_tri[py_tri$population == pop & py_tri$fat_axis == "cap" & py_tri$batch_adj == "False" & py_tri$protein == prot & py_tri$axis == py_term, ]
      add_chk(paste(pop, prot, py_term, sep = "|"), "beta", coef(fit)[[r_term]], pr$beta, 1e-5)
      add_chk(paste(pop, prot, py_term, sep = "|"), "se_HC3", se3[[r_term]], pr$se_HC3, 1e-4)
    }
  }
}

# 2. Complete-case nested LRTs in MH_PRO
mh <- df[df$cohort_group == "MH_PRO", ]
m_cc <- mh[complete.cases(mh[, c("age", "sex", "BMI", "t2dm", "ln_fib4", "log2_MASP1", "log2_NCAN", "lsm_ge8")]), ]
f_m1 <- glm(lsm_ge8 ~ age + sex + BMI + t2dm + ln_fib4, data = m_cc, family = binomial())
f_m2 <- glm(lsm_ge8 ~ age + sex + BMI + t2dm + ln_fib4 + log2_MASP1 + log2_NCAN, data = m_cc, family = binomial())
f_m1m <- glm(lsm_ge8 ~ age + sex + BMI + t2dm + ln_fib4 + log2_MASP1, data = m_cc, family = binomial())
f_m1n <- glm(lsm_ge8 ~ age + sex + BMI + t2dm + ln_fib4 + log2_NCAN, data = m_cc, family = binomial())
f_int <- glm(lsm_ge8 ~ age + sex + BMI + t2dm + ln_fib4 + log2_MASP1 + log2_NCAN + I(sex * log2_NCAN), data = m_cc, family = binomial())

for (pair in list(
  list("Step1_M2_vs_M1", f_m1, f_m2),
  list("Step2_M1_MASP1_vs_M1", f_m1, f_m1m),
  list("Step2_M1_NCAN_vs_M1", f_m1, f_m1n),
  list("Step2_M2_vs_M1_MASP1", f_m1m, f_m2),
  list("Sensitivity_sex_x_log2_NCAN", f_m2, f_int)
)) {
  lrt <- anova(pair[[2]], pair[[3]], test = "Chisq")
  pr <- py_ct[py_ct$analysis == "CC_LRT" & py_ct$test == pair[[1]], ]
  add_chk(pair[[1]], "LR_chi2", as.numeric(lrt$Deviance[2]), pr$stat, 1e-4)
  add_chk(pair[[1]], "p_value", as.numeric(lrt$`Pr(>Chi)`[2]), pr$p_value, 1e-6)
}

s_cc <- mh[complete.cases(mh[, c("SAFE", "log2_MASP1", "lsm_ge8")]), ]
fs0 <- glm(lsm_ge8 ~ SAFE, data = s_cc, family = binomial())
fs1 <- glm(lsm_ge8 ~ SAFE + log2_MASP1, data = s_cc, family = binomial())
lrt_s <- anova(fs0, fs1, test = "Chisq")
pr_s <- py_ct[py_ct$analysis == "CC_LRT" & py_ct$test == "Secondary_SAFE_MASP1_vs_SAFE", ]
add_chk("Secondary_SAFE_MASP1_vs_SAFE", "LR_chi2", as.numeric(lrt_s$Deviance[2]), pr_s$stat, 1e-4)

# OR per doubling
for (term in c("log2_MASP1", "log2_NCAN")) {
  pr_o <- py_ct[py_ct$analysis == "CC_Wald_per_doubling" & py_ct$test == paste0("M2_", term), ]
  add_chk(paste0("M2_", term), "OR_per_doubling", exp(coef(f_m2)[[term]]), pr_o$stat, 1e-4)
}

res <- do.call(rbind, rows)
write.table(res, file.path(out_dir, "r_crosscheck_dual_protein_v3.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
n_pass <- sum(res$pass)
cat(sprintf("R dual-protein cross-check: %d/%d passed (max_abs_diff = %.3e)\n", n_pass, nrow(res), max(res$abs_diff)))
if (n_pass != nrow(res)) {
  print(res[!res$pass, ])
  stop("R dual-protein cross-check failed!")
}
