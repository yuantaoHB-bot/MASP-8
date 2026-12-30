#!/usr/bin/env Rscript
# Step 5: Independent R cross-check for clinical-only baseline analysis (SAP v3.1)
suppressPackageStartupMessages({
  library(pROC)
})

root <- normalizePath(file.path(getwd(), "MR_reanalysis_2026"))
if (!dir.exists(file.path(root, "05_实验与分析结果"))) {
  root <- "/Users/yuantao1998/Desktop/project_ing/edu2/MR_reanalysis_2026"
}
out_dir <- file.path(root, "05_实验与分析结果/临床基线与分诊_v3")
df <- read.delim(file.path(out_dir, "clinical_clean_v3.tsv"), check.names = FALSE, na.strings = "NA")
py_cc <- read.delim(file.path(out_dir, "act2_clinical_completecase_v3.tsv"), check.names = FALSE, na.strings = "NA")

rows <- list()
add_row <- function(check_name, metric, r_val, py_val) {
  diff <- abs(r_val - py_val)
  rows[[length(rows) + 1]] <<- data.frame(
    check_name = check_name,
    metric = metric,
    r_value = round(r_val, 8),
    py_value = round(py_val, 8),
    abs_diff = signif(diff, 4),
    pass = diff < 1e-5,
    stringsAsFactors = FALSE
  )
}

# 1. Complete-case ROC-AUCs across cohorts & endpoints
cohorts <- list(
  MH_PRO = df[df$cohort_group == "MH_PRO", ],
  XH_PRO = df[df$cohort_group == "XH_PRO", ],
  CN_PRO = df[df$cohort_group == "CN_PRO", ],
  `XH+CN_POOLED` = df[df$cohort_group %in% c("XH_PRO", "CN_PRO"), ]
)

for (cname in names(cohorts)) {
  sub_c <- cohorts[[cname]]
  for (ep in c("lsm_ge8", "lsm_ge10", "lsm_ge12")) {
    for (sc in c("FIB-4", "SAFE", "NFS", "APRI")) {
      ok <- !is.na(sub_c[[sc]]) & !is.na(sub_c[[ep]])
      roc_obj <- pROC::roc(sub_c[[ep]][ok], sub_c[[sc]][ok], quiet = TRUE, direction = "<")
      r_auc <- as.numeric(pROC::auc(roc_obj))
      py_val <- py_cc$ROC_AUC[py_cc$cohort == cname & py_cc$endpoint == ep & py_cc$model == sc]
      add_row(paste(cname, ep, sc, sep = "|"), "ROC_AUC", r_auc, py_val)
    }
  }
}

# 2. Complete-case unpenalized GLM nested LRT (M1 vs M0) in MH_PRO
mh <- df[df$cohort_group == "MH_PRO", ]
mh_cc <- mh[complete.cases(mh[, c("age", "sex", "BMI", "t2dm", "ln_fib4", "lsm_ge8")]), ]
f0 <- glm(lsm_ge8 ~ age + sex + BMI + t2dm, data = mh_cc, family = binomial())
f1 <- glm(lsm_ge8 ~ age + sex + BMI + t2dm + ln_fib4, data = mh_cc, family = binomial())
lrt <- anova(f0, f1, test = "Chisq")
r_chi2 <- as.numeric(lrt$Deviance[2])
r_p <- as.numeric(lrt$`Pr(>Chi)`[2])
py_lrt <- py_cc[py_cc$model == "LRT_M1_vs_M0", ]
add_row("MH_PRO_CC|M1_vs_M0", "LR_chi2", r_chi2, py_lrt$LR_chi2)
add_row("MH_PRO_CC|M1_vs_M0", "LRT_p", r_p, py_lrt$p_value)

res <- do.call(rbind, rows)
write.table(res, file.path(out_dir, "r_crosscheck_clinical_v3.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
max_diff <- max(res$abs_diff)
n_pass <- sum(res$pass)
cat(sprintf("R cross-check finished: %d/%d passed (max_abs_diff = %.3e)\n", n_pass, nrow(res), max_diff))
if (n_pass != nrow(res)) {
  print(res[!res$pass, ])
  stop("R vs Python cross-check failed!")
}
