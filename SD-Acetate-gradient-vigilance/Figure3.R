library(data.table)
library(ggplot2)

# Figure 3A

# Figure 3B
component_df = fread('reference_gradient_lambda_spectrum.csv')

# Figure 3C
eigenvalue_df = fread('reference_eigenvalues.csv')

# Figure 3D
gradient_ref = fread('reference_gradients.csv')
G2_score = gradient_ref$V2

# Figure 3E
library(neuromapr)
library(gifti)

label_L = 'Schaefer2018_7Networks_400.32k.L.label.gii' # Schaefer 400
label_R = 'Schaefer2018_7Networks_400.32k.R.label.gii' # Schaefer 400

HCP_L = 'HCP820_margulies2016_desc-fcgradient01_space-fsLR_den-32k_hemi-L_feature.func.gii' # HCP820
HCP_R = 'HCP820_margulies2016_desc-fcgradient01_space-fsLR_den-32k_hemi-R_feature.func.gii' # HCP820

sphere_L = 'tpl-fsLR_den-32k_hemi-L_sphere.surf.gii' # sphere
sphere_R = 'tpl-fsLR_den-32k_hemi-R_sphere.surf.gii' # sphere

HCP_L_400 = parcellate(HCP_L, label_L)
HCP_R_400 = parcellate(HCP_R, label_R)
HCP820_gradient = matrix(c(HCP_L_400, HCP_R_400), ncol=1)
colnames(HCP820_gradient) = "HCP820"
  
labels_L = as.integer(readgii(label_L)$data[[1]])
labels_R = as.integer(readgii(label_R)$data[[1]])
xyz_L = readgii(sphere_L)$data$pointset
xyz_R = readgii(sphere_R)$data$pointset 
centroids_L = get_parcel_centroids(xyz_L, labels_L, method = 'surface')
centroids_R = get_parcel_centroids(xyz_R, labels_R, method = 'surface')
coords = list(
  lh = centroids_L[names(HCP_L_400), , drop=FALSE], 
  rh = centroids_R[names(HCP_R_400), , drop=FALSE]
)

HCP820_nulls = null_spin_hungarian(
  data=as.numeric(HCP820_gradient), coords=coords, n_perm=5000L, seed=2006
)
HCP820_nulls <- as.matrix(HCP820_nulls)
#saveRDS(HCP820_nulls, 'HCP820_nulls_5000.rds')

# Figure 3F
r_obs = as.numeric(cor(gradient_ref, HCP820_gradient))
r_null = cor(gradient_ref, HCP820_nulls)
p_spin = sapply(1:6, function(i){
  (sum(abs(r_null[i, ]) >= abs(r_obs[i])) + 1 ) / 5001
})

results = data.frame(
  Gradient=paste0('G', 1:6), 
  r = r_obs, 
  P_spin = p_spin, 
  P_FDR = p.adjust(p_spin, method = 'fdr')
)

fwrite(results, file = "reference_vs_HCP820_spin_results.csv")
  
# Figure 3G
library(lmerTest)
library(data.table)
df = fread('gradient_df.csv')
net_df = df[, .(mean_G2 = mean(G2)), by = .(subject, time, network)]
net_df$time = factor(net_df$time, levels = c('Before', 'After'))
net_type = unique(net_df$network)
net_result_e = vector()
net_result_se = vector()
net_result_lower = vector()
net_result_upper = vector()
net_result_t = vector()
net_result_p = vector()
for (net in net_type){
  fit <- lmer(mean_G2 ~ time + (1 | subject), data = net_df[network == net, ])
  net_result <- summary(fit)
  coefs      <- net_result$coefficients
  ci <- confint(fit, parm = "timeAfter", method = "Wald")   # 2.5 % / 97.5 %
  net_result_e     = c(net_result_e,     coefs['timeAfter', 'Estimate'])
  net_result_se    = c(net_result_se,    coefs['timeAfter', 'Std. Error'])
  net_result_lower = c(net_result_lower, ci[1, 1])
  net_result_upper = c(net_result_upper, ci[1, 2])
  net_result_t     = c(net_result_t,     coefs['timeAfter', 't value'])
  net_result_p     = c(net_result_p,     coefs['timeAfter', 'Pr(>|t|)'])
}
data.table(
  network = net_type,
  estimate = net_result_e, 
  std = net_result_se, 
  tvalue = net_result_t, 
  pvalue = net_result_p, 
  Pfdr = p.adjust(net_result_p, method = 'fdr'), 
  ci_lower = net_result_lower, 
  ci_upper = net_result_upper
)

library(papaja)
summary(lmer(mean_G2 ~ time + (1 | subject), data = net_df[network=="Default", ]))
apa_print(lmer(mean_G2 ~ time + (1 | subject), data = net_df[network=="Default", ]))

# ==========================================
# Network × Condition omnibus test
# ==========================================
net_df$network = factor(net_df$network)
#### Reduced model: without interaction
model_reduced = lmer( mean_G2 ~ time + network + (1 | subject),  data = net_df, REML = FALSE)
#### Full model: with interaction
model_full = lmer(mean_G2 ~ time * network + (1 | subject),  data = net_df,  REML = FALSE)
#### Likelihood ratio test
omnibus_result = anova(model_reduced, model_full)
omnibus_result
network_omnibus = data.table(
  Interaction = "Network × Condition",
  Chisq = omnibus_result[2, "Chisq"],
  df = omnibus_result[2, "Df"],
  pvalue = omnibus_result[2, "Pr(>Chisq)"]
)
fwrite(network_omnibus, "network_omnibus_results.csv")

# ==========================================
# Random-effects structure sensitivity check
# ==========================================
library(lme4)
library(data.table)
net_df$subject <- factor(net_df$subject)
net_df$time <- factor(net_df$time, levels = c("Before", "After"))
net_df$network <- factor(net_df$network)

# Model 1: Original random-effects structure
model_reduced_1 <- lmer(mean_G2 ~ time + network + (1 | subject), data = net_df, REML = FALSE)
model_full_1 <- lmer( mean_G2 ~ time * network + (1 | subject),  data = net_df,  REML = FALSE)
lrt_1 <- anova(model_reduced_1, model_full_1)

# Model 2: Extended random-effects structure
model_reduced_2 <- lmer(mean_G2 ~ time + network + (1 | subject) + (1 | subject:network), data = net_df, REML = FALSE)
model_full_2 <- lmer( mean_G2 ~ time * network + (1 | subject) + (1 | subject:network),  data = net_df, REML = FALSE)
lrt_2 <- anova(model_reduced_2, model_full_2)

# Check singularity
isSingular(model_full_2)
VarCorr(model_full_2)

# Simplified random-effects structure
model_reduced_3 <- lmer(mean_G2 ~ time + network +  (1 | subject:network),data = net_df,REML = FALSE)
model_full_3 <- lmer( mean_G2 ~ time * network +  (1 | subject:network),data = net_df,  REML = FALSE)
lrt_3 <- anova(model_reduced_3, model_full_3)
lrt_3

# Check singularity
isSingular(model_reduced_1)
isSingular(model_full_1)
isSingular(model_reduced_3)
isSingular(model_full_3)
VarCorr(model_full_3)

# Compare interaction effects
sensitivity_results <- rbind(
  sensitivity_results,
  data.table(
    Model = "Simplified: subject:network",
    Chisq = lrt_3[2, "Chisq"],
    df = lrt_3[2, "Df"],
    P_value = lrt_3[2, "Pr(>Chisq)"]
  )
)

print(sensitivity_results)

isSingular(model_reduced_1)
isSingular(model_full_1)

isSingular(model_reduced_3)
isSingular(model_full_3)
# Save results
fwrite( sensitivity_results,"Network_Condition_random_effects_sensitivity.csv")
  

# Figure 3H
library(data.table)
library(lmerTest)
library(emmeans)

df_subregion = fread("gradient_df.csv")[
  network == "Default", .(subject, time, roi, name, G2)
]

# Define DMN subdivisions
df_subregion[, subregion := fcase(
  name %ilike% "PCC",  "PCC",
  name %ilike% "PFC",  "PFC",
  name %ilike% "Temp", "Temporal",
  name %ilike% "Par",  "Parietal"
)]

df_subregion$time = factor(
  df_subregion$time, levels = c("Before", "After")
)

df_subregion$subregion = factor(
  df_subregion$subregion,
  levels = c("Parietal", "Temporal", "PFC", "PCC")
)

# Check ROI classification
table(unique(df_subregion[, .(roi, subregion)])$subregion,
      useNA = "ifany")

# ==========================================
# DMN subdivision × Condition omnibus test
# ==========================================
# Full model
model_dmn = lmer(  G2 ~ time * subregion +  (1 + time | subject) + (1 | roi),  data = df_subregion,  REML = FALSE)
# Reduced model
model_dmn_reduced = update( model_dmn, . ~ . - time:subregion)
# Likelihood ratio test
dmn_omnibus = anova(model_dmn_reduced, model_dmn)
dmn_omnibus
# Type III ANOVA
anova(model_dmn)
# Model diagnostics
isSingular(model_dmn_reduced)
isSingular(model_dmn)
VarCorr(model_dmn)

# ==========================================
# Post-hoc comparisons：four subregions of DMN
# ==========================================
# DMN subdivision post-hoc comparisons
emm_dmn = emmeans(
  model_dmn, ~ time | subregion,
  lmer.df = "asymptotic"
)

dmn_results = as.data.table(
  summary(
    contrast(emm_dmn, method = "revpairwise"),
    infer = c(TRUE, TRUE),
    level = 0.95,
    adjust = "none"
  )
)

dmn_results[, Pfdr := p.adjust(p.value, method = "fdr")]
dmn_results
fwrite(dmn_results, "DMN_subregion_results.csv")

# ==========================================
# Sensitive analysis in the subject-level
# ==========================================
# Subject-level sensitivity analysis
dmn_mean = df_subregion[  , .(mean_G2 = mean(G2)),  by = .(subject, time, subregion)]
dmn_delta = dcast(dmn_mean,  subject + subregion ~ time,  value.var = "mean_G2")
dmn_delta[, delta_G2 := After - Before]

# subject-level omnibus test
dmn_wide = dcast( dmn_delta,  subject ~ subregion,  value.var = "delta_G2")
D = with(dmn_wide, cbind(
  Temporal - Parietal,
  PFC - Parietal,
  PCC - Parietal
))

n = nrow(D)
p = ncol(D)
T2 = as.numeric(  n * t(colMeans(D)) %*% solve(cov(D)) %*% colMeans(D) )
Fvalue = (n - p) / (p * (n - 1)) * T2

data.table(
  T2 = T2,
  Fvalue = Fvalue,
  df1 = p,
  df2 = n - p,
  pvalue = pf(Fvalue, p, n - p, lower.tail = FALSE)
)

# subject-level post-hoc comparisons 
dmn_mean_results = dmn_delta[, {
  res = t.test(delta_G2)
  .(
    estimate = mean(delta_G2),
    SE = sd(delta_G2) / sqrt(.N),
    tvalue = unname(res$statistic),
    pvalue = res$p.value,
    ci_lower = res$conf.int[1],
    ci_upper = res$conf.int[2]
  )
}, by = subregion]
dmn_mean_results[, Pfdr := p.adjust(pvalue, method = "fdr")]
dmn_mean_results

