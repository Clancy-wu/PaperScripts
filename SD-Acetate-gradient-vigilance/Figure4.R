library(data.table)
library(dplyr)

# Figure 4AB
df = fread("gradient_df.csv")
df_clinic = fread("acetate_and_pvt.csv")

# Define PFC and PCC
df_core = df[network == "Default" & (name %ilike% "PFC" | name %ilike% "PCC"),  .(subject, time, roi, name, G2) ]
df_core[, subregion := fifelse( name %ilike% "PFC", "PFC", "PCC")]

# ROI-level gradient changes
df_delta = dcast( df_core,  subject + roi + subregion ~ time,  value.var = "G2")
df_delta[, delta_G2 := After - Before]

df_mean = df_delta[, .( Signed = mean(delta_G2), Absolute = mean(abs(delta_G2)) ), by = .(subject, subregion)]
df_result = df_mean[, .(Signed_G2 = mean(Signed),  Absolute_G2 = mean(Absolute)), by = subject]

###########################################################################
# Signed ΔG2 and Absolute ΔG2 in PFC + PCC, and average PFC and PCC (equal weights)
###########################################################################

## Figure 4CD
## Signed ΔG2
cor.test( df_result$Signed_G2,  
          log2(df_clinic$rtcv_after) - log2(df_clinic$rtcv_before),  method = "pearson" ) # r=0.27, p=0.1494
cor.test( df_result$Signed_G2,  
          log2(df_clinic$acetate_after) - log2(df_clinic$acetate_before),  method = "pearson" ) # r=0.18, p=0.334
p.adjust(c(0.1494, 0.334), method = 'fdr') # Pfdr = 0.2988 0.3340

## Figure 4EF
## Absolute ΔG2
cor.test( log2(df_result$Absolute_G2),  
          log2(df_clinic$rtcv_after) - log2(df_clinic$rtcv_before),  method = "pearson" ) # r=-0.50, p=0.004708
cor.test( log2(df_result$Absolute_G2),  
          log2(df_clinic$acetate_after) - log2(df_clinic$acetate_before),  method = "pearson" ) # r=0.39, p=0.0355
p.adjust(c(0.004708, 0.0355), method = 'fdr') # Pfdr = 0.009416 0.035500

p.adjust(c(0.004708, 0.0355, 0.1494, 0.334), method = 'fdr')
# Pfdr = 0.018832 0.071000 0.199200 0.334000

###########################################################################
# Mediation analysis
###########################################################################
# Figure 4G & 4H: Standardized mediation analysis
library(data.table)
library(mediation)

df = fread("gradient_df.csv")
df_clinic = fread("acetate_and_pvt.csv")

# Define PFC and PCC
df_core = df[network == "Default" & (name %ilike% "PFC" | name %ilike% "PCC"),  .(subject, time, roi, name, G2) ]
df_core[, subregion := fifelse( name %ilike% "PFC", "PFC", "PCC")]

# ROI-level gradient changes
df_delta = dcast( df_core,  subject + roi + subregion ~ time,  value.var = "G2")
df_delta[, delta_G2 := After - Before]

df_mean = df_delta[, .( Signed = mean(delta_G2), Absolute = mean(abs(delta_G2)) ), by = .(subject, subregion)]
df_result = df_mean[, .(Signed_G2 = mean(Signed),  Absolute_G2 = mean(Absolute)), by = subject]

id_col = "subject"
if (id_col != "subject") {
  setnames(df_clinic, id_col, "subject")
}

df_clinic[, subject := as.character(subject)]
df_result[, subject := as.character(subject)]

df_merge = merge( df_result,  df_clinic,  by = "subject")
mediation_raw = df_merge[, .(
  subject,
  X = log2(acetate_after) - log2(acetate_before),
  M = log2(Absolute_G2),
  Y = log2(rtcv_after) - log2(rtcv_before)
)]

# Z-score standardization
mediation_df = copy(mediation_raw)
mediation_df[, c("X", "M", "Y") :=
               lapply(.SD, function(x) as.numeric(scale(x))),
             .SDcols = c("X", "M", "Y")
]

# Standardized mediation analysis function
run_mediation = function(dat, model_name) {
  dat = as.data.frame(dat)

  model_a  = lm(M ~ X, data = dat)
  model_bc = lm(Y ~ M + X, data = dat)
  model_c  = lm(Y ~ X, data = dat)

  med = mediate(model.m = model_a,  model.y = model_bc,  treat = "X",  mediator = "M", control.value = 0,
    treat.value = 1,  boot = TRUE,  boot.ci.type = "perc",  sims = 10000,   conf.level = 0.95 )
  
  extract_path = function(model, term, path) {
    co = summary(model)$coefficients[term, ]
    ci = confint(model, parm = term, level = 0.95)
    
    data.table(
      Model = model_name,
      Path = path,
      N = nobs(model),
      Beta = unname(co[1]),
      SE = unname(co[2]),
      tvalue = unname(co[3]),
      df = df.residual(model),
      P_value = unname(co[4]),
      CI_lower = ci[1, 1],
      CI_upper = ci[1, 2]
    )
  }
  
  path_table = rbindlist(list(
    extract_path(model_a,  "X", "a"),
    extract_path(model_bc, "M", "b"),
    extract_path(model_c,  "X", "c"),
    extract_path(model_bc, "X", "c_prime")
  ))
  
  # Extract bootstrap mediation effects
  effect_table = data.table(
    Model = model_name,
    N = nrow(dat),
    
    Effect = c(
      "ACME",
      "ADE",
      "Total effect",
      "Proportion mediated"
    ),
    
    Estimate = c(
      med$d.avg,
      med$z.avg,
      med$tau.coef,
      med$n.avg
    ),
    
    CI_lower = c(
      med$d.avg.ci[1],
      med$z.avg.ci[1],
      med$tau.ci[1],
      med$n.avg.ci[1]
    ),
    
    CI_upper = c(
      med$d.avg.ci[2],
      med$z.avg.ci[2],
      med$tau.ci[2],
      med$n.avg.ci[2]
    ),
    
    P_bootstrap = c(
      med$d.avg.p,
      med$z.avg.p,
      med$tau.p,
      med$n.avg.p
    )
  )
  
  return(list(
    paths = path_table,
    effects = effect_table,
    mediation = med,
    models = list(
      a = model_a,
      bc = model_bc,
      c = model_c
    )
  ))
}

# Figure 4G: Primary mediation model
set.seed(20260818)
primary_results = run_mediation(mediation_df[, .(X, M, Y)],  model_name = "Primary")
print(primary_results$paths)
print(primary_results$effects)
summary(primary_results$mediation)

# Figure 4H: Reverse mediation model
set.seed(20260818)
reverse_results = run_mediation( mediation_df[, .(X = M, M = X, Y)],  model_name = "Reverse")
print(reverse_results$paths)
print(reverse_results$effects)
summary(reverse_results$mediation)

# Combine primary and reverse mediation results
path_results = rbind( primary_results$paths, reverse_results$paths)
effect_results = rbind( primary_results$effects, reverse_results$effects)

# Display all results
print(path_results)
print(effect_results)

# Export statistical results
fwrite(path_results,  "mediation_path_results.csv")
fwrite(effect_results, "mediation_effect_results.csv")
