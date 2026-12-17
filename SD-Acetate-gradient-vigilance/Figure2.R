library(data.table)
library(ggplot2)
library(magrittr)
library(lmerTest)
library(papaja)

df = fread('acetate_and_pvt.csv')

# Figure 2A
df_acetate = df %>%
  .[, .(subject, acetate_before, acetate_after)] %>%
  melt(, id.vars='subject', variable.name = "timepoint", value.name="value") %>%
  .[, .(log2value = log2(value)), by=.(subject, timepoint)] 

summary(lmer(log2value ~ timepoint + (1 | subject), data = df_acetate))
apa_print(lmer(log2value ~ timepoint + (1 | subject), data = df_acetate))

# Figure 2B
df_rtcv = df %>%
  .[, .(subject, rtcv_before, rtcv_after)] %>%
  melt(, id.vars='subject', variable.name = "timepoint", value.name="value") %>%
  .[, .(log2value = log2(value)), by=.(subject, timepoint)] 

summary(lmer(log2value ~ timepoint + (1 | subject), data = df_rtcv))
apa_print(lmer(log2value ~ timepoint + (1 | subject), data = df_rtcv))

# Figure 2C
df_rtmean = df %>%
  .[, .(subject, rtmean_before, rtmean_after)] %>%
  melt(, id.vars='subject', variable.name = "timepoint", value.name="value") %>%
  .[, .(log2value = log2(value)), by=.(subject, timepoint)] 

summary(lmer(log2value ~ timepoint + (1 | subject), data = df_rtmean))
apa_print(lmer(log2value ~ timepoint + (1 | subject), data = df_rtmean))

# Figure 2D
df_cor = data.table(
  X = log2(df$rtcv_after) - log2(df$rtcv_before),  
  Y = log2(df$acetate_after) - log2(df$acetate_before)
)
cor.test(df_cor$X, df_cor$Y) # p=0.02761

# Figure 2E
df_cor = data.table(
  X = log2(df$rtmean_after) - log2(df$rtmean_before),  
  Y = log2(df$acetate_after) - log2(df$acetate_before)
)
cor.test(df_cor$X, df_cor$Y) # p=0.5849

p.adjust(c(0.02761, 0.5849), method = 'fdr')

# Difference between dependent correlations
library(cocor)
df_cocor = data.table(
  subject = df$subject, 
  log2_acetate_before = log2(df$acetate_before), 
  log2_rtcv_before = log2(df$rtcv_before), 
  log2_rtmean_before = log2(df$rtmean_before), 
  log2_acetate_delta = log2(df$acetate_after) - log2(df$acetate_before), 
  log2_rtcv_delta = log2(df$rtcv_after) - log2(df$rtcv_before), 
  log2_rtmean_delta = log2(df$rtmean_after) - log2(df$rtmean_before)
)

result <- cocor(
  ~ log2_acetate_delta + log2_rtcv_delta |
    log2_acetate_delta + log2_rtmean_delta, 
  data = df_cocor, alternative = "two.sided", test = "williams1959"
)
print(result)

# Figure 2F
df_cor = data.table(
  X = log2(df$rtcv_before),  
  Y = log2(df$acetate_before) 
)
cor.test(df_cor$X, df_cor$Y) # p=0.00276

# Figure 2G
df_cor = data.table(
  X = log2(df$rtmean_before),  
  Y = log2(df$acetate_before) 
)
cor.test(df_cor$X, df_cor$Y) # p=0.239

p.adjust(c(0.00276, 0.239), method = 'fdr')

# Difference between dependent correlations
result <- cocor(
  ~ log2_acetate_before + log2_rtcv_before |
    log2_acetate_before + log2_rtmean_before, 
  data = df_cocor, alternative = "two.sided", test = "williams1959"
)
print(result)

# End. Author@KangWu