library(data.table)
library(ggplot2)
library(grid)


# Figure 5A: correlation robustness
cor_df = fread("Supplementary_Table4.csv")
cor_df = cor_df[Measure == "Absolute"]
cor_order = c("Primary (36P)", "FD-adjusted", "Duration-adjusted",
              "26P", "GSP1000", "Whole DMN")
cor_labels = c("Primary (36P)", "FD-adjusted", "Duration-adjusted",
               "26P", "GSP1000 template", "Whole DMN")
cor_df[, y := match(Method, rev(cor_order)) + fifelse(Outcome == "RTCV", 0.16, -0.16)]
cor_df[, Outcome := factor(Outcome, levels = c("RTCV", "Acetate"))]

fig_theme = theme_classic(base_size = 12) +
  theme(axis.title = element_text(face = "bold", colour = "black"),
        axis.text = element_text(colour = "black"),
        axis.ticks.y = element_blank(), axis.line.y = element_blank(),
        plot.title = element_text(face = "bold", size = 14),
        plot.subtitle = element_text(size = 10, colour = "grey35"),
        legend.position = "bottom", legend.title = element_blank(),
        plot.margin = margin(8, 12, 8, 8))

pA = ggplot(cor_df, aes(x = r, y = y, colour = Outcome, shape = Outcome)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey55", linewidth = 0.5) +
  geom_segment(aes(x = CI_lower, xend = CI_upper, yend = y), linewidth = 0.9) +
  geom_point(size = 3) +
  scale_colour_manual(values = c(RTCV = "#365083", Acetate = "#C47A50"),
                      labels = c("Change in RTCV", "Change in acetate")) +
  scale_shape_manual(values = c(RTCV = 16, Acetate = 15),
                     labels = c("Change in RTCV", "Change in acetate")) +
  scale_y_continuous(breaks = 1:6, labels = rev(cor_labels), limits = c(0.5, 6.5)) +
  scale_x_continuous(breaks = seq(-0.8, 0.8, 0.4), limits = c(-0.8, 0.8)) +
  labs(title = "A   Correlation robustness", x = "Correlation coefficient (r)", y = NULL) +
  fig_theme

# Figure 5B: mediation robustness
med_df = fread("Supplementary_Table1.csv")
med_df = med_df[Type == "Effect" & Parameter == "ACME" & Method != "Reverse (36P)"]
med_order = c("Primary (36P)", "FD-adjusted", "Age+Sex adjusted",
              "26P", "GSP1000", "Whole DMN")
med_labels = c("Primary (36P)", "FD-adjusted", "Age + sex adjusted",
               "26P", "GSP1000 template", "Whole DMN")
med_df[, y := match(Method, rev(med_order))]
primary_acme = med_df[Method == "Primary (36P)", Estimate]

pB = ggplot(med_df, aes(x = Estimate, y = y)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey55", linewidth = 0.5) +
  geom_segment(aes(x = CI_lower, xend = CI_upper, yend = y), colour = "#365083", linewidth = 0.9) +
  geom_point(colour = "#365083", size = 3) +
  scale_y_continuous(breaks = 1:6, labels = rev(med_labels), limits = c(0.5, 6.5)) +
  scale_x_continuous(breaks = seq(-0.5, 0.1, 0.1), limits = c(-0.55, 0.10)) +
  labs(title = "B   Indirect association", x = "Standardized ACME", y = NULL) +
  fig_theme

# Figure 5C: leave-one-participant-out analysis
lopo_df = fread("Supplementary_Table6.csv")[Parameter == "ACME"]
subject_order = sort(lopo_df$Excluded_subject)
lopo_df[, y := match(Excluded_subject, rev(subject_order))]
lopo_df[, Significance := factor(ifelse(P < 0.05, "P < 0.05", "P >= 0.05"),
                                  levels = c("P < 0.05", "P >= 0.05"))]

pC = ggplot(lopo_df, aes(x = Estimate, y = y, colour = Significance)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey55", linewidth = 0.5) +
  geom_vline(xintercept = primary_acme, linetype = "dashed", colour = "#C47A50", linewidth = 0.7) +
  geom_segment(aes(x = CI_lower, xend = CI_upper, yend = y), linewidth = 0.7) +
  geom_point(size = 2.3) +
  scale_colour_manual(values = c("P < 0.05" = "#365083", "P >= 0.05" = "#9CA5B0"),
                      labels = c("P < 0.05", "P >= 0.05")) +
  scale_y_continuous(breaks = seq_along(subject_order), labels = rev(subject_order),
                     limits = c(0.5, length(subject_order) + 0.5)) +
  scale_x_continuous(breaks = seq(-0.5, 0.1, 0.1), limits = c(-0.55, 0.10)) +
  labs(title = "C   Leave-one-participant-out analysis", y = "Excluded participant",
       subtitle = sprintf("Orange dashed line: full-sample ACME = %.3f", primary_acme),
       x = "Standardized ACME") +
  fig_theme + theme(axis.text.y = element_text(size = 9))


