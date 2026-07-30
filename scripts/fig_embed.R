# Figure 2: PCA of test-set sentence embeddings, zero-shot vs fine-tuned XLM-R.
# Coordinates come from experiments/03_crosslingual/results/embed_pca.csv,
# written by notebooks/colab/existencial_ranking.ipynb.
library(ggplot2)

df <- read.csv("../experiments/03_crosslingual/results/embed_pca.csv")
df$panel <- factor(df$panel, levels = c("zero-shot", "fine-tuned"))
df$lang  <- factor(df$lang,  levels = c("PT", "NHE"),
                   labels = c("Portuguese", "Nheengatu"))

p <- ggplot(df, aes(x, y, colour = lang)) +
  geom_point(size = 0.4, alpha = 0.6, stroke = 0) +
  facet_wrap(~panel, scales = "free") +
  scale_colour_manual(values = c(Portuguese = "#A79F96",
                                 Nheengatu  = "#2E8B57")) +
  guides(colour = guide_legend(override.aes = list(size = 1.6, alpha = 1))) +
  theme_minimal(base_size = 7, base_family = "serif") +
  theme(
    legend.position   = "top",
    legend.title      = element_blank(),
    legend.text       = element_text(size = 6),
    legend.key.size   = unit(6, "pt"),
    legend.margin     = margin(0, 0, -6, 0),
    axis.title        = element_blank(),
    axis.text         = element_blank(),
    panel.grid        = element_blank(),
    panel.border      = element_rect(colour = "#9A9A9A", fill = NA,
                                     linewidth = 0.3),
    panel.spacing     = unit(5, "pt"),
    strip.text        = element_text(size = 7, margin = margin(b = 2)),
    plot.margin       = margin(2, 3, 2, 2)
  )

ggsave("fig_embed.pdf", p, width = 3.3, height = 1.95, units = "in")
