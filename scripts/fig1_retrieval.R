library(ggplot2)

# ascending order -> ggplot puts the first level at the bottom, so the
# fine-tuned system lands at the top of the ranking
lbl <- c("Random", "fastText (mean-pool)", "XLM-R zero-shot",
         "MiniLM zero-shot", "BM25 char 3-gram", "LaBSE zero-shot",
         "XLM-R fine-tuned")

df <- data.frame(
  system = factor(lbl, levels = lbl),
  p1     = c(0.001, 0.000, 0.011, 0.036, 0.104, 0.145, 0.247),
  hit    = c(FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, TRUE)
)

green <- "#2E8B57"
gray  <- "#BCB5AD"

p <- ggplot(df, aes(p1, system, fill = hit)) +
  geom_vline(xintercept = 0.145, linetype = "dashed",
             colour = "#6E6E6E", linewidth = 0.32) +
  geom_col(width = 0.66) +
  geom_text(aes(label = sprintf("%.3f", p1)), hjust = -0.22,
            size = 2.5, colour = "#222222", family = "serif") +
  annotate("text", x = 0.1385, y = 1.55, label = "best off-the-shelf",
           hjust = 1, size = 2.2, colour = "#6E6E6E",
           fontface = "italic", family = "serif") +
  annotate("segment", x = 0.145, xend = 0.247, y = 7.62, yend = 7.62,
           colour = "#6E6E6E", linewidth = 0.28,
           arrow = arrow(ends = "both", length = unit(0.035, "in"))) +
  annotate("text", x = 0.196, y = 7.92, label = "1.7x",
           size = 2.3, colour = "#6E6E6E", family = "serif") +
  scale_fill_manual(values = c(`FALSE` = gray, `TRUE` = green)) +
  scale_x_continuous(limits = c(0, 0.30), breaks = seq(0, 0.25, 0.05),
                     labels = sprintf("%.2f", seq(0, 0.25, 0.05)),
                     expand = c(0, 0)) +
  coord_cartesian(ylim = c(0.55, 8.05), clip = "off") +
  labs(x = "Precision@1", y = NULL) +
  theme_minimal(base_size = 8, base_family = "serif") +
  theme(
    legend.position    = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor   = element_blank(),
    panel.grid.major.x = element_line(colour = "#DFDCD8", linewidth = 0.28),
    axis.text.y  = element_text(colour = "#222222", size = 7.2, hjust = 1),
    axis.text.x  = element_text(colour = "#6E6E6E", size = 7),
    axis.title.x = element_text(colour = "#222222", size = 8.2, margin = margin(t = 2)),
    axis.line.y  = element_line(colour = "#9A9A9A", linewidth = 0.3),
    plot.margin  = margin(3, 4, 2, 2)
  )

ggsave("fig1_retrieval_h.pdf", p, width = 3.17, height = 2.2, units = "in")
ggsave("fig1_check_h.png",     p, width = 3.17, height = 2.2, units = "in", dpi = 400)
cat("ok\n")
