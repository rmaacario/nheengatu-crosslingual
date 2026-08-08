# Figura: distribuição das duas realizações do pluralizador itá, por grafia.
# Contagens em scripts/plural_dist.csv, geradas por scripts/export_fig_data.py.
# Sem título: toda a explicação vai na legenda do LaTeX.

# O nheengatu usa ẽ, ĩ, ã, á: o dispositivo PDF padrão do R não os codifica.
# cairo_pdf resolve; se não estiver disponível (macOS sem XQuartz), avisa em vez
# de gravar um PDF com glifos em falta silenciosamente.
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "en_US.UTF-8")))

# O nheengatu usa ẽ, ĩ, í, á. O dispositivo PDF do R não os codifica nesta
# instalação (falha em mbcsToSbcs), e o cairo não carrega sem XQuartz.
# O ragg faz a própria composição de texto e resolve o problema:
#     install.packages("ragg")
# Ordem de preferência: ragg (PNG 600 dpi) -> cairo_pdf -> pdf (com aviso).
save_fig <- function(stem, plot, w, h) {
  if (requireNamespace("ragg", quietly = TRUE)) {
    f <- file.path(DIR, paste0(stem, ".png"))
    ragg::agg_png(f, width = w, height = h, units = "in", res = 600)
    print(plot); invisible(dev.off())
    cat("ok:", f, "(ragg, acentos corretos)\n"); return(invisible(f))
  }
  cairo_ok <- isTRUE(capabilities("cairo")) &&
    !inherits(suppressWarnings(try({ tmp <- tempfile(fileext = ".pdf")
                                     cairo_pdf(tmp); dev.off(); unlink(tmp) },
                                   silent = TRUE)), "try-error")
  f <- file.path(DIR, paste0(stem, ".pdf"))
  if (cairo_ok) {
    ggsave(f, plot, width = w, height = h, units = "in", device = cairo_pdf)
  } else {
    message("AVISO: sem ragg e sem cairo -- os acentos vao sair truncados. ",
            "Corra install.packages(\"ragg\") e repita.")
    ggsave(f, plot, width = w, height = h, units = "in")
  }
  cat("ok:", f, "\n"); invisible(f)
}
library(ggplot2)

# Localiza o próprio diretório, para que os caminhos não dependam de onde
# o script é invocado (Rscript, source() ou RStudio).
script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE)
  m <- grep("^--file=", a, value = TRUE)
  if (length(m)) return(dirname(normalizePath(sub("^--file=", "", m[1]))))
  of <- tryCatch(sys.frames()[[1]]$ofile, error = function(e) NULL)
  if (!is.null(of)) return(dirname(normalizePath(of)))
  getwd()
}
DIR <- script_dir()



df <- read.csv(file.path(DIR, "plural_dist.csv"), encoding = "UTF-8")

df$realisation <- factor(df$realisation,
                         levels = c("aglutinado", "autônomo"),
                         labels = c("Aglutinado à raiz", "Palavra autônoma"))
# as grafias repetem-se entre os dois painéis, por isso a ordenação usa uma
# chave única; o rótulo exibido continua a ser apenas a grafia
df$key <- paste(match(df$realisation, levels(df$realisation)), df$spelling, sep = "|")
df$key <- factor(df$key, levels = df$key[order(df$n)])

green <- "#2E8B57"
gray  <- "#BCB5AD"

p <- ggplot(df, aes(n, key, fill = realisation)) +
  geom_col(width = 0.66) +
  geom_text(aes(label = n), hjust = -0.25, size = 2.4,
            colour = "#222222", family = "serif") +
  facet_grid(realisation ~ ., scales = "free_y", space = "free_y") +
  scale_fill_manual(values = c(`Aglutinado à raiz` = green,
                               `Palavra autônoma`  = gray)) +
  scale_y_discrete(labels = function(k) sub("^.*\\|", "", k)) +
  scale_x_continuous(limits = c(0, 800), breaks = seq(0, 800, 200),
                     expand = c(0, 0)) +
  labs(x = "Ocorrências no corpus", y = NULL) +
  theme_minimal(base_size = 8, base_family = "serif") +
  theme(
    legend.position    = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor   = element_blank(),
    panel.grid.major.x = element_line(colour = "#DFDCD8", linewidth = 0.28),
    axis.text.y  = element_text(colour = "#222222", size = 7.2,
                                face = "italic", hjust = 1),
    axis.text.x  = element_text(colour = "#6E6E6E", size = 7),
    axis.title.x = element_text(colour = "#222222", size = 8.2,
                                margin = margin(t = 2)),
    axis.line.y  = element_line(colour = "#9A9A9A", linewidth = 0.3),
    strip.text.y = element_text(size = 7, angle = 0, hjust = 0),
    panel.spacing = unit(6, "pt"),
    plot.margin  = margin(3, 6, 2, 2)
  )

save_fig("fig_plural", p, 3.3, 2.0)
