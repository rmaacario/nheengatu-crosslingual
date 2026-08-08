# Figura 5.2: vizinhanças semânticas (PCA) por campo e por língua.
# Coordenadas em scripts/semantic_fields.csv, geradas por scripts/export_fig_data.py.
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



df <- read.csv(file.path(DIR, "semantic_fields.csv"), encoding = "UTF-8")

df$lang  <- factor(df$lang, levels = c("PT", "NHE"),
                   labels = c("Português", "Nheengatu"))
df$field <- factor(df$field, levels = c("direito", "povo"),
                   labels = c("direito / direitu", "povo / miíra"))

green <- "#2E8B57"
gray  <- "#A79F96"

p <- ggplot(df, aes(x, y, colour = lang)) +
  geom_point(size = 1.1, alpha = 0.85, stroke = 0) +
  # rótulos sempre em tinta escura: o cinza dos pontos é legível como marca,
  # mas não como texto impresso
  geom_text(aes(label = word), size = 2.0, vjust = -0.9, colour = "#222222",
            family = "serif", show.legend = FALSE) +
  facet_grid(field ~ lang, scales = "free") +
  scale_colour_manual(values = c(`Português` = gray, Nheengatu = green)) +
  # margem extra para os rótulos não serem cortados
  scale_x_continuous(expand = expansion(mult = 0.18)) +
  scale_y_continuous(expand = expansion(mult = 0.22)) +
  theme_minimal(base_size = 7, base_family = "serif") +
  theme(
    legend.position = "none",
    axis.title      = element_blank(),
    axis.text       = element_blank(),
    panel.grid      = element_blank(),
    panel.border    = element_rect(colour = "#9A9A9A", fill = NA,
                                   linewidth = 0.3),
    panel.spacing   = unit(5, "pt"),
    strip.text      = element_text(size = 7, margin = margin(2, 2, 2, 2)),
    plot.margin     = margin(2, 3, 2, 2)
  )

save_fig("semantic_fields", p, 3.3, 2.9)
