# Per-seed P@1 (order: seeds 42, 1, 2, 3, 4)
pt <- c(0.284, 0.295, 0.272, 0.289, 0.267)   # Portuguese
es <- c(0.235, 0.237, 0.228, 0.233, 0.225)   # Spanish

# Paired t-test (seeds are paired: same seed -> same init & batch order)
t.test(pt, es, paired = TRUE)

# Non-parametric alternative
wilcox.test(pt, es, paired = TRUE)

# effect summary
mean(pt - es); sd(pt - es)


# MRR
pt <- c(0.4089, 0.4283, 0.4072, 0.4071, 0.3785)
es <- c(0.3415, 0.3481, 0.3323, 0.3419, 0.3371)
t.test(pt, es, paired = TRUE)
# Sign test: PT wins all 5 seeds. Two-sided p = 2 * 0.5^5 = 0.0625 --- the same
# floor Wilcoxon hits, and the reason the paper tests at the query level instead.
binom.test(5, 5, 0.5)
