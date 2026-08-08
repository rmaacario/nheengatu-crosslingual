#!/usr/bin/env python3
"""Nheengatu morpheme inventory, shared by Experiments 1 and 2.

Every entry is documented in a reference work. Affixes discovered by string
matching alone are excluded: substring overlap produces spurious candidates
such as -ára, which is the tail of -sara and -wara and is analysed as a
morpheme by neither source.

Sources
  C  Cruz, Aline da (2011). Fonologia e Gramática do Nheengatú. LOT.
  A  Ávila, Marcel Twardowsky (2021). Dicionário Nheengatu-Português.

Note on the plural: Cruz analyses itá as a particle with scope over the noun
phrase (her abbreviation list reads "PL plural (partícula)"); Ávila lists -itá
as a noun suffix. The corpus writes it attached, hyphenated and separate, which
follows from the disagreement. Both analyses are recorded in `contested`.
"""

# (name, kind, surface forms in the corpus, gloss, source, contested)
MORPHEMES = [
    ("itá",    "suffix", ("-itá", "-ita", "itá", "ita"),
     "plural", "C/A", True),
    ("sa(wa)", "suffix", ("sawa", "sá", "sa"),
     "event nominaliser", "C", False),
    ("sa(ra)", "suffix", ("sara",),
     "agentive nominaliser", "C", False),
    ("wara",   "suffix", ("wara", "wára", "waára"),
     "provenance deriver (DNP)", "C", False),
    ("wasú",   "suffix", ("wasú", "asú", "usú"),
     "augmentative", "A", False),
    ("arã",    "suffix", ("arã", "rã"),
     "prospective dative", "C", False),
    ("te",     "suffix", ("te", "té"),
     "focus (FOC)", "C", False),
    ("yu-",    "prefix", ("yu",),
     "reflexive/reciprocal (R/R)", "C", False),
    ("ta-",    "prefix", ("ta", "tau"),
     "3pl dynamic series A", "C", False),
]

# Excluded, with the reason. Kept explicit so the omission is auditable.
REJECTED = {
    "-ára":  "tail of -sara/-wara; no entry in Cruz or Ávila",
    "uy-":   "u- (3sg) + yu- (R/R), two morphemes conflated",
    "uyu-":  "same, with the vowel of the stem",
    "ma-":   "Ávila records an adverbial compositional element, not productive",
    "-wa":   "no independent entry; occurs inside -sawa/-wara",
    "-ra":   "no independent entry; occurs inside -sara/arã",
    "-ri":   "no independent entry",
}


# Where the root's final vowel coalesces with the affix's, a fixed-length strip
# loses the pair: kurumi + itá surfaces as kurumitá, and stripping "itá" leaves
# "kurum", which is not in the vocabulary. Restoring the elided vowel by rule
# recovers these but also admits pairs that are not plurals at all, so each
# candidate was checked against its aligned Portuguese and only the confirmed
# ones are listed here.
#
# Accepted, with the alignment that confirms them:
#   kurumi   -> kurumitá    "Nós somos meninos" / "os meninos foram tomar banho"
#   judisiai -> judisiaita  sãsũe judisiaita = "sanções judiciais"
#   miri     -> mirita      empresa mirita = "microempresas"
#   miri     -> miritá      TETÃMA MIRITÁ = "Municipais"
#
# Rejected, with the reason:
#   iapí       -> iapitá        "Nós ficamos bem" -- ia-pitá, 1pl prefix + verb
#   rupi       -> rupitá        "Tronco da árvore" -- a separate lexeme
#   yumusaárai -> yumusaáraita  heading "Do Desporto", singular -- lexicalised
#   supi       -> supitá        single occurrence, alignment inconclusive
COALESCED = {
    "itá": [("kurumi", "kurumitá"), ("judisiai", "judisiaita"),
            ("miri", "mirita"), ("miri", "miritá")],
}


def pairs_for(morpheme, vocab):
    """Root-derivative pairs for one MORPHEMES entry, present in `vocab`.

    Longest surface form first, so "istadu-ita" splits at "-ita" not "ita".
    Roots left with a stray hyphen are dropped. Pairs whose root vowel elided
    into the affix are added from COALESCED, which is hand-audited.
    """
    name, kind, forms, _, _, _ = morpheme
    seen, out = set(), []
    for root, word in COALESCED.get(name, []):
        if root in vocab and word in vocab:
            seen.add((root, word))
            out.append((root, word))
    for form in sorted(forms, key=len, reverse=True):
        for word in sorted(vocab):
            if kind == "suffix":
                if not word.endswith(form) or len(word) <= len(form) + 2:
                    continue
                root = word[:-len(form)]
            else:
                if not word.startswith(form) or len(word) <= len(form) + 2:
                    continue
                root = word[len(form):]
            if root not in vocab or root.startswith("-") or root.endswith("-"):
                continue
            if (root, word) in seen:
                continue
            seen.add((root, word))
            out.append((root, word))
    return out
