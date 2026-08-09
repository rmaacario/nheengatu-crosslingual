#!/usr/bin/env python3
"""Official URIEL distances. Unlike compare_por_yrl.py, which uses cosine over
feature vectors, lang2vec.distance() reads URIEL's precomputed matrices.

    python3 -m venv l2v
    ./l2v/bin/pip install "setuptools<81"
    ./l2v/bin/pip install git+https://github.com/antonisa/lang2vec.git
    ./l2v/bin/python uriel_official_distances.py
"""

import lang2vec.lang2vec as l2v

DISTANCES = ["genetic", "syntactic", "featural", "phonological",
             "inventory", "geographic"]
PAIRS = [("por", "yrl"), ("spa", "yrl"), ("grn", "yrl"),
         ("tpn", "yrl"), ("por", "spa")]
SYNTAX_SOURCES = ["syntax_wals", "syntax_sswl", "syntax_ethnologue"]


def fmt(vals):
    return "[" + ", ".join(f"{v:.4f}" for v in sorted(vals)) + "]"


def observed(lg, sources):
    n = 0
    for fs in sources:
        try:
            n += sum(1 for x in l2v.get_features(lg, fs, header=False)[lg] if x != "--")
        except Exception:
            return None
    return n


def table():
    print(f'{"pair":12s}' + ''.join(f'{d[:11]:>13s}' for d in DISTANCES))
    print('-' * (12 + 13 * len(DISTANCES)))
    for a, b in PAIRS:
        row = f'{a}-{b:8s}'
        for d in DISTANCES:
            try:
                row += f'{l2v.distance(d, a, b):>13.4f}'
            except Exception:
                row += f'{"n/a":>13s}'
        print(row)


def coverage():
    print('\nObserved features ("--" means absent):')
    for fs in SYNTAX_SOURCES + ["phonology_wals"]:
        row = f'  {fs:20s}'
        for lg in ['por', 'spa', 'grn', 'yrl']:
            v = l2v.get_features(lg, fs, header=False)[lg]
            row += f'  {lg}={sum(1 for x in v if x != "--")}/{len(v)}'
        print(row)


def placeholder_test():
    empty = []
    for lg in l2v.DISTANCE_LANGUAGES:
        if observed(lg, SYNTAX_SOURCES) == 0:
            empty.append(lg)
        if len(empty) >= 12:
            break

    print(f'\nLanguages with an empty syntax vector: {" ".join(empty)}')
    for src in ['por', 'spa']:
        vals = {round(float(l2v.distance("syntactic", src, lg)), 4) for lg in empty}
        yrl = float(l2v.distance("syntactic", src, "yrl"))
        verdict = "PLACEHOLDER" if len(vals) == 1 and round(yrl, 4) in vals else "varies"
        print(f'  syntactic {src} -> those: {fmt(vals)}   {src}-yrl: {yrl:.4f}   {verdict}')

    print('\nSame check on the other distances (por as source):')
    for d in ['featural', 'phonological', 'inventory', 'genetic', 'geographic']:
        vals = {round(float(l2v.distance(d, 'por', lg)), 4) for lg in empty[:6]}
        print(f'  {d:13s} {fmt(vals)}   por-yrl = {float(l2v.distance(d, "por", "yrl")):.4f}')


def genetic_sanity_check():
    print('\nGenetic distances that should be low:')
    for a, b in [('grn', 'gug'), ('grn', 'yrl'), ('tpn', 'yrl'), ('por', 'spa')]:
        try:
            print(f'  {a}-{b}: {l2v.distance("genetic", a, b):.4f}')
        except Exception:
            print(f'  {a}-{b}: n/a')


if __name__ == "__main__":
    print("Official URIEL distances -- lang2vec.distance()\n")
    table()
    coverage()
    placeholder_test()
    genetic_sanity_check()
