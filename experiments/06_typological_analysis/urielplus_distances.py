#!/usr/bin/env python3
"""URIEL+ distances to Nheengatu, following the pipeline in the official demo.py.

Needs Python 3.10-3.11. Two data files are missing from the PyPI package and
integrate_databases fails on Grambank without them.

    /opt/homebrew/opt/python@3.10/bin/python3.10 -m venv .venv-urielplus
    .venv-urielplus/bin/pip install urielplus
    CSVS=$(.venv-urielplus/bin/python -c "import urielplus,os;print(os.path.join(os.path.dirname(urielplus.__file__),'database','urielplus_csvs'))")
    for f in duplicate_feature_sets.json resource_languages.json; do
      curl -sfL "https://raw.githubusercontent.com/LeeLanguageLab/URIELPlus/main/urielplus/database/urielplus_csvs/$f" -o "$CSVS/$f"
    done
    .venv-urielplus/bin/python urielplus_distances.py

Pass --all to integrate all six databases as demo.py does. GLOTTOLOG makes that
slow: it adds the language and dialect codes from dialects.csv to the 7,970
already present, then recomputes every phylogeny, geocoord and script vector.
"""

import sys
from urielplus import urielplus

TARGET = ("nheengatu", "nhen1239")
SOURCES = [("portuguese", "port1283"), ("spanish", "stan1288"),
           ("tupinamba", "tupi1273"), ("guarani_py", "para1311")]
DISTANCES = ["genetic", "syntactic", "geographic", "featural",
             "inventory", "phonological"]


def table(u):
    print(f"\n{'='*80}\nURIEL+ distances to {TARGET[0]} ({TARGET[1]})\n{'='*80}")
    print(f'{"distance":14s}' + ''.join(f'{n[:12]:>16s}' for n, _ in SOURCES))
    print('-' * 80)
    for dist in DISTANCES:
        row = f"{dist:14s}"
        for _, code in SOURCES:
            try:
                v = u.new_distance(dist, code, TARGET[1])
                row += f"{v:>16.4f}" if isinstance(v, (int, float)) else f"{str(v)[:14]:>16s}"
            except SystemExit:
                row += f'{"n/a":>16s}'
            except Exception as e:
                row += f'{type(e).__name__[:14]:>16s}'
        print(row)


def main():
    u = urielplus.URIELPlus()
    u.query_yes_no = lambda *a, **k: True

    print(f"metric={u.get_distance_metric()}  aggregation={u.get_aggregation()}  "
          f"fill_with_base_lang={u.get_fill_with_base_lang()}")

    print("\n[1/4] reset")
    u.reset()
    print("[2/4] set_cache")
    u.set_cache(True)

    if "--all" in sys.argv:
        print("[3/4] integrate_databases (all six)")
        u.integrate_databases()
    else:
        print("[3/4] integrate_custom_databases: GRAMBANK, UPDATED_SAPHON")
        u.integrate_custom_databases("GRAMBANK", "UPDATED_SAPHON")

    print("[4/4] softimpute_imputation")
    u.softimpute_imputation()

    table(u)


if __name__ == "__main__":
    main()
