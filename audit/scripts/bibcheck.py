import re
import sys

t = open(sys.argv[1], encoding="utf-8").read()
need = {"article": {"journal", "year", "volume", "pages"}, "inproceedings": {"booktitle", "year", "pages"},
        "book": {"publisher", "year"}, "misc": {"year"}}
for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", t, re.S):
    typ, key, body = m.groups()
    f = set(re.findall(r"\n\s*(\w+)\s*=", body))
    miss = need.get(typ, set()) - f
    print(f"{key:28s} {typ:14s} {'doi' if 'doi' in f else 'NO-DOI':7s} {'MISSING: ' + ','.join(sorted(miss)) if miss else ''}")
