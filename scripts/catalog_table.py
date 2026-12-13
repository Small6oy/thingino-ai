#!/usr/bin/env python3
"""Print (or --check / --write) the model table in docs/training-guide.md from models/catalog.json.

The table sits between <!-- catalog:begin --> and <!-- catalog:end -->; edit the catalog, not the table.
    scripts/catalog_table.py            print the table
    scripts/catalog_table.py --check    exit 1 if the guide is stale
    scripts/catalog_table.py --write    rewrite the guide's table
"""
import json, os, re, sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
guide = os.path.join(root, 'docs', 'training-guide.md')
order = {'default': 0, 'candidate': 1, 'experimental': 2, 'deprecated': 3}


def table():
    ms = json.load(open(os.path.join(root, 'models', 'catalog.json')))['models']
    ms = [m for m in ms if m.get('task') == 'detect' and m.get('status') != 'deprecated']
    ms.sort(key=lambda m: (order.get(m.get('status'), 9), m['soc'][0] if m.get('soc') else '', m['id']))
    rows = ['| Status | SoC | Runtime | Input | Size | Catalog id |', '|---|---|---|---|---|---|']
    for m in ms:
        rows.append('| %s | %s | %s | %s | %.1f MB | `%s` |' % (
            m.get('status', '?'), ' + '.join(m.get('soc', [])), m.get('runtime', '?'),
            m.get('input', '?'), m.get('bytes', 0) / 1e6, m['id']))
    return '\n'.join(rows)


def main():
    t = table()
    if len(sys.argv) < 2:
        print(t)
        return
    s = open(guide).read()
    new = re.sub(r'(<!-- catalog:begin -->\n).*?(\n<!-- catalog:end -->)',
                 lambda m: m.group(1) + t + m.group(2), s, flags=re.S)
    if sys.argv[1] == '--check':
        sys.exit(0 if new == s else (print('docs/training-guide.md is stale: run scripts/catalog_table.py --write') or 1))
    open(guide, 'w').write(new)


main()
