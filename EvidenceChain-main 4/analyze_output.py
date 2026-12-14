import json
from pathlib import Path
from collections import Counter

syms_path = Path('workspace/polkadot/docs/polkadot_symbols.jsonl')
syms = [json.loads(l) for l in syms_path.read_text().splitlines() if l.strip()]
code_only = [s for s in syms if s.get('rule_id','').startswith('CODE_ONLY::')]
unc = [s for s in code_only if not s.get('structural_relevance')]

# Show all with raw_value (these have extractable data)
with_val = [s for s in unc if s.get('raw_value') is not None]
print(f'=== Unconfirmed CODE_ONLY with raw_value ({len(with_val)}) ===')
for s in sorted(with_val, key=lambda x: x.get('symbol','')):
    fparts = s.get('file','').replace('\\', '/').split('/')
    short_f = '/'.join(fparts[-2:]) if len(fparts) >= 2 else s.get('file','')
    print(f'  {s["symbol"]:45s} val={str(s["raw_value"]):20s} {short_f}')

print()
# Check pallet distribution
pallet_counts = Counter()
for s in code_only:
    fpath = s.get('file','').replace('\\', '/')
    parts = fpath.split('/')
    found = False
    for i, p in enumerate(parts):
        if p in ('frame', 'pallets') and i+1 < len(parts):
            pallet_counts[parts[i+1]] += 1
            found = True
            break
    if not found:
        # Try to find pallet name from path
        for i, p in enumerate(parts):
            if p == 'src' and i > 0:
                pallet_counts[parts[i-1]] += 1
                found = True
                break
    if not found:
        pallet_counts['other'] += 1

print('=== Pallet distribution of CODE_ONLY ===')
for pallet, count in sorted(pallet_counts.items(), key=lambda x: -x[1])[:20]:
    print(f'  {pallet:35s}: {count}')

print()
# Show symbols with NO raw_value (storage items - no default value)
no_val = [s for s in code_only if s.get('raw_value') is None]
print(f'=== CODE_ONLY storage items (no raw_value) ({len(no_val)}) - sample ===')
for s in sorted(no_val, key=lambda x: x.get('symbol',''))[:30]:
    fparts = s.get('file','').replace('\\', '/').split('/')
    short_f = '/'.join(fparts[-2:]) if len(fparts) >= 2 else s.get('file','')
    print(f'  {s["symbol"]:45s} {short_f}')
