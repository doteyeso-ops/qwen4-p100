#!/usr/bin/env python3
"""requant-engram-only.py — change ONE tensor of a dynamic (UD) GGUF, leave everything else alone.

Why this exists: passing `llama-quantize some_dynamic.gguf out.gguf IQ4_XS` does NOT keep the file's
existing per-tensor types. A UD recipe typically holds attention and SSM weights at q8_0, some
projections at bf16, token_embd at q5_K and output at q6_K. A bare ftype flattens all of them, which
can cost far more quality than the change you were trying to make (measured on Qwen4-35B-A3B:
tool-calling collapsed 4/4 -> 3/4 that way, and recovered when the types were pinned).

Usage:
    # 1. dry-run once; it prints every tensor's source type
    llama-quantize --dry-run --allow-requantize IN.gguf /tmp/x.gguf IQ4_XS 2>&1 | tee /tmp/tensors.log
    # 2. build the pinned command
    requant-engram-only.py /tmp/tensors.log IN.gguf OUT.gguf --tensor per_layer_token_embd.weight=q2_0
    # 3. run it
    bash quant-pinned.sh

Options:
    --ftype IQ4_XS     base ftype used for tensors you do not pin (default IQ4_XS)
    --tensor A=q2_0    pin a tensor (repeatable; name is used as a regex_search pattern)
    --map bf16=f16     remap a source type that is not a reliable --tensor-type target
"""
import argparse
import re

LINE = re.compile(r'^\[\s*\d+/\s*\d+\]\s+(\S+)\s+-.*?type\s*=\s*([A-Za-z0-9_]+)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--ftype', default='IQ4_XS')
    ap.add_argument('--tensor', action='append', default=[], help='name=type, repeatable')
    ap.add_argument('--map', action='append', default=['bf16=f16'], help='srctype=dsttype')
    ap.add_argument('--out', default='quant-pinned.sh')
    a = ap.parse_args()

    types = {}
    for line in open(a.log, encoding='utf-8', errors='replace'):
        m = LINE.match(line)
        if m and m.group(1) not in types:
            types[m.group(1)] = m.group(2)
    if not types:
        raise SystemExit('no tensor lines parsed - is this a llama-quantize log?')

    pins = {}
    for spec in a.tensor:
        name, _, tgt = spec.partition('=')
        if not tgt:
            raise SystemExit(f'bad --tensor {spec!r}, want name=type')
        pins[name] = tgt
    mapping = dict(m.split('=', 1) for m in a.map)

    parts, counts = [], {}
    for name, src in sorted(types.items()):
        if name in pins:
            tgt = pins[name]
        elif src.lower() == a.ftype.lower():
            continue
        else:
            tgt = mapping.get(src.lower(), src.lower())
        parts.append(f'{name}={tgt}')
        counts[f'{src}->{tgt}'] = counts.get(f'{src}->{tgt}', 0) + 1

    with open(a.out, 'w') as f:
        f.write('#!/bin/bash\nset -u\n')
        f.write('llama-quantize --allow-requantize \\\n')
        for p in parts:
            f.write("  --tensor-type '%s' \\\n" % p)
        f.write("  '%s' '%s' %s\n" % (a.src, a.dst, a.ftype))

    print(f'{len(types)} tensors parsed, {len(parts)} pinned, wrote {a.out}')
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f'  {k}: {v}')


if __name__ == '__main__':
    main()
