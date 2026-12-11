#!/usr/bin/env python3
"""pfcheck.py - register, LDS, occupancy and launch checks for the built pf_* blobs (gfx1151).

gfx1151 facts used: 40 CUs (20 WGPs), 2 SIMD32 per CU, 1536 VGPRs per SIMD lane for wave32
(LLVM GCNFeatures.td FeatureISAVersion11_5_1: Feature1536VGPRs), VGPR granule 24 (wave32, 1536),
max 16 waves per SIMD, LDS 64 KiB per workgroup and 128 KiB per WGP, kernarg slot 128 B
(main.asm KSLOT_KERNARG_STRIDE)."""
import json
import os
import struct
import sys

VGPR_FILE, GRANULE, MAXW = 1536, 24, 16
LDS_WGP = 131072


def main(out):
    man = json.load(open(os.path.join(out, 'src', 'pf_manifest.json')))
    bad = 0
    print('%-28s %5s %5s %6s %6s %5s %5s %7s %7s' % ('kernel', 'vgpr', 'sgpr', 'lds', 'code', 'w/SIMD', 'byLDS', 'gridWG', 'WG/CU'))
    for name, e in sorted(man.items()):
        blob = open(os.path.join(out, 'bin', name + '.bin'), 'rb').read()
        kd = blob[:64]
        rsrc1, rsrc2 = struct.unpack_from('<II', kd, 0x30)
        gran_v = (rsrc1 & 0x3F) + 1               # GRANULATED_WORKITEM_VGPR_COUNT (units of 8 for wave32 in the field)
        code = len(blob) - 256
        tg_en = (rsrc2 >> 7) & 1
        user_sgpr = (rsrc2 >> 1) & 0x1F
        vg = (e['vgpr'] + GRANULE - 1) // GRANULE * GRANULE
        w_v = min(MAXW, VGPR_FILE // vg)
        block = e['notes'].get('block', 128)
        waves_wg = max(1, block // 32)
        lds = e['lds']
        wg_wgp = LDS_WGP // lds if lds else 99
        w_l = min(MAXW, wg_wgp * waves_wg // 4) if lds else MAXW
        grid = e['notes'].get('grid_wg', '-')
        wgcu = '%.1f' % (grid / 40) if isinstance(grid, int) else 'C/40'
        ok = True
        if e['karg_size'] > 128:
            ok = False
        if not tg_en or user_sgpr != 2:
            ok = False
        if lds > 65536:
            ok = False
        if e['vgpr'] > 256:
            ok = False
        bad += not ok
        print('%-28s %5d %5d %6d %6d %5d %5d %7s %7s%s' % (name, e['vgpr'], e['sgpr'], lds, code, w_v, w_l, grid, wgcu,
                                                         '' if ok else '  <-- FAIL'))
    print('checks: %d kernels, %d failing (kernarg <= 128 B, TGID_X + 2 user SGPRs, LDS <= 64 KiB, VGPR <= 256)'
          % (len(man), bad))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main(sys.argv[1])
