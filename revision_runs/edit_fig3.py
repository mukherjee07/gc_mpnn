#!/usr/bin/env python
# coding: utf-8
"""
Revised Figure 3 (own correction and Comment 3.1): the workflow schematic is a raster exported
from OmniGraffle, without an editable source, so three text blocks are replaced in the image:
  - "1050 polymers (~3400 samples for 6 gases)"  ->  715 polymers and 3,454 samples
  - the Step 1 box no longer mentions 5-fold cross-validation (the search uses an inner LOGO)
  - Step 2 now repeats Step 1 for each of the N gases (each held out as the test gas in turn)
The rest of the image is unchanged. Text is set in Helvetica at the size of the original.

Usage:  python edit_fig3.py --pdf <manuscript/Figure_3.pdf> --out <revision_results/figures/Figure_3_revised>
"""
import argparse
import os
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

FONT = '/System/Library/Fonts/Helvetica.ttc'
SIZE = 36          # cap height 26 px, as measured on the original text
PITCH = 42         # line spacing of the original text (px)

# (region to clear, text lines, x centre, top of the first line, pitch)
EDITS = [
    ((318, 426, 692, 514), ['715 polymers (3,454', 'samples for 6 gases)'], 505, 432, PITCH),
    ((1180, 98, 1412, 542), ['Gas 1 to N –', '1 in an inner', 'LOGO for', 'hyperparam', 'eter opt.', 'using mean',
                             'MSE of', 'validation', 'gas species'], 1296, 129, 43),
    ((806, 742, 1766, 847), ['Step 2: Repeat step 1 for each of the N gases to find the',
                             'optimum hyperparameters for each out-of-training gas'], 1286, 759, PITCH),
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pdf', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['pdfimages', '-png', a.pdf, os.path.join(tmp, 'img')], check=True)
        rgb = Image.open(os.path.join(tmp, 'img-000.png')).convert('RGB')
        alpha = Image.open(os.path.join(tmp, 'img-001.png')).convert('L')
    im = Image.new('RGB', rgb.size, 'white')
    im.paste(rgb, mask=alpha)
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, SIZE, index=0)
    for box, lines, cx, top, pitch in EDITS:
        draw.rectangle(box, fill='white')
        for i, line in enumerate(lines):
            # 'ma' = horizontally centred, anchored at the ascender line
            draw.text((cx, top + i * pitch - 8), line, font=font, fill='black', anchor='ma')
        w = max(draw.textlength(l, font=font) for l in lines)
        assert w <= box[2] - box[0] - 4, (lines, w, box)
    im.save(a.out + '.png')
    im.save(a.out + '.pdf', 'PDF', resolution=144.0)
    print('wrote', a.out + '.png/.pdf', im.size)


if __name__ == '__main__':
    main()
