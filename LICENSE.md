# Licences

## Data, and everything made from it: CC BY-NC 4.0

This repository contains material from, and derived from, the **FIR-Image-Action dataset**:

- Source: https://github.com/noahzhy/FIR-Image-Action-Dataset
- Licence: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0), https://creativecommons.org/licenses/by-nc/4.0/

What comes from the dataset here:

- Excerpts of four recordings inside `index.html`. Changes made: the empty-room background is subtracted, values are clipped and rounded to 8 bits, labels are grouped into three postures.
- The trained networks in `model/*.pt` and inside `index.html`.

These parts may be shared and adapted with credit, for non-commercial use only, under the same CC BY-NC 4.0 terms. They are provided without warranty.

If the dataset maintainers withdraw recordings (their takedown policy also covers derived samples), the matching excerpts must be removed from this repository too.

## Our own code: MIT

The scripts in `model/` and `page-src/`, and the page code in `index.html` (layout, styles, scripts, without the embedded data and networks):

Copyright (c) 2026 The Yövahti team

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
