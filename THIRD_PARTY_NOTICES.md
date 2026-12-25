# Third-party notices

UVI is distributed under the GNU General Public License v3 (see
`LICENSE`). The components below were adapted from permissively licensed
open-source projects; each project's license was verified from its
`LICENSE` file before use. Adapted code was rewritten to Shion's NumPy
style rather than vendored wholesale; the design and algorithmic
structure are credited here and in the adapted files.

| Project | License | What was adapted | Where |
|---|---|---|---|
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | MIT, Copyright (c) 2024 Andrej | Byte-level BPE design: adjacent-pair counting, most-frequent-pair merge training loop, rank-ordered merge application at encode time | `shion/bpe.py` |
| [karpathy/llama2.c](https://github.com/karpathy/llama2.c) | MIT, Copyright (c) 2023 Andrej | RoPE pattern: per-position cos/sin precomputation (`precompute_freqs_cis`) and pairwise rotation of Q/K (`apply_rotary_emb`), rewritten in NumPy with a hand-derived backward | `shion/model.py`, `shion/engine.py` |
| [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | MIT, Copyright (c) 2022 Andrej Karpathy | Learning-rate schedule shape: linear warmup then cosine decay to a floor (`get_lr`) | `shion/train.py` (`lr_at_step`) |

Written from scratch for Shion (no external source): gradient clipping,
validation split/evaluation, exact training-state save/resume, the
RoPE backward pass, checkpoint meta versioning, and all tests.

## MIT License

The MIT-licensed components above are subject to the following terms
(copyright holders as listed in the table):

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
