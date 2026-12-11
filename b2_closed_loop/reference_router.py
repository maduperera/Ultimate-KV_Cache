"""Reference implementation of the token-carrier router, copied verbatim from the original CPU router experiment
(`routing_matched_filter.py`, kept in git history at commit 4c5bd73). It is used only by test_b2.py as an independent check of
b2_index.SpectralIndex (the incremental GPU implementation must reproduce it to ~1e-6)."""
import torch

BS = 128


def quant_ri(spec):
    sc = torch.maximum(spec.real.abs().amax(-1, keepdim=True), spec.imag.abs().amax(-1, keepdim=True)) / 127.0 + 1e-12
    return torch.complex((spec.real / sc).round().clamp(-127, 127) * sc, (spec.imag / sc).round().clamp(-127, 127) * sc)


class Ctx:
    """per-context precomputation shared by all queries"""
    def __init__(self, ctx):
        self.N, self.D = ctx.shape[0], ctx.shape[2]
        self.T = self.N * BS
        self.blocks, self.Kt = ctx, ctx.reshape(self.T, self.D)
        self._cache = {}

    def get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def stats(self, tag, blocks):
        def f():
            return dict(mean=blocks.mean(1), sal=blocks[torch.arange(self.N), blocks.norm(dim=-1).argmax(-1)],
                        mn=blocks.amin(1), mx=blocks.amax(1))
        return self.get(("stats", tag), f)

    def pages(self, tag, blocks):
        def f():
            p = blocks.reshape(self.N * 4, BS // 4, self.D)
            return p.amin(1), p.amax(1)
        return self.get(("pages", tag), f)

    def spec_tok(self, tag, Kt):
        return self.get(("spec", tag), lambda: torch.fft.rfft(Kt, dim=0))

    def sink_dirs(self, r):
        def f():
            idx = self.Kt.norm(dim=1).topk(max(8, int(0.01 * self.T))).indices
            return torch.linalg.svd(self.Kt[idx], full_matrices=False)[2][:r].T
        return self.get(("sink", r), f)


def token_filter(c, tag, Kt, Q, M, quant=True):
    S = c.spec_tok(tag, Kt)[:M]
    if quant:
        S = c.get(("q", tag, M), lambda: quant_ri(S))
    A = torch.einsum("fd,hd->hf", S, Q.to(torch.complex64))
    full = torch.zeros(Q.shape[0], c.T // 2 + 1, dtype=torch.complex64)
    full[:, :M] = A
    ell = torch.fft.irfft(full, n=c.T, dim=1)                                      # matched-filter demodulation of the logit sequence
    return ell.reshape(Q.shape[0], c.N, BS).amax(-1).amax(0)
