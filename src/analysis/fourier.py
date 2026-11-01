"""Fourier tools on the numeric-token axis (Z_p), following the reference basis of Nanda et al.

Basis convention (reference `make_fourier_basis`): row 0 is the constant 1/sqrt(p); rows 2k-1 and 2k
(k = 1..(p-1)/2) are unit-norm cos(2*pi*k*x/p) and sin(2*pi*k*x/p). Only odd p is supported (the reference
code mishandles even p). The basis is real and orthonormal, so no complex arithmetic or conjugate-pair
bookkeeping is needed: the energy of frequency k is |cos-coef|^2 + |sin-coef|^2, which equals the combined
energy of the conjugate pair (k, p-k) of the complex DFT.
"""
import math
import torch


def make_fourier_basis(p, device="cpu", dtype=torch.float32):
    assert p % 2 == 1, "only odd p is supported"
    x = torch.arange(p, dtype=torch.float64)
    rows = [torch.ones(p, dtype=torch.float64) / math.sqrt(p)]
    for k in range(1, p // 2 + 1):
        for fn in (torch.cos, torch.sin):
            r = fn(2 * math.pi * k * x / p)
            rows.append(r / r.norm())
    return torch.stack(rows).to(device=device, dtype=dtype)


def n_freqs(p):
    return p // 2


def cos_index(k):
    return 2 * k - 1


def sin_index(k):
    return 2 * k


def fft1d(x, basis):
    """Coefficients of the last axis (length p) in the real Fourier basis."""
    return x @ basis.T


def ifft1d(coefs, basis):
    return coefs @ basis


def frequency_energy(embed_numeric, basis):
    """embed_numeric [p, d]. Returns (dc_energy, energy[k-1] for k=1..p//2): squared norms of the
    cos/sin coefficient rows summed over the model dimension."""
    coefs = basis @ embed_numeric  # [p, d]
    e = coefs.pow(2).sum(-1)
    return e[0], e[1::2] + e[2::2]


def embedding_spectrum(embed_numeric, basis):
    """Normalized spectrum of the numeric token embedding along the token axis.

    The DC component is excluded from the normalization: frac[k-1] = energy_k / sum_{k>=1} energy_k, so the
    result is invariant to the overall weight scale and to the DC offset. Also returns the non-DC share of
    total energy for reference. Concentration metrics:
      top1 / top5 : energy fraction of the largest 1 / 5 frequencies
      eff_n       : exp(entropy) of the spectrum (effective number of frequencies; uniform -> p//2, one peak -> 1)
    """
    dc, e = frequency_energy(embed_numeric.double(), basis.double())
    total = e.sum()
    frac = e / total.clamp_min(1e-30)
    srt = frac.sort(descending=True).values
    ent = -(frac * frac.clamp_min(1e-30).log()).sum()
    return dict(frac=frac, energy=e, dc_energy=dc, nondc_share=total / (total + dc).clamp_min(1e-30),
                top1=srt[0], top5=srt[:5].sum(), eff_n=ent.exp(), dominant=int(frac.argmax()) + 1)


def remove_numeric_frequencies(embed, freqs, basis, remove_dc=False, p=None):
    """Project the given frequencies (and optionally DC) out of the first p rows of an embedding matrix
    [vocab, d] (extra rows, e.g. the '=' token, are untouched). Real-valued by construction."""
    p = p or basis.shape[0]
    idx = [0] if remove_dc else []
    for k in freqs:
        idx += [cos_index(int(k)), sin_index(int(k))]
    out = embed.clone()
    if idx:
        B = basis[idx].to(embed.dtype)
        out[:p] = embed[:p] - B.T @ (B @ embed[:p])
    return out
