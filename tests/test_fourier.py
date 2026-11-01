import math
import torch
from src.analysis.fourier import (embedding_spectrum, fft1d, frequency_energy, ifft1d, make_fourier_basis,
                                  remove_numeric_frequencies)

P = 113


def test_basis_orthonormal_and_layout():
    B = make_fourier_basis(P, dtype=torch.float64)
    assert B.shape == (P, P)
    assert torch.allclose(B @ B.T, torch.eye(P, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(B[0], torch.full((P,), 1 / math.sqrt(P), dtype=torch.float64))
    x = torch.arange(P, dtype=torch.float64)
    c = torch.cos(2 * math.pi * 7 * x / P); s = torch.sin(2 * math.pi * 7 * x / P)
    assert torch.allclose(B[13], c / c.norm()) and torch.allclose(B[14], s / s.norm())


def test_roundtrip_reconstruction():
    B = make_fourier_basis(P, dtype=torch.float64)
    x = torch.randn(10, P, dtype=torch.float64)
    assert torch.allclose(ifft1d(fft1d(x, B), B), x, atol=1e-12)
    E = torch.randn(P, 17, dtype=torch.float64)
    assert torch.allclose(B.T @ (B @ E), E, atol=1e-12)


def test_energy_matches_complex_dft_conjugate_pairs():
    B = make_fourier_basis(P, dtype=torch.float64)
    E = torch.randn(P, 9, dtype=torch.float64)
    dc, e = frequency_energy(E, B)
    X = torch.fft.fft(E, dim=0)
    for k in (1, 5, 56):
        expected = (X[k].abs().pow(2).sum() + X[P - k].abs().pow(2).sum()) / P  # pair (k, p-k) combined
        assert torch.allclose(e[k - 1], expected, atol=1e-9)
    assert torch.allclose(dc, X[0].abs().pow(2).sum() / P, atol=1e-9)
    assert torch.allclose(dc + e.sum(), E.pow(2).sum(), atol=1e-9)  # Parseval


def test_spectrum_concentration_scale_and_dc_invariance():
    x = torch.arange(P, dtype=torch.float64)
    E = torch.stack([torch.cos(2 * math.pi * 5 * x / P + ph) for ph in (0, 1, 2)], 1)
    B = make_fourier_basis(P, dtype=torch.float64)
    s = embedding_spectrum(E, B)
    assert s["dominant"] == 5 and s["top1"] > 0.999 and s["eff_n"] < 1.01
    s2 = embedding_spectrum(7.5 * E + 100.0, B)  # rescale + DC offset must not change the normalized spectrum
    assert torch.allclose(s["frac"], s2["frac"], atol=1e-9)
    noise = embedding_spectrum(torch.randn(P, 4000, dtype=torch.float64), B)
    assert noise["eff_n"] > 45 and noise["top1"] < 0.05  # unstructured -> spread out


def test_remove_frequencies_real_and_selective():
    B = make_fourier_basis(P, dtype=torch.float64)
    E = torch.randn(P + 1, 6, dtype=torch.float64)
    out = remove_numeric_frequencies(E, [], B, p=P)
    assert torch.equal(out, E)  # nothing ablated -> unchanged
    out = remove_numeric_frequencies(E, [3, 9], B, p=P)
    assert out.dtype == E.dtype and torch.isfinite(out).all()
    assert torch.equal(out[P], E[P])  # '=' row untouched
    _, e = frequency_energy(out[:P], B)
    assert e[2] < 1e-20 and e[8] < 1e-20 and torch.allclose(e[0], frequency_energy(E[:P], B)[1][0])
    # idempotent
    assert torch.allclose(remove_numeric_frequencies(out, [3, 9], B, p=P), out, atol=1e-12)


def test_remove_all_components():
    B = make_fourier_basis(P, dtype=torch.float64)
    E = torch.randn(P + 1, 6, dtype=torch.float64)
    nodc = remove_numeric_frequencies(E, range(1, P // 2 + 1), B, p=P)
    assert torch.allclose(nodc[:P], E[:P].mean(0, keepdim=True).expand(P, -1), atol=1e-12)  # only DC survives
    zero = remove_numeric_frequencies(E, range(1, P // 2 + 1), B, remove_dc=True, p=P)
    assert zero[:P].abs().max() < 1e-12
