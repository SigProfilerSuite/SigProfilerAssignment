"""Smoke tests for the plots written by cosmic_fit, denovo_fit and decompose_fit (make_plots=True).

They check that each PDF exists, is not empty and has the expected number of pages; they do not
compare images. Inputs are the noise-free dummy mixtures of test_decomposition_files.py. The COSMIC
plot templates are cached in a temporary folder passed as `volume`, so nothing is written into the
package folder. No genome reference is required.

Run with: pytest tests/test_decomposition_plots_files.py -v
"""
import contextlib
import io
import os

import pandas as pd
import pytest
from pypdf import PdfReader

from SigProfilerAssignment import Analyzer as Analyze
from test_decomposition_files import (
    CONTEXT_CASES,
    REF_SBS96,
    _context_inputs,
    _dummy_denovo_signatures,
    _dummy_samples,
)


def _plot_run(fn, output, volume, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        fn(output=str(output), make_plots=True, export_probabilities=False, cpu=1, volume=str(volume),
           **kwargs)
    return output


def _pages(path):
    assert os.path.getsize(path) > 0, path
    return len(PdfReader(str(path)).pages)


@pytest.fixture(scope="module")
def volume(tmp_path_factory):
    return tmp_path_factory.mktemp("spa_volume")


@pytest.fixture(scope="module")
def sbs96_inputs(tmp_path_factory):
    d = tmp_path_factory.mktemp("plot_inputs")
    samples, denovo = d / "samples.txt", d / "denovo.txt"
    _dummy_samples().to_csv(samples, sep="\t")
    _dummy_denovo_signatures().to_csv(denovo, sep="\t")
    return {"samples": str(samples), "denovo": str(denovo)}


# ─── SBS96 in the three modes ──────────────────────────────────────────────

class TestSBS96Plots:
    def test_cosmic_fit(self, sbs96_inputs, volume, tmp_path):
        out = _plot_run(Analyze.cosmic_fit, tmp_path, volume, samples=sbs96_inputs["samples"])
        solution = out / "Assignment_Solution"
        n_reference = pd.read_csv(REF_SBS96, sep="\t", index_col=0).shape[1]
        assert _pages(solution / "Signatures" / "SBS_96_plots_Assignment_Solution.pdf") == n_reference
        assert _pages(solution / "Activities" / "Assignment_Solution_Activity_Plots.pdf") == 1
        assert _pages(solution / "Activities" / "Assignment_Solution_TMB_plot.pdf") == 1

    def test_denovo_fit(self, sbs96_inputs, volume, tmp_path):
        out = _plot_run(Analyze.denovo_fit, tmp_path, volume, samples=sbs96_inputs["samples"],
                        signatures=sbs96_inputs["denovo"])
        solution = out / "De_Novo_Solution"
        assert _pages(solution / "Signatures" / "SBS_96_plots_De_Novo.pdf") == 2
        assert _pages(solution / "Activities" / "De_Novo_Activity_Plots.pdf") == 1
        assert _pages(solution / "Activities" / "De_Novo_TMB_plot.pdf") == 1

    def test_decompose_fit(self, sbs96_inputs, volume, tmp_path):
        out = _plot_run(Analyze.decompose_fit, tmp_path, volume, samples=sbs96_inputs["samples"],
                        signatures=sbs96_inputs["denovo"])
        solution = out / "Decompose_Solution"
        # one decomposition page per de novo signature; SBS1, SBS5 and SBS13 after decomposition
        assert _pages(solution / "SBS96_Decomposition_Plots.pdf") == 2
        assert _pages(solution / "Signatures" / "SBS_96_plots_Decompose_Solution.pdf") == 3
        assert _pages(solution / "Activities" / "Decompose_Solution_Activity_Plots.pdf") == 1
        assert _pages(solution / "Activities" / "Decompose_Solution_TMB_plot.pdf") == 1

    def test_templates_cached_in_volume(self, sbs96_inputs, volume, tmp_path):
        _plot_run(Analyze.decompose_fit, tmp_path, volume, samples=sbs96_inputs["samples"],
                  signatures=sbs96_inputs["denovo"])
        assert os.path.getsize(volume / "CosmicTemplates" / "COSMIC_v3.6_SBS_GRCh37.json") > 0


# ─── decompose_fit plots for the other contexts ──────────────────────────────────────────────

CONTEXT_PLOTS = {
    "DBS78": ("DBS78_Decomposition_Plots.pdf", "DBS_78_plots_Decompose_Solution.pdf"),
    "ID83": ("ID83_Decomposition_Plots.pdf", "ID_83_plots_Decompose_Solution.pdf"),
    "CNV48": ("CNV_Decomposition_Plots.pdf", "CNV_48_plots_Decompose_Solution.pdf"),
    "SV32": ("SV_Decomposition_Plots.pdf", "SV_32_plots_Decompose_Solution.pdf"),
}


class TestOtherContextPlots:
    @pytest.mark.parametrize("label", sorted(CONTEXT_PLOTS))
    def test_decompose_fit(self, label, volume, tmp_path):
        case = CONTEXT_CASES[label]
        _, samples, denovo = _context_inputs(tmp_path, case["reference"], case["names"], label)
        out = _plot_run(Analyze.decompose_fit, tmp_path / "out", volume, samples=samples, signatures=denovo,
                        genome_build=case["genome_build"])
        solution = out / "Decompose_Solution"
        decomposition, signatures = CONTEXT_PLOTS[label]
        assert _pages(solution / decomposition) == 2
        assert _pages(solution / "Signatures" / signatures) == 3
        assert _pages(solution / "Activities" / "Decompose_Solution_Activity_Plots.pdf") == 1
        assert _pages(solution / "Activities" / "Decompose_Solution_TMB_plot.pdf") == 1


# ─── sample reconstruction plots (cosmic_fit, SBS96) ──────────────────────────────────────────────

class TestSampleReconstructionPlots:
    SAMPLES = ["S1", "S2", "S3"]

    def _run(self, sbs96_inputs, volume, output, kind):
        _plot_run(Analyze.cosmic_fit, output, volume, samples=sbs96_inputs["samples"],
                  sample_reconstruction_plots=kind)
        return output / "Assignment_Solution" / "Activities" / "SampleReconstruction"

    def test_pdf(self, sbs96_inputs, volume, tmp_path):
        folder = self._run(sbs96_inputs, volume, tmp_path, "pdf")
        assert _pages(folder / "Reconstructed_Sample_Plots_96.pdf") == len(self.SAMPLES)
        assert not (folder / "WebPNGs").exists()

    def test_png(self, sbs96_inputs, volume, tmp_path):
        folder = self._run(sbs96_inputs, volume, tmp_path, "png")
        assert sorted(os.listdir(folder / "WebPNGs")) == [s + ".png" for s in self.SAMPLES]
        assert not (folder / "Reconstructed_Sample_Plots_96.pdf").exists()

    def test_both(self, sbs96_inputs, volume, tmp_path):
        folder = self._run(sbs96_inputs, volume, tmp_path, "both")
        assert _pages(folder / "Reconstructed_Sample_Plots_96.pdf") == len(self.SAMPLES)
        for sample in self.SAMPLES:
            assert os.path.getsize(folder / "WebPNGs" / (sample + ".png")) > 0

    def test_run_completes(self, sbs96_inputs, volume, tmp_path):
        self._run(sbs96_inputs, volume, tmp_path, "pdf")
        with open(tmp_path / "JOB_METADATA_SPA.txt") as fh:
            assert "Assignment of mutational signatures completed successfully!" in fh.read()
