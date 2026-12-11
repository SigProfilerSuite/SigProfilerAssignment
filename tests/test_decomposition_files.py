"""Characterization tests for spa_analyze through the public Analyzer API
(cosmic_fit, denovo_fit, decompose_fit) with SBS96 matrix input.

Inputs are dummy matrices built inside the tests from the COSMIC v3.6 SBS96
reference shipped with the package (noise-free mixtures of SBS1, SBS5 and SBS13),
so no genome reference, network or real data is needed. Outputs go to tmp_path.
The tests lock the current behaviour on valid input: selected signatures,
activities (within +-2 mutations to tolerate platform rounding), mutation-burden
conservation, output files and finite mutation-type probabilities.
The VCF input tests use the small public VCFs tracked in the repository and need
the GRCh37 reference of SigProfilerMatrixGenerator (skipped when it is missing).

Run with: pytest tests/test_decomposition_files.py -v
"""
import contextlib
import inspect
import io
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import SigProfilerMatrixGenerator

import SigProfilerAssignment as spa
from SigProfilerAssignment import Analyzer as Analyze
from SigProfilerAssignment import decomposition as decomp

REF_SBS96 = os.path.join(
    os.path.dirname(spa.__file__),
    "data", "Reference_Signatures", "GRCh37", "COSMIC_v3.6_SBS_GRCh37.txt",
)
# Dummy samples: noise-free mixtures (mutations contributed by each signature).
MIXTURES = {
    "S1": {"SBS1": 1000, "SBS5": 2000, "SBS13": 500},
    "S2": {"SBS1": 300, "SBS5": 1500},
    "S3": {"SBS1": 800, "SBS5": 600, "SBS13": 1200},
}
TOLERANCE = 2  # mutations


def _cosmic():
    return pd.read_csv(REF_SBS96, sep="\t", index_col=0)


def _dummy_samples():
    cosmic = _cosmic()
    cols = {}
    for name, mix in MIXTURES.items():
        profile = sum(n * cosmic[sig] for sig, n in mix.items())
        cols[name] = np.round(profile).astype(int)
    samples = pd.DataFrame(cols, index=cosmic.index)
    samples.index.name = "MutationType"
    return samples


def _dummy_denovo_signatures():
    cosmic = _cosmic()
    sigs = pd.DataFrame(
        {"SBS96A": 0.6 * cosmic["SBS1"] + 0.4 * cosmic["SBS5"], "SBS96B": cosmic["SBS13"]},
        index=cosmic.index,
    )
    sigs.index.name = "MutationType"
    return sigs


def _run(fn, output, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        fn(output=str(output), make_plots=False, export_probabilities=True, cpu=1, **kwargs)
    return output


def _activities(output, solution, prefix):
    path = os.path.join(output, solution, "Activities", prefix + "_Activities.txt")
    return pd.read_csv(path, sep="\t", index_col=0)


def _assert_close(activities, expected):
    for sample, sigs in expected.items():
        active = activities.loc[sample]
        active = active[active != 0]
        assert set(active.index) == set(sigs), sample
        for sig, n in sigs.items():
            assert abs(active[sig] - n) <= TOLERANCE, (sample, sig, active[sig], n)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    d = tmp_path_factory.mktemp("spa_inputs")
    samples = _dummy_samples()
    samples_path = d / "samples.txt"
    samples.to_csv(samples_path, sep="\t")
    denovo_path = d / "denovo_signatures.txt"
    _dummy_denovo_signatures().to_csv(denovo_path, sep="\t")
    db = _cosmic()[["SBS1", "SBS5", "SBS13", "SBS2", "SBS40a"]]
    db_path = d / "custom_db_canonical.txt"
    db.to_csv(db_path, sep="\t")
    return {"samples": samples, "samples_path": str(samples_path),
            "denovo_path": str(denovo_path), "db_path": str(db_path)}


@pytest.fixture(scope="module")
def cosmic_run(inputs, tmp_path_factory):
    out = tmp_path_factory.mktemp("cosmic_fit")
    return _run(Analyze.cosmic_fit, out, samples=inputs["samples_path"])


@pytest.fixture(scope="module")
def denovo_run(inputs, tmp_path_factory):
    out = tmp_path_factory.mktemp("denovo_fit")
    return _run(Analyze.denovo_fit, out, samples=inputs["samples_path"],
                signatures=inputs["denovo_path"])


@pytest.fixture(scope="module")
def decompose_run(inputs, tmp_path_factory):
    out = tmp_path_factory.mktemp("decompose_fit")
    return _run(Analyze.decompose_fit, out, samples=inputs["samples_path"],
                signatures=inputs["denovo_path"])


# ─── cosmic_fit ──────────────────────────────────────────────

class TestCosmicFit:
    def test_recovers_dummy_mixtures(self, cosmic_run):
        acts = _activities(cosmic_run, "Assignment_Solution", "Assignment_Solution")
        _assert_close(acts, MIXTURES)

    def test_activities_conserve_mutation_burden(self, cosmic_run, inputs):
        acts = _activities(cosmic_run, "Assignment_Solution", "Assignment_Solution")
        burden = inputs["samples"].sum()
        assert (acts.sum(axis=1) == burden.loc[acts.index]).all()

    def test_writes_expected_files(self, cosmic_run):
        for rel in (
            "JOB_METADATA_SPA.txt",
            "Assignment_Solution/Activities/Assignment_Solution_Activities.txt",
            "Assignment_Solution/Activities/Decomposed_MutationType_Probabilities.txt",
            "Assignment_Solution/Signatures/Assignment_Solution_Signatures.txt",
            "Assignment_Solution/Solution_Stats/Assignment_Solution_Samples_Stats.txt",
            "Assignment_Solution/Solution_Stats/Assignment_Solution_Signature_Assignment_log.txt",
        ):
            assert os.path.isfile(os.path.join(cosmic_run, rel)), rel

    def test_probabilities_are_finite_and_sum_to_one(self, cosmic_run):
        path = os.path.join(cosmic_run, "Assignment_Solution", "Activities",
                            "Decomposed_MutationType_Probabilities.txt")
        probs = pd.read_csv(path, sep="\t")
        values = probs.drop(columns=["Sample Names", "MutationType"])
        assert np.isfinite(values.to_numpy()).all()
        assert np.allclose(values.sum(axis=1), 1.0)

    def test_does_not_change_the_global_random_state(self, inputs, tmp_path):
        # the assignment is deterministic and must not consume numbers from numpy's global RNG
        before = np.random.get_state()[1].copy()
        _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"])
        assert np.array_equal(np.random.get_state()[1], before)

    def test_dataframe_input_matches_file_input(self, cosmic_run, inputs, tmp_path):
        out = _run(Analyze.cosmic_fit, tmp_path / "df", samples=inputs["samples"])
        from_df = _activities(out, "Assignment_Solution", "Assignment_Solution")
        from_file = _activities(cosmic_run, "Assignment_Solution", "Assignment_Solution")
        pd.testing.assert_frame_equal(from_df, from_file)

    def test_custom_signature_database_in_canonical_order(self, inputs, tmp_path):
        out = _run(Analyze.cosmic_fit, tmp_path / "db", samples=inputs["samples_path"],
                   signature_database=inputs["db_path"])
        acts = _activities(out, "Assignment_Solution", "Assignment_Solution")
        _assert_close(acts, MIXTURES)


# ─── custom contexts with a user signature database ─────────────────────────────

def _custom_context_inputs(tmp_path, contexts, n_sigs=3, scale=1):
    """Dummy signatures (local seeded generator) over `contexts` and noise-free samples.
    `scale` multiplies the burdens so that wide contexts (e.g. 4608 rows) still have
    several mutations per context and integer rounding does not distort the profile."""
    rng = np.random.default_rng(0)
    names = ["SIG_%s" % chr(65 + k) for k in range(n_sigs)]
    sigs = pd.DataFrame(rng.dirichlet(np.full(len(contexts), 0.5), size=n_sigs).T,
                        index=contexts, columns=names)
    sigs.index.name = "MutationType"
    mixtures = {s: {k: n * scale for k, n in mix.items()} for s, mix in {
        "S1": {"SIG_A": 1500, "SIG_B": 700},
        "S2": {"SIG_B": 400, "SIG_C": 2200},
        "S3": {"SIG_A": 900, "SIG_B": 900, "SIG_C": 900}}.items()}
    samples = pd.DataFrame(
        {s: np.round(sum(n * sigs[k] for k, n in mix.items())).astype(int) for s, mix in mixtures.items()},
        index=contexts)
    samples.index.name = "MutationType"
    db_path, samples_path = tmp_path / "db.txt", tmp_path / "samples.txt"
    sigs.to_csv(db_path, sep="\t")
    samples.to_csv(samples_path, sep="\t")
    return str(samples_path), str(db_path), mixtures


class TestCustomContext:
    def test_sbs4608_with_custom_database_without_collapse(self, tmp_path):
        from sigProfilerPlotting import sigProfilerPlotting as sigPlot
        contexts = sigPlot.get_context_reference("4608")
        samples, db, mixtures = _custom_context_inputs(tmp_path, contexts, scale=100)
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=samples,
                   signature_database=db, collapse_to_SBS96=False)
        acts = _activities(out, "Assignment_Solution", "Assignment_Solution")
        for sample, sigs in mixtures.items():
            active = acts.loc[sample][acts.loc[sample] != 0]
            assert set(active.index) == set(sigs), sample
            for sig, n in sigs.items():
                assert abs(active[sig] - n) <= 0.005 * n, (sample, sig, active[sig], n)

    def test_arbitrary_context_with_custom_database_without_collapse(self, tmp_path):
        contexts = ["CTX%02d" % i for i in range(10)]
        samples, db, mixtures = _custom_context_inputs(tmp_path, contexts)
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=samples,
                   signature_database=db, collapse_to_SBS96=False)
        _assert_close(_activities(out, "Assignment_Solution", "Assignment_Solution"), mixtures)


# ─── collapse_to_SBS96 ──────────────────────────────────────────────

def _expand_sbs96(df96, context, counts):
    """Spread every SBS96 row over its extended-context rows (e.g. SBS288, SBS1536).
    counts=True splits integer counts exactly (collapsing gives back df96);
    counts=False splits probabilities evenly."""
    from sigProfilerPlotting import sigProfilerPlotting as sigPlot
    labels = sigPlot.get_context_reference(context)
    groups = {}
    for lab in labels:
        i, j = lab.index("["), lab.index("]")
        groups.setdefault(lab[i - 1:j + 2], []).append(lab)
    rows = {}
    for key, members in groups.items():
        k = len(members)
        for col in df96.columns:
            v = df96.loc[key, col]
            if counts:
                base, rem = divmod(int(v), k)
                parts = [base + (1 if n < rem else 0) for n in range(k)]
            else:
                parts = [v / k] * k
            for lab, part in zip(members, parts):
                rows.setdefault(lab, {})[col] = part
    out = pd.DataFrame.from_dict(rows, orient="index").loc[labels, list(df96.columns)]
    out.index.name = "MutationType"
    return out


class TestCollapseToSBS96:
    @pytest.mark.parametrize("context", ["288", "1536"])
    def test_extended_samples_collapse_to_the_sbs96_fit(self, context, cosmic_run, inputs, tmp_path):
        path = tmp_path / ("samples%s.txt" % context)
        _expand_sbs96(inputs["samples"], context, counts=True).to_csv(path, sep="\t")
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(path))
        expected = _activities(cosmic_run, "Assignment_Solution", "Assignment_Solution")
        pd.testing.assert_frame_equal(_activities(out, "Assignment_Solution", "Assignment_Solution"), expected)

    def test_decompose_sbs288_collapses_to_the_sbs96_fit(self, decompose_run, inputs, tmp_path):
        samples = tmp_path / "samples288.txt"
        denovo = tmp_path / "denovo288.txt"
        _expand_sbs96(inputs["samples"], "288", counts=True).to_csv(samples, sep="\t")
        _expand_sbs96(_dummy_denovo_signatures(), "288", counts=False).to_csv(denovo, sep="\t")
        out = _run(Analyze.decompose_fit, tmp_path / "out", samples=str(samples), signatures=str(denovo))
        expected = _activities(decompose_run, "Decompose_Solution", "Decompose_Solution")
        pd.testing.assert_frame_equal(_activities(out, "Decompose_Solution", "Decompose_Solution"), expected)

    # samples and database are collapsed separately, each from its own labels
    @pytest.mark.parametrize("context", ["288", "1536", "4608"])
    def test_extended_samples_and_custom_database_collapse_separately(self, context, inputs, tmp_path):
        samples, db = tmp_path / "samples.txt", tmp_path / "db.txt"
        _expand_sbs96(inputs["samples"], context, counts=True).to_csv(samples, sep="\t")
        _expand_sbs96(_cosmic()[["SBS1", "SBS5", "SBS13", "SBS2", "SBS40a"]], context, counts=False).to_csv(db, sep="\t")
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(samples), signature_database=str(db))
        _assert_close(_activities(out, "Assignment_Solution", "Assignment_Solution"), MIXTURES)

    # any SBS context of the form W[X>Y]Z collapses, not only SBS288 and SBS1536
    @pytest.mark.parametrize("context", ["384", "4608", "6144"])
    def test_other_extended_samples_collapse_to_the_sbs96_fit(self, context, cosmic_run, inputs, tmp_path):
        path = tmp_path / ("samples%s.txt" % context)
        _expand_sbs96(inputs["samples"], context, counts=True).to_csv(path, sep="\t")
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(path))
        expected = _activities(cosmic_run, "Assignment_Solution", "Assignment_Solution")
        pd.testing.assert_frame_equal(_activities(out, "Assignment_Solution", "Assignment_Solution"), expected)

    def test_sbs288_without_collapse_uses_the_packaged_v32_reference(self, inputs, tmp_path):
        path = tmp_path / "samples288.txt"
        _expand_sbs96(inputs["samples"], "288", counts=True).to_csv(path, sep="\t")
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(path), collapse_to_SBS96=False,
                   cosmic_version=3.2)
        acts = _activities(out, "Assignment_Solution", "Assignment_Solution")
        assert all(c.startswith("SBS288_Ref_") for c in acts.columns)
        assert (acts.sum(axis=1) == inputs["samples"].sum()).all()

    # SBS288 / SBS1536 have no packaged COSMIC reference (except SBS288 v3.2)
    @pytest.mark.parametrize("context,version", [("288", 3.6), ("1536", 3.6), ("1536", 3.2)])
    def test_extended_samples_without_reference_raise(self, context, version, inputs, tmp_path):
        path = tmp_path / ("samples%s.txt" % context)
        _expand_sbs96(inputs["samples"], context, counts=True).to_csv(path, sep="\t")
        expected = (r"^No COSMIC reference signatures are available for SBS{} \(cosmic_version {}\)\. SBS288 and "
                    r"SBS1536 inputs need a user-supplied signature_database; alternatively set "
                    r"collapse_to_SBS96=True to use the SBS96 COSMIC signatures\.$").format(context, version)
        with pytest.raises(ValueError, match=expected):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(path), collapse_to_SBS96=False,
                 cosmic_version=version)

    def test_decompose_with_sbs1536_custom_database_collapsed(self, inputs, tmp_path):
        db = tmp_path / "db1536.txt"
        _expand_sbs96(_cosmic()[["SBS1", "SBS5", "SBS13", "SBS2", "SBS40a"]], "1536", counts=False).to_csv(db, sep="\t")
        out = _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"],
                   signatures=inputs["denovo_path"], signature_database=str(db))
        table = pd.read_csv(os.path.join(out, "Decompose_Solution", "De_Novo_map_to_COSMIC_SBS96.csv"),
                            skipinitialspace=True)
        mapping = dict(zip(table.iloc[:, 0], table.iloc[:, 1]))
        assert mapping["Signature 96-SBS96A"] == "Signature SBS1 (60.00%) & Signature SBS5 (40.00%)"
        assert mapping["Signature 96-SBS96B"] == "Signature SBS13 (100.00%)"


# ─── collapse_to_SBS96 on contexts that cannot be collapsed ─────────────────────

def _run_capture(fn, output, **kwargs):
    """Like _run, but also returns what the run printed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(output=str(output), make_plots=False, export_probabilities=True, cpu=1, **kwargs)
    return output, buf.getvalue()


def _dummy_dbs_inputs(tmp_path):
    ref = pd.read_csv(REF_SBS96.replace("_SBS_", "_DBS_"), sep="\t", index_col=0)
    mixtures = {"S1": {"DBS2": 300, "DBS4": 200}, "S2": {"DBS2": 150, "DBS11": 250}}
    samples = pd.DataFrame(
        {s: np.round(sum(n * ref[k] for k, n in mix.items())).astype(int) for s, mix in mixtures.items()},
        index=ref.index)
    samples.index.name = "MutationType"
    denovo = pd.DataFrame({"DBS78A": 0.5 * ref["DBS2"] + 0.5 * ref["DBS4"]}, index=ref.index)
    denovo.index.name = "MutationType"
    samples_path, denovo_path = tmp_path / "dbs_samples.txt", tmp_path / "dbs_denovo.txt"
    samples.to_csv(samples_path, sep="\t")
    denovo.to_csv(denovo_path, sep="\t")
    return str(samples_path), str(denovo_path), mixtures


class TestZeroSamples:
    MESSAGE = ("Removed 1 sample(s) with no mutations (all counts are zero): S0. "
               "They are not included in the results.")

    def _samples_with_zero(self, inputs, tmp_path):
        samples = inputs["samples"].copy()
        samples.insert(1, "S0", 0)
        path = tmp_path / "samples_zero.txt"
        samples.to_csv(path, sep="\t")
        return str(path)

    @pytest.mark.parametrize("mode,solution,prefix", [
        ("cosmic_fit", "Assignment_Solution", "Assignment_Solution"),
        ("denovo_fit", "De_Novo_Solution", "De_Novo"),
        ("decompose_fit", "Decompose_Solution", "Decompose_Solution"),
    ])
    def test_zero_sample_is_removed_with_a_warning(self, inputs, tmp_path, mode, solution, prefix):
        kwargs = {} if mode == "cosmic_fit" else {"signatures": inputs["denovo_path"]}
        out, printed = _run_capture(getattr(Analyze, mode), tmp_path / "out",
                                    samples=self._samples_with_zero(inputs, tmp_path), **kwargs)
        assert self.MESSAGE in printed
        assert self.MESSAGE in open(os.path.join(out, "JOB_METADATA_SPA.txt")).read()
        acts = _activities(out, solution, prefix)
        assert "S0" not in acts.index
        assert set(acts.index) == {"S1", "S2", "S3"}

    def test_zero_sample_does_not_change_the_others(self, inputs, tmp_path):
        out = _run(Analyze.denovo_fit, tmp_path / "out", samples=self._samples_with_zero(inputs, tmp_path),
                   signatures=inputs["denovo_path"])
        _assert_close(_activities(out, "De_Novo_Solution", "De_Novo"), TestDenovoFit.EXPECTED)

    def test_all_zero_samples_raise(self, inputs, tmp_path):
        samples = inputs["samples"] * 0
        path = tmp_path / "all_zero.txt"
        samples.to_csv(path, sep="\t")
        with pytest.raises(ValueError, match="All input samples have no mutations"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(path))

class TestReferenceRecorded:
    # the metadata records the packaged COSMIC file actually used, with the effective and requested values
    def _metadata(self, out):
        return open(os.path.join(out, "JOB_METADATA_SPA.txt")).read()

    def test_dbs_version_reset_is_recorded(self, tmp_path):
        samples, _, _ = _dummy_dbs_inputs(tmp_path)
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=samples, cosmic_version=2)
        assert ("Reference signatures: COSMIC_v3.6_DBS_GRCh37.txt (cosmic_version 3.6, genome_build GRCh37; "
                "requested: cosmic_version 2, genome_build GRCh37).") in self._metadata(out)

    def test_genome_build_reset_is_recorded(self, inputs, tmp_path):
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"], genome_build="hg19")
        assert ("Reference signatures: COSMIC_v3.6_SBS_GRCh37.txt (cosmic_version 3.6, genome_build GRCh37; "
                "requested: cosmic_version 3.6, genome_build hg19).") in self._metadata(out)

    def test_decompose_fit_records_the_reference(self, inputs, tmp_path):
        out = _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"],
                   signatures=inputs["denovo_path"], genome_build="GRCh38", cosmic_version=3.4)
        assert ("Reference signatures: COSMIC_v3.4_SBS_GRCh38.txt (cosmic_version 3.4, genome_build GRCh38; "
                "requested: cosmic_version 3.4, genome_build GRCh38).") in self._metadata(out)

    def test_custom_database_records_no_cosmic_reference(self, inputs, tmp_path):
        db = tmp_path / "db3.txt"
        _cosmic()[["SBS1", "SBS5", "SBS13"]].to_csv(db, sep="\t")
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"], signature_database=str(db))
        assert "Reference signatures: COSMIC" not in self._metadata(out)

class TestCollapseNotApplicable:
    MESSAGE = ("collapse_to_SBS96=True only applies to SBS inputs with extended contexts "
               "(e.g. SBS288, SBS1536, SBS4608); ")

    def test_dbs78_with_default_collapse_runs_and_warns(self, tmp_path):
        samples, _, mixtures = _dummy_dbs_inputs(tmp_path)
        out, printed = _run_capture(Analyze.cosmic_fit, tmp_path / "out", samples=samples)
        warning = self.MESSAGE + "the input is DBS78, so it is analysed without collapsing."
        assert warning in printed
        assert warning in open(os.path.join(out, "JOB_METADATA_SPA.txt")).read()
        _assert_close(_activities(out, "Assignment_Solution", "Assignment_Solution"), mixtures)

    def test_decompose_dbs78_with_default_collapse_warns(self, tmp_path):
        samples, denovo, _ = _dummy_dbs_inputs(tmp_path)
        _, printed = _run_capture(Analyze.decompose_fit, tmp_path / "out", samples=samples, signatures=denovo)
        assert self.MESSAGE + "the input is DBS78, so it is analysed without collapsing." in printed

    def test_same_custom_context_with_collapse_runs_and_warns(self, tmp_path):
        # used to stop with "Signatures Database and Samples are of same context type ..."
        samples, db, mixtures = _custom_context_inputs(tmp_path, ["CTX%02d" % i for i in range(10)])
        out, printed = _run_capture(Analyze.cosmic_fit, tmp_path / "out", samples=samples, signature_database=db)
        assert (self.MESSAGE + "the input has 10 rows (mutation contexts), so it is analysed "
                "without collapsing.") in printed
        _assert_close(_activities(out, "Assignment_Solution", "Assignment_Solution"), mixtures)

    def test_sbs96_input_does_not_warn(self, inputs, tmp_path):
        _, printed = _run_capture(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"])
        assert "collapse_to_SBS96=True only applies" not in printed


# ─── signature rows are matched to the samples by label ─────────────────────────

def _shuffled(df, seed):
    return df.sample(frac=1, random_state=seed)


class TestSignatureRowAlignment:
    # signature matrices used to be used by row position
    DB_SIGS = ["SBS1", "SBS5", "SBS13", "SBS2", "SBS40a"]

    def test_cosmic_fit_shuffled_signature_database(self, inputs, tmp_path):
        db = tmp_path / "db_shuffled.txt"
        _shuffled(_cosmic()[self.DB_SIGS], 7).to_csv(db, sep="\t")
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"], signature_database=str(db))
        _assert_close(_activities(out, "Assignment_Solution", "Assignment_Solution"), MIXTURES)

    def test_denovo_fit_shuffled_signatures(self, denovo_run, inputs, tmp_path):
        sigs = tmp_path / "denovo_shuffled.txt"
        _shuffled(_dummy_denovo_signatures(), 3).to_csv(sigs, sep="\t")
        out = _run(Analyze.denovo_fit, tmp_path / "out", samples=inputs["samples_path"], signatures=str(sigs))
        pd.testing.assert_frame_equal(_activities(out, "De_Novo_Solution", "De_Novo"),
                                      _activities(denovo_run, "De_Novo_Solution", "De_Novo"))

    def test_decompose_fit_shuffled_signatures(self, decompose_run, inputs, tmp_path):
        sigs = tmp_path / "denovo_shuffled.txt"
        _shuffled(_dummy_denovo_signatures(), 3).to_csv(sigs, sep="\t")
        out = _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"], signatures=str(sigs))
        pd.testing.assert_frame_equal(_activities(out, "Decompose_Solution", "Decompose_Solution"),
                                      _activities(decompose_run, "Decompose_Solution", "Decompose_Solution"))

    def test_decompose_fit_shuffled_signature_database(self, inputs, tmp_path):
        db = tmp_path / "db_shuffled.txt"
        _shuffled(_cosmic()[self.DB_SIGS], 5).to_csv(db, sep="\t")
        out = _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"],
                   signatures=inputs["denovo_path"], signature_database=str(db))
        table = pd.read_csv(os.path.join(out, "Decompose_Solution", "De_Novo_map_to_COSMIC_SBS96.csv"),
                            skipinitialspace=True)
        assert dict(zip(table.iloc[:, 0], table.iloc[:, 1]))["Signature 96-SBS96A"] == \
            "Signature SBS1 (60.00%) & Signature SBS5 (40.00%)"

    def test_signature_database_with_duplicated_context_raises(self, inputs, tmp_path):
        db = _cosmic()[self.DB_SIGS].copy()
        db.index = [db.index[0]] + list(db.index[1:-1]) + [db.index[0]]
        path = tmp_path / "db_dup.txt"
        db.to_csv(path, sep="\t")
        with pytest.raises(ValueError, match=r"^signature_database has duplicated mutation contexts: A\[C>A\]A\. "
                                             r"Each mutation context must appear only once\.$"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"], signature_database=str(path))

    def test_signature_database_with_other_contexts_raises(self, inputs, tmp_path):
        db = _cosmic()[self.DB_SIGS].copy()
        db.index = list(db.index[:-1]) + ["X[C>A]A"]
        path = tmp_path / "db_other.txt"
        db.to_csv(path, sep="\t")
        with pytest.raises(ValueError, match=r"^signature_database and the input samples have different mutation "
                                             r"contexts \(missing in signature_database: T\[T>G\]T; not in the "
                                             r"samples: X\[C>A\]A\)\. Samples and signatures must have the same "
                                             r"mutation contexts\.$"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"], signature_database=str(path))

    def test_signatures_with_duplicated_context_raises(self, inputs, tmp_path):
        sigs = _dummy_denovo_signatures()
        sigs.index = [sigs.index[0]] + list(sigs.index[1:-1]) + [sigs.index[0]]
        path = tmp_path / "denovo_dup.txt"
        sigs.to_csv(path, sep="\t")
        with pytest.raises(ValueError, match=r"^The matrix passed in 'signatures' has duplicated mutation contexts: "
                                             r"A\[C>A\]A\. Each mutation context must appear only once\.$"):
            _run(Analyze.denovo_fit, tmp_path / "out", samples=inputs["samples_path"], signatures=str(path))

    def test_signatures_with_other_contexts_raises(self, inputs, tmp_path):
        sigs = _dummy_denovo_signatures()
        sigs.index = list(sigs.index[:-1]) + ["X[C>A]A"]
        path = tmp_path / "denovo_other.txt"
        sigs.to_csv(path, sep="\t")
        with pytest.raises(ValueError, match=r"^The matrix passed in 'signatures' and the input samples have "
                                             r"different mutation contexts \(missing in 'signatures': T\[T>G\]T; "
                                             r"not in the samples: X\[C>A\]A\)\. Samples and signatures must have "
                                             r"the same mutation contexts\.$"):
            _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"], signatures=str(path))


# ─── input validation ─────────────────────────────────

class TestInputValidation:
    def _samples_with(self, inputs, tmp_path, value, sample="S1", row=0, name="samples_bad.txt"):
        samples = inputs["samples"].astype(float)
        samples.loc[samples.index[row], sample] = value
        path = tmp_path / name
        samples.to_csv(path, sep="\t")
        return str(path)

    def test_negative_counts_raise(self, inputs, tmp_path):
        path = self._samples_with(inputs, tmp_path, -50)
        with pytest.raises(ValueError, match=r"^Input samples contain negative values in sample\(s\) S1 "
                                             r"\(e\.g\. S1 / A\[C>A\]A = -50\)\. Mutation counts must be "
                                             r"non-negative integers\.$"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=path)

    def test_nan_raises(self, inputs, tmp_path):
        path = self._samples_with(inputs, tmp_path, np.nan, sample="S2")
        with pytest.raises(ValueError, match=r"^Input samples contain missing values \(NaN\) in sample\(s\) S2\. "
                                             r"Mutation counts must be finite, non-negative numbers\.$"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=path)

    def test_inf_raises(self, inputs, tmp_path):
        path = self._samples_with(inputs, tmp_path, np.inf, sample="S3")
        with pytest.raises(ValueError, match=r"^Input samples contain infinite values in sample\(s\) S3\. "
                                             r"Mutation counts must be finite, non-negative numbers\.$"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=path)

    PROPORTIONS_ERROR = (
        r"^All columns of the input samples sum to ~1, so the input looks like signatures or proportions rather "
        r"than mutation counts\. Activities are reported as integer mutation counts, so each column would be "
        r"treated as a single mutation\. Provide raw mutation counts; to decompose signatures into a reference set "
        r"\(COSMIC or a custom signature_database\), use decompose_fit, passing them as 'samples' and as "
        r"'signatures'\.$")

    def test_proportions_raise(self, inputs, tmp_path):
        path = tmp_path / "proportions.txt"
        (inputs["samples"] / inputs["samples"].sum()).to_csv(path, sep="\t")
        with pytest.raises(ValueError, match=self.PROPORTIONS_ERROR):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(path))

    def test_proportions_raise_in_denovo_fit(self, inputs, tmp_path):
        path = tmp_path / "proportions.txt"
        (inputs["samples"] / inputs["samples"].sum()).to_csv(path, sep="\t")
        with pytest.raises(ValueError, match=self.PROPORTIONS_ERROR):
            _run(Analyze.denovo_fit, tmp_path / "out", samples=str(path), signatures=inputs["denovo_path"])

    def test_decompose_fit_with_signatures_as_samples_warns_and_decomposes(self, inputs, tmp_path):
        # known use: decompose signatures without samples by passing them as 'samples' too
        out, printed = _run_capture(Analyze.decompose_fit, tmp_path / "out", samples=inputs["denovo_path"],
                                    signatures=inputs["denovo_path"])
        warning = ("All columns of the input samples sum to ~1, so they look like signatures or proportions "
                   "rather than mutation counts. The decomposition of 'signatures' (De_Novo_map_to_COSMIC) is not "
                   "affected, but the sample activities are rounded to integer mutation counts that add up to ~1 "
                   "per column, so they are not meaningful.")
        assert warning in printed
        assert warning in open(os.path.join(out, "JOB_METADATA_SPA.txt")).read()
        assert "non-integer values" not in printed
        table = pd.read_csv(os.path.join(out, "Decompose_Solution", "De_Novo_map_to_COSMIC_SBS96.csv"),
                            skipinitialspace=True)
        mapping = dict(zip(table.iloc[:, 0], table.iloc[:, 1]))
        assert mapping["Signature 96-SBS96A"] == "Signature SBS1 (60.00%) & Signature SBS5 (40.00%)"
        assert mapping["Signature 96-SBS96B"] == "Signature SBS13 (100.00%)"

    def test_non_integer_counts_warn_and_run(self, inputs, tmp_path):
        path = tmp_path / "fractional.txt"
        (inputs["samples"] + 0.5).to_csv(path, sep="\t")
        out, printed = _run_capture(Analyze.cosmic_fit, tmp_path / "out", samples=str(path))
        warning = ("Input samples contain non-integer values in sample(s) S1, S2, S3. Activities are reported "
                   "as integer mutation counts, so results will be rounded.")
        assert warning in printed
        assert warning in open(os.path.join(out, "JOB_METADATA_SPA.txt")).read()

    def _db_with(self, tmp_path, value, sig="SBS2"):
        db = _cosmic()[["SBS1", "SBS5", "SBS13", "SBS2", "SBS40a"]].copy()
        db.loc[db.index[0], sig] = value
        path = tmp_path / "db_bad.txt"
        db.to_csv(path, sep="\t")
        return str(path)

    def test_signature_database_negative_raises(self, inputs, tmp_path):
        with pytest.raises(ValueError, match=r"^signature_database contains negative values in signature\(s\) SBS2\. "
                                             r"Signature probabilities must be non-negative\.$"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"],
                 signature_database=self._db_with(tmp_path, -0.01))

    def test_signature_database_nan_raises(self, inputs, tmp_path):
        with pytest.raises(ValueError, match=r"^signature_database contains missing values \(NaN\) in "
                                             r"signature\(s\) SBS2\."):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"],
                 signature_database=self._db_with(tmp_path, np.nan))

    def test_signature_database_inf_raises(self, inputs, tmp_path):
        with pytest.raises(ValueError, match=r"^signature_database contains infinite values in signature\(s\) SBS2\."):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"],
                 signature_database=self._db_with(tmp_path, np.inf))

    @pytest.mark.parametrize("fn", ["cosmic_fit", "decompose_fit"])
    def test_signature_database_not_summing_to_one_warns_and_runs(self, fn, inputs, tmp_path):
        db = _cosmic()[["SBS1", "SBS5", "SBS13", "SBS2", "SBS40a"]].copy()
        db["SBS2"] = db["SBS2"] * 0.85
        db["SBS13"] = db["SBS13"] * 1.2
        path = tmp_path / "db_unnormalised.txt"
        db.to_csv(path, sep="\t")
        kwargs = {"signatures": inputs["denovo_path"]} if fn == "decompose_fit" else {}
        out, printed = _run_capture(getattr(Analyze, fn), tmp_path / "out", samples=inputs["samples_path"],
                                    signature_database=str(path), **kwargs)
        warning = ("signature_database signature(s) SBS13, SBS2 do not sum to 1 (sums: 1.20, 0.85). Signatures "
                   "are expected to be probability distributions over mutation contexts.")
        assert warning in printed
        assert warning in open(os.path.join(out, "JOB_METADATA_SPA.txt")).read()


# ─── add/remove step failures ─────────────────────────────────────────────

@pytest.fixture
def add_remove_errors(monkeypatch):
    """Record exceptions raised by add_remove_signatures during a run (they are re-raised)."""
    from SigProfilerAssignment import single_sample as ss
    errors = []
    original = ss.add_remove_signatures

    def spy(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except Exception as e:
            errors.append(repr(e))
            raise

    monkeypatch.setattr(ss, "add_remove_signatures", spy)
    return errors


class TestAddRemoveStep:
    # samples that already use every available signature left nothing to add, and the add/remove
    # step failed for them; the error was swallowed and the initial composition was reported
    def test_decompose_fit_samples_using_all_decomposed_signatures(self, add_remove_errors, inputs, tmp_path):
        _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"], signatures=inputs["denovo_path"])
        assert add_remove_errors == []

    def test_cosmic_fit_with_a_small_custom_database(self, add_remove_errors, inputs, tmp_path):
        db = tmp_path / "db3.txt"
        _cosmic()[["SBS1", "SBS5", "SBS13"]].to_csv(db, sep="\t")
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"], signature_database=str(db))
        assert add_remove_errors == []
        _assert_close(_activities(out, "Assignment_Solution", "Assignment_Solution"), MIXTURES)

    def test_failure_is_reported_per_sample(self, monkeypatch, inputs, tmp_path):
        from SigProfilerAssignment import single_sample as ss

        def failing_step(*args, **kwargs):
            raise RuntimeError("injected failure")

        monkeypatch.setattr(ss, "add_remove_signatures", failing_step)
        out, printed = _run_capture(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"])
        metadata = open(os.path.join(out, "JOB_METADATA_SPA.txt")).read()
        for sample in ["S1", "S2", "S3"]:
            message = (
                "The add/remove step failed for sample {} (RuntimeError: injected failure); the composition "
                "from the initial removal step is reported for this sample.".format(sample)
            )
            assert message in printed
            assert message in metadata


# ─── parameters reaching the decomposition stage of decompose_fit ───────────────

@pytest.fixture
def decomposition_calls(monkeypatch):
    """Record the add/remove settings that the decomposition stage (signature_decomposition)
    passes to add_remove_signatures; the call itself still runs."""
    import inspect
    from SigProfilerAssignment import single_sample as ss
    calls = []
    original = ss.add_remove_signatures

    def spy(*args, **kwargs):
        if inspect.stack()[1].function == "signature_decomposition":
            calls.append({k: kwargs.get(k) for k in ("add_penalty", "remove_penalty", "connected_sigs")})
        return original(*args, **kwargs)

    monkeypatch.setattr(ss, "add_remove_signatures", spy)
    return calls


class TestDecompositionParameters:
    def test_defaults_reach_the_decomposition(self, decomposition_calls, inputs, tmp_path):
        _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"], signatures=inputs["denovo_path"])
        assert decomposition_calls
        assert all(c["add_penalty"] == 0.05 and c["remove_penalty"] == 0.01 for c in decomposition_calls)

    def test_user_penalties_reach_the_decomposition(self, decomposition_calls, inputs, tmp_path):
        # the decomposition used fixed 0.05 / 0.01
        _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"], signatures=inputs["denovo_path"],
             nnls_add_penalty=0.2, nnls_remove_penalty=0.1)
        assert decomposition_calls
        assert all(c["add_penalty"] == 0.2 and c["remove_penalty"] == 0.1 for c in decomposition_calls)

    def test_default_connected_sigs_reaches_the_decomposition(self, decomposition_calls, inputs, tmp_path):
        _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"], signatures=inputs["denovo_path"])
        assert decomposition_calls
        assert all(c["connected_sigs"] is True for c in decomposition_calls)

    def test_connected_sigs_false_reaches_the_decomposition(self, decomposition_calls, inputs, tmp_path):
        # getProcessAvg's default True overwrote the user's False
        _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"], signatures=inputs["denovo_path"],
             connected_sigs=False)
        assert decomposition_calls
        assert all(c["connected_sigs"] is False for c in decomposition_calls)


# ─── input errors ──────────────────────────────────────────────

class TestInputErrors:
    def test_missing_samples_file_raises_file_not_found(self, tmp_path):
        # a mistyped path used to fail later with
        # "AttributeError: 'str' object has no attribute 'shape'"
        missing = tmp_path / "typo_samples.txt"
        output = tmp_path / "out"
        with pytest.raises(FileNotFoundError, match="typo_samples.txt"):
            _run(Analyze.cosmic_fit, output, samples=str(missing))
        assert not output.exists()

    # library errors must raise exceptions, never sys.exit()
    def test_invalid_input_type_raises_value_error(self, inputs, tmp_path):
        with pytest.raises(ValueError, match="Invalid input_type"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"], input_type="bam")

    def test_exclude_signature_subgroups_not_a_list_raises_value_error(self, inputs, tmp_path):
        with pytest.raises(ValueError, match="exclude_signature_subgroups"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"],
                 exclude_signature_subgroups="UV_signatures")

    @pytest.mark.parametrize("fn", [Analyze.denovo_fit, Analyze.decompose_fit])
    def test_missing_signatures_file_raises_file_not_found(self, fn, inputs, tmp_path):
        with pytest.raises(FileNotFoundError, match="typo_signatures.txt"):
            _run(fn, tmp_path / "out", samples=inputs["samples_path"],
                 signatures=str(tmp_path / "typo_signatures.txt"))

    def test_missing_signature_database_raises_file_not_found(self, inputs, tmp_path):
        with pytest.raises(FileNotFoundError, match="typo_db.txt"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"],
                 signature_database=str(tmp_path / "typo_db.txt"))

    def test_missing_signature_database_in_decompose_fit_raises_file_not_found(self, inputs, tmp_path):
        with pytest.raises(FileNotFoundError, match="typo_db.txt"):
            _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"],
                 signatures=inputs["denovo_path"], signature_database=str(tmp_path / "typo_db.txt"))

    def test_signature_database_with_other_row_count_raises_value_error(self, inputs, tmp_path):
        db = pd.DataFrame(np.full((10, 2), 0.1), index=["CTX%02d" % i for i in range(10)], columns=["A", "B"])
        db_path = tmp_path / "db10.txt"
        db.to_csv(db_path, sep="\t")
        with pytest.raises(ValueError, match="Input samples have 96 rows but signature_database has 10"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=inputs["samples_path"], signature_database=str(db_path))

    # without a signature_database, an unsupported context must not
    # silently use the samples themselves as the signature database
    @pytest.mark.parametrize("collapse", [False, True])
    def test_unsupported_context_without_database_raises_value_error(self, inputs, tmp_path, collapse):
        samples95 = inputs["samples"].drop(inputs["samples"].index[10])
        path = tmp_path / "samples95.txt"
        samples95.to_csv(path, sep="\t")
        with pytest.raises(ValueError, match="Input samples have 95 rows .* no COSMIC reference"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(path), collapse_to_SBS96=collapse)

    def test_decompose_unsupported_signature_context_without_database_raises_value_error(self, tmp_path):
        samples, db, _ = _custom_context_inputs(tmp_path, ["CTX%02d" % i for i in range(10)])
        with pytest.raises(ValueError, match="Input samples have 10 rows .* no COSMIC reference"):
            _run(Analyze.decompose_fit, tmp_path / "out", samples=samples, signatures=db,
                 collapse_to_SBS96=False)

    def test_decompose_signatures_with_other_row_count_than_samples_raises_value_error(self, inputs, tmp_path):
        # de novo signatures are aligned to the sample contexts by position
        denovo = _dummy_denovo_signatures()
        path = tmp_path / "denovo95.txt"
        denovo.drop(denovo.index[10]).to_csv(path, sep="\t")
        with pytest.raises(ValueError, match="The matrix passed in 'signatures' has 95 rows but the samples have 96"):
            _run(Analyze.decompose_fit, tmp_path / "out", samples=inputs["samples_path"], signatures=str(path))



# ─── denovo_fit ──────────────────────────────────────────────

class TestDenovoFit:
    EXPECTED = {
        "S1": {"SBS96A": 2704, "SBS96B": 796},
        "S2": {"SBS96A": 1801},
        "S3": {"SBS96A": 1373, "SBS96B": 1229},
    }

    def test_activities_on_dummy_signatures(self, denovo_run):
        acts = _activities(denovo_run, "De_Novo_Solution", "De_Novo")
        _assert_close(acts, self.EXPECTED)

    def test_activities_conserve_mutation_burden(self, denovo_run, inputs):
        acts = _activities(denovo_run, "De_Novo_Solution", "De_Novo")
        burden = inputs["samples"].sum()
        assert (acts.sum(axis=1) == burden.loc[acts.index]).all()

    def test_writes_expected_files(self, denovo_run):
        for rel in (
            "JOB_METADATA_SPA.txt",
            "De_Novo_Solution/Activities/De_Novo_MutationType_Probabilities.txt",
            "De_Novo_Solution/Signatures/De_Novo_Signatures.txt",
            "De_Novo_Solution/Solution_Stats/De_Novo_Samples_Stats.txt",
        ):
            assert os.path.isfile(os.path.join(denovo_run, rel)), rel


# ─── decompose_fit ──────────────────────────────────────────────

class TestDecomposeFit:
    def test_decomposes_dummy_denovo_signatures(self, decompose_run):
        path = os.path.join(decompose_run, "Decompose_Solution", "De_Novo_map_to_COSMIC_SBS96.csv")
        table = pd.read_csv(path, skipinitialspace=True)
        mapping = dict(zip(table.iloc[:, 0], table.iloc[:, 1]))
        assert mapping["Signature 96-SBS96A"] == "Signature SBS1 (60.00%) & Signature SBS5 (40.00%)"
        assert mapping["Signature 96-SBS96B"] == "Signature SBS13 (100.00%)"

    def test_recovers_dummy_mixtures(self, decompose_run):
        acts = _activities(decompose_run, "Decompose_Solution", "Decompose_Solution")
        _assert_close(acts, MIXTURES)

    def test_activities_conserve_mutation_burden(self, decompose_run, inputs):
        acts = _activities(decompose_run, "Decompose_Solution", "Decompose_Solution")
        burden = inputs["samples"].sum()
        assert (acts.sum(axis=1) == burden.loc[acts.index]).all()


# ─── spa_analyze called as SigProfilerExtractor does (devopts) ──────────────────────────────────────────────
# SigProfilerExtractor (sigpro.py) calls spa_analyze with numpy arrays for samples and signatures, a
# devopts dictionary (output folders, signature names, row labels, column names, stability texts, standard
# errors) and denovo_refit_option + decompose_fit_option. The dictionary below mirrors the types it passes.

def _extractor_call(output, samples_as_frame):
    samples = _dummy_samples()
    signatures = _dummy_denovo_signatures()
    suggested = os.path.join(str(output), "SBS96", "Suggested_Solution")
    denovo_dir = os.path.join(suggested, "SBS96_De-Novo_Solution")
    decomposed_dir = os.path.join(suggested, "COSMIC_SBS96_Decomposed_Solution")
    devopts = {
        "denovo_outpath": denovo_dir,
        "decompose_outpath": decomposed_dir,
        "Assignment_outpath": decomposed_dir,
        "signature_stabilities": ["Stability: 1.0", "Stability: 0.99"],
        "signature_total_mutations": ["Total Mutations: 6,300", "Total Mutations: 3,600"],
        "listOfSignatures": np.array(["SBS96A", "SBS96B"]),
        "index": samples.index.values if samples_as_frame else pd.Series(samples.index),
        "colnames": samples.columns.copy(),
        "signature_stats": pd.DataFrame({"Stability": [1.0, 0.99], "Total Mutations": [6300, 3600]}),
        "sequence": "genome",
        "processSTE": np.full((96, 2), 1e-4),
        "make_decomposition_plots": False,
    }
    with contextlib.redirect_stdout(io.StringIO()):
        decomp.spa_analyze(
            samples.copy() if samples_as_frame else samples.to_numpy(),
            str(output),
            signatures=signatures.to_numpy(),
            genome_build="GRCh37",
            cosmic_version=3.6,
            exome=False,
            verbose=False,
            decompose_fit_option=True,
            denovo_refit_option=True,
            cosmic_fit_option=False,
            export_probabilities=True,
            devopts=devopts,
            make_metadata=False,
            volume=None,
            cpu=1,
        )
    return {"output": str(output), "denovo": denovo_dir, "decomposed": decomposed_dir, "devopts": devopts}


@pytest.fixture(scope="module", params=["array", "frame"])
def extractor_run(request, tmp_path_factory):
    out = tmp_path_factory.mktemp("extractor_" + request.param)
    return _extractor_call(out, samples_as_frame=request.param == "frame")


class TestExtractorCall:
    DENOVO_EXPECTED = TestDenovoFit.EXPECTED

    def test_denovo_refit_activities(self, extractor_run):
        path = os.path.join(extractor_run["denovo"], "Activities", "SBS96_De-Novo_Activities_refit.txt")
        _assert_close(pd.read_csv(path, sep="\t", index_col=0), self.DENOVO_EXPECTED)

    def test_denovo_refit_uses_signature_names_from_devopts(self, extractor_run):
        path = os.path.join(extractor_run["denovo"], "Activities", "SBS96_De-Novo_Activities_refit.txt")
        acts = pd.read_csv(path, sep="\t", index_col=0)
        assert list(acts.columns) == ["SBS96A", "SBS96B"]
        assert list(acts.index) == ["S1", "S2", "S3"]

    def test_decomposed_activities(self, extractor_run):
        path = os.path.join(extractor_run["decomposed"], "Activities", "COSMIC_SBS96_Activities.txt")
        _assert_close(pd.read_csv(path, sep="\t", index_col=0), MIXTURES)

    def test_activities_conserve_mutation_burden(self, extractor_run):
        burden = _dummy_samples().sum()
        for path in (
            os.path.join(extractor_run["denovo"], "Activities", "SBS96_De-Novo_Activities_refit.txt"),
            os.path.join(extractor_run["decomposed"], "Activities", "COSMIC_SBS96_Activities.txt"),
        ):
            acts = pd.read_csv(path, sep="\t", index_col=0)
            assert (acts.sum(axis=1) == burden.loc[acts.index]).all(), path

    def test_writes_denovo_refit_files(self, extractor_run):
        for rel in (
            "Signatures/SBS96_De-Novo_Signatures.txt",
            "Signatures/SBS96_De-Novo_Signatures_SEM_Error.txt",
            "Activities/De_Novo_MutationType_Probabilities_refit.txt",
            "Solution_Stats/SBS96_De-Novo_Samples_Stats_refit.txt",
            "Solution_Stats/SBS96_De-Novo_refit_Signature_Assignment_log.txt",
        ):
            assert os.path.isfile(os.path.join(extractor_run["denovo"], rel)), rel

    def test_writes_decomposed_files(self, extractor_run):
        for rel in (
            "De_Novo_map_to_COSMIC_SBS96.csv",
            "Signatures/COSMIC_SBS96_Signatures.txt",
            "Activities/De_Novo_MutationType_Probabilities.txt",
            "Solution_Stats/COSMIC_SBS96_Samples_Stats.txt",
            "Solution_Stats/Cosmic_SBS96_Decomposition_Log.txt",
        ):
            assert os.path.isfile(os.path.join(extractor_run["decomposed"], rel)), rel

    def test_outputs_only_in_devopts_folders(self, extractor_run):
        # no default solution folders and no SPA metadata file (make_metadata=False)
        assert sorted(os.listdir(extractor_run["output"])) == ["SBS96"]

    def test_denovo_refit_always_draws_activity_and_signature_plots(self, extractor_run):
        # the de novo refit stage does not receive make_plots and uses its default (True)
        for rel in (
            "Activities/SBS96_De-Novo_Activity_Plots_refit.pdf",
            "Activities/SBS96_De-Novo_TMB_plot_refit.pdf",
            "Signatures/SBS_96_plots_SBS96_De-Novo.pdf",
        ):
            assert os.path.getsize(os.path.join(extractor_run["denovo"], rel)) > 0, rel

    def test_no_decomposition_plots_when_disabled_in_devopts(self, extractor_run):
        names = [f for _, _, files in os.walk(extractor_run["decomposed"]) for f in files]
        assert not [f for f in names if "Decomposition_Plots" in f]

    def test_standard_errors_written_from_devopts(self, extractor_run):
        path = os.path.join(extractor_run["denovo"], "Signatures", "SBS96_De-Novo_Signatures_SEM_Error.txt")
        sem = pd.read_csv(path, sep="\t", index_col=0)
        assert list(sem.columns) == ["SBS96A", "SBS96B"]
        assert list(sem.index) == list(_dummy_samples().index)
        assert np.allclose(sem.to_numpy(), extractor_run["devopts"]["processSTE"])

    def test_denovo_signatures_written_unchanged(self, extractor_run):
        path = os.path.join(extractor_run["denovo"], "Signatures", "SBS96_De-Novo_Signatures.txt")
        written = pd.read_csv(path, sep="\t", index_col=0)
        assert np.allclose(written.to_numpy(), _dummy_denovo_signatures().to_numpy(), atol=1e-8)


# ─── run options that need no genome reference ──────────────────────────────────────────────

def _assignment_activities(output):
    return _activities(output, "Assignment_Solution", "Assignment_Solution")


def _assignment_log(output):
    path = os.path.join(output, "Assignment_Solution", "Solution_Stats",
                        "Assignment_Solution_Signature_Assignment_log.txt")
    with open(path) as fh:
        return fh.read()


class TestRunOptions:
    def test_verbose_prints_compositions(self, inputs, tmp_path):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            Analyze.cosmic_fit(samples=inputs["samples_path"], output=str(tmp_path), make_plots=False,
                               cpu=1, verbose=True)
        text = buf.getvalue()
        for header in ("Sample 1", "Initial Composition", "Composition After Initial Remove",
                       "Composition After Add-Remove"):
            assert header in text, header

    def test_verbose_does_not_change_results(self, inputs, cosmic_run, tmp_path):
        _run(Analyze.cosmic_fit, tmp_path, samples=inputs["samples_path"], verbose=True)
        assert _assignment_activities(tmp_path).equals(_assignment_activities(cosmic_run))
        assert _assignment_log(tmp_path) == _assignment_log(cosmic_run)

    def test_parallel_run_gives_same_results(self, inputs, cosmic_run, tmp_path):
        with contextlib.redirect_stdout(io.StringIO()):
            Analyze.cosmic_fit(samples=inputs["samples_path"], output=str(tmp_path), make_plots=False,
                               export_probabilities=True, cpu=2)
        assert _assignment_activities(tmp_path).equals(_assignment_activities(cosmic_run))


class TestExcludeSignatureSubgroups:
    @pytest.fixture(scope="class")
    def excluded_run(self, inputs, tmp_path_factory):
        out = tmp_path_factory.mktemp("excluded")
        return _run(Analyze.cosmic_fit, out, samples=inputs["samples_path"],
                    exclude_signature_subgroups=["HR_deficiency_signatures", "APOBEC_signatures"])

    def test_excluded_signatures_not_in_reference(self, excluded_run):
        path = os.path.join(excluded_run, "Assignment_Solution", "Signatures",
                            "Assignment_Solution_Signatures.txt")
        names = set(pd.read_csv(path, sep="\t", index_col=0).columns)
        assert names.isdisjoint({"SBS2", "SBS3", "SBS13"})
        assert {"SBS1", "SBS5"} <= names

    def test_excluded_signatures_not_assigned(self, excluded_run):
        acts = _assignment_activities(excluded_run)
        assert acts.columns.intersection(["SBS2", "SBS3", "SBS13"]).empty

    def test_samples_without_excluded_signatures_unchanged(self, excluded_run, cosmic_run):
        # S2 is SBS1 + SBS5 only
        acts = _assignment_activities(excluded_run).loc["S2"]
        base = _assignment_activities(cosmic_run).loc["S2"]
        assert acts[acts != 0].equals(base[base != 0])

    def test_activities_conserve_mutation_burden(self, excluded_run, inputs):
        acts = _assignment_activities(excluded_run)
        assert (acts.sum(axis=1) == inputs["samples"].sum().loc[acts.index]).all()

    def test_unknown_subgroup_is_ignored(self, inputs, cosmic_run, tmp_path):
        _run(Analyze.cosmic_fit, tmp_path, samples=inputs["samples_path"],
             exclude_signature_subgroups=["Not_a_subgroup"])
        assert _assignment_activities(tmp_path).equals(_assignment_activities(cosmic_run))

    def test_non_list_raises(self, inputs, tmp_path):
        with pytest.raises(ValueError, match="exclude_signature_subgroups input should be a list"):
            _run(Analyze.cosmic_fit, tmp_path, samples=inputs["samples_path"],
                 exclude_signature_subgroups="APOBEC_signatures")


class TestMouseGenome:
    REF_MM10 = os.path.join(
        os.path.dirname(spa.__file__),
        "data", "Reference_Signatures", "mm10", "COSMIC_v3.6_SBS_mm10.txt",
    )

    @pytest.fixture(scope="class")
    def mouse_run(self, tmp_path_factory):
        d = tmp_path_factory.mktemp("mm10")
        ref = pd.read_csv(self.REF_MM10, sep="\t", index_col=0)
        cols = {name: np.round(sum(n * ref[sig] for sig, n in mix.items())).astype(int)
                for name, mix in MIXTURES.items()}
        samples = pd.DataFrame(cols, index=ref.index)
        samples.index.name = "MutationType"
        path = d / "samples_mm10.txt"
        samples.to_csv(path, sep="\t")
        return _run(Analyze.cosmic_fit, d / "out", samples=str(path), genome_build="mm10")

    def test_recovers_mixtures_with_mouse_reference(self, mouse_run):
        _assert_close(_assignment_activities(mouse_run), MIXTURES)

    def test_records_mouse_reference(self, mouse_run):
        with open(os.path.join(mouse_run, "JOB_METADATA_SPA.txt")) as fh:
            assert "Reference signatures: COSMIC_v3.6_SBS_mm10.txt" in fh.read()


# ─── copy-number segment input (input_type="seg:<format>") ──────────────────────────────────────────────

# Dummy ASCAT segments (no real data): (nMajor, nMinor, size in bp), repeated on 4 chromosomes.
ASCAT_SEGMENTS = {
    "A": [(1, 1, 5e4), (2, 1, 2e6), (3, 0, 2e7), (2, 2, 5e5), (4, 2, 8e6), (1, 0, 3e6)],
    "B": [(2, 0, 4e7), (5, 3, 1e6), (2, 1, 2e5), (1, 1, 6e7), (3, 1, 2e6), (9, 2, 5e5)],
}


def _dummy_ascat(path):
    rows = []
    for sample, segments in ASCAT_SEGMENTS.items():
        pos = 1
        for chrom in range(1, 5):
            for n_major, n_minor, size in segments:
                rows.append((sample, str(chrom), int(pos), int(pos + size - 1), n_major, n_minor))
                pos += size
    pd.DataFrame(rows, columns=["sample", "chr", "startpos", "endpos", "nMajor", "nMinor"]).to_csv(
        path, sep="\t", index=False)


class TestSegmentInput:
    @pytest.fixture(scope="class")
    def seg_run(self, tmp_path_factory):
        d = tmp_path_factory.mktemp("seg")
        (d / "input").mkdir()
        seg = d / "input" / "segments.tsv"
        _dummy_ascat(seg)
        out = _run(Analyze.cosmic_fit, d / "out", samples=str(seg), input_type="seg:ASCAT")
        return {"dir": d, "seg": seg, "out": out}

    def test_one_mutation_per_segment(self, seg_run):
        acts = _assignment_activities(seg_run["out"])
        assert sorted(acts.index) == ["A", "B"]
        assert (acts.sum(axis=1) == 4 * len(ASCAT_SEGMENTS["A"])).all()

    def test_uses_copy_number_reference(self, seg_run):
        acts = _assignment_activities(seg_run["out"])
        assert all(name.startswith("CN") for name in acts.columns)
        with open(os.path.join(seg_run["out"], "JOB_METADATA_SPA.txt")) as fh:
            assert "Reference signatures: COSMIC_v3.6_CN_GRCh37.txt" in fh.read()

    def test_writes_cnv48_matrix_next_to_input(self, seg_run):
        # current behaviour: the intermediate matrix goes to the input folder, named after the format
        assert sorted(os.listdir(seg_run["dir"] / "input")) == ["ASCAT.CNV48.matrix.tsv", "segments.tsv"]

    def test_same_activities_as_the_generated_matrix(self, seg_run, tmp_path):
        matrix = str(seg_run["dir"] / "input" / "ASCAT.CNV48.matrix.tsv")
        _run(Analyze.cosmic_fit, tmp_path, samples=matrix)
        assert _assignment_activities(tmp_path).equals(_assignment_activities(seg_run["out"]))


# ─── VCF input (input_type="vcf") ──────────────────────────────────────────────

# Small public VCFs tracked in the repository; the matrices are built by SigProfilerMatrixGenerator,
# which needs its GRCh37 reference installed (the tests are skipped without it).
VCF_DIR = os.path.join(os.path.dirname(spa.__file__), "data", "tests", "vcf_input")
VCF_SAMPLES = ["PD3851a", "PD3904a"]
GRCH37_INSTALLED = os.path.isdir(os.path.join(
    os.path.dirname(SigProfilerMatrixGenerator.__file__), "references", "chromosomes", "tsb", "GRCh37"))
# CI sets SPA_REQUIRE_GRCH37=1 where the genome is installed, so these tests fail there instead of being skipped
needs_grch37 = pytest.mark.skipif(not GRCH37_INSTALLED and os.environ.get("SPA_REQUIRE_GRCH37") != "1",
                                  reason="needs the GRCh37 reference of SigProfilerMatrixGenerator")


def _vcf_folder(path):
    path.mkdir()
    for name in VCF_SAMPLES:
        shutil.copy(os.path.join(VCF_DIR, name + ".vcf"), str(path / (name + ".vcf")))
    return path


def _mutation_probabilities(output):
    folder = os.path.join(output, "Assignment_Solution", "Activities", "Decomposed_Mutation_Probabilities")
    return {name: pd.read_csv(os.path.join(folder, name), sep="\t") for name in sorted(os.listdir(folder))}


@needs_grch37
class TestVcfInput:
    @pytest.fixture(scope="class")
    def vcf_run(self, tmp_path_factory):
        d = tmp_path_factory.mktemp("vcf")
        vcf = _vcf_folder(d / "vcf")
        out = _run(Analyze.cosmic_fit, d / "out", samples=str(vcf), input_type="vcf",
                   export_probabilities_per_mutation=True)
        return {"vcf": vcf, "out": out}

    def test_one_row_per_sample(self, vcf_run):
        assert sorted(_assignment_activities(vcf_run["out"]).index) == VCF_SAMPLES

    def test_writes_matrices_next_to_input(self, vcf_run):
        # current behaviour: the matrices, logs and sequence information go to the VCF folder
        assert sorted(os.listdir(vcf_run["vcf"])) == sorted([n + ".vcf" for n in VCF_SAMPLES] + ["input", "output"])
        assert os.path.isfile(vcf_run["vcf"] / "output" / "SBS" / "Input_vcffiles.SBS96.all")
        assert os.path.isdir(vcf_run["vcf"] / "output" / "vcf_files" / "SNV")

    def test_probabilities_per_mutation(self, vcf_run):
        tables = _mutation_probabilities(vcf_run["out"])
        assert list(tables) == ["Decomposed_Mutation_Probabilities_{}.txt".format(s) for s in VCF_SAMPLES]
        matrix = pd.read_csv(vcf_run["vcf"] / "output" / "SBS" / "Input_vcffiles.SBS96.all", sep="\t", index_col=0)
        for sample in VCF_SAMPLES:
            # one row per single base substitution of the sample
            table = tables["Decomposed_Mutation_Probabilities_{}.txt".format(sample)]
            assert len(table) == matrix[sample].sum()

    def test_same_activities_as_the_generated_matrix(self, vcf_run, tmp_path):
        matrix = str(vcf_run["vcf"] / "output" / "SBS" / "Input_vcffiles.SBS96.all")
        _run(Analyze.cosmic_fit, tmp_path, samples=matrix)
        assert _assignment_activities(tmp_path).equals(_assignment_activities(vcf_run["out"]))


# ─── folder for the intermediate matrices (matrix_output) and seqInfo ──────────────────────────────

skip_as_root = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                                  reason="root can write into read-only folders")
READ_ONLY_MESSAGE = "Cannot write intermediate files next to the input ({}). Use matrix_output to choose another folder."
SEQINFO_MESSAGE = ("seqInfo=False cannot be combined with export_probabilities_per_mutation=True: "
                   "the per-mutation probabilities are computed from the sequence information files.")


@contextlib.contextmanager
def _read_only(path):
    mode = os.stat(str(path)).st_mode
    os.chmod(str(path), 0o555)
    try:
        yield path
    finally:
        os.chmod(str(path), mode)


@needs_grch37
@skip_as_root
class TestVcfMatrixOutput:
    @pytest.fixture(scope="class")
    def custom_run(self, tmp_path_factory):
        d = tmp_path_factory.mktemp("vcf_matrix_output")
        vcf = _vcf_folder(d / "vcf")
        matrices = d / "matrices"
        with _read_only(vcf):
            out = _run(Analyze.cosmic_fit, d / "out", samples=str(vcf), input_type="vcf",
                       export_probabilities_per_mutation=True, matrix_output=str(matrices))
        return {"vcf": vcf, "matrices": matrices, "out": out}

    def test_input_folder_untouched(self, custom_run):
        assert sorted(os.listdir(custom_run["vcf"])) == [n + ".vcf" for n in VCF_SAMPLES]

    def test_matrices_in_matrix_output(self, custom_run):
        assert os.path.isfile(custom_run["matrices"] / "SBS" / "Input_vcffiles.SBS96.all")
        assert os.path.isdir(custom_run["matrices"] / "vcf_files" / "SNV")

    def test_same_activities_as_the_generated_matrix(self, custom_run, tmp_path):
        _run(Analyze.cosmic_fit, tmp_path, samples=str(custom_run["matrices"] / "SBS" / "Input_vcffiles.SBS96.all"))
        assert _assignment_activities(tmp_path).equals(_assignment_activities(custom_run["out"]))

    def test_probabilities_per_mutation(self, custom_run):
        tables = _mutation_probabilities(custom_run["out"])
        matrix = pd.read_csv(custom_run["matrices"] / "SBS" / "Input_vcffiles.SBS96.all", sep="\t", index_col=0)
        for sample in VCF_SAMPLES:
            assert len(tables["Decomposed_Mutation_Probabilities_{}.txt".format(sample)]) == matrix[sample].sum()

    def test_metadata_records_matrix_output(self, custom_run):
        assert "\tmatrix_output: {}\n".format(custom_run["matrices"]) in _metadata(custom_run["out"])


@needs_grch37
class TestVcfWithoutSeqInfo:
    @pytest.fixture(scope="class")
    def run(self, tmp_path_factory):
        d = tmp_path_factory.mktemp("vcf_no_seqinfo")
        vcf = _vcf_folder(d / "vcf")
        out = _run(Analyze.cosmic_fit, d / "out", samples=str(vcf), input_type="vcf", seqInfo=False)
        return {"vcf": vcf, "out": out}

    def test_no_sequence_information_files(self, run):
        assert os.path.isfile(run["vcf"] / "output" / "SBS" / "Input_vcffiles.SBS96.all")
        assert not os.path.exists(run["vcf"] / "output" / "vcf_files")

    def test_metadata_records_seqinfo(self, run):
        assert "\tseqInfo: False\n" in _metadata(run["out"])


class TestMatrixOutputChecks:
    @skip_as_root
    def test_read_only_vcf_folder(self, tmp_path):
        vcf = _vcf_folder(tmp_path / "vcf")
        with _read_only(vcf), pytest.raises(PermissionError, match=re.escape(READ_ONLY_MESSAGE.format(vcf))):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(vcf), input_type="vcf")

    @skip_as_root
    def test_read_only_segment_folder(self, tmp_path):
        (tmp_path / "input").mkdir()
        seg = tmp_path / "input" / "segments.tsv"
        _dummy_ascat(seg)
        with _read_only(tmp_path / "input"), pytest.raises(
                PermissionError, match=re.escape(READ_ONLY_MESSAGE.format(tmp_path / "input"))):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(seg), input_type="seg:ASCAT")
    def test_seqinfo_false_with_probabilities_per_mutation(self, tmp_path):
        with pytest.raises(ValueError, match=re.escape(SEQINFO_MESSAGE)):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(tmp_path), input_type="vcf",
                 seqInfo=False, export_probabilities_per_mutation=True)

    @skip_as_root
    def test_segment_matrix_output(self, tmp_path):
        (tmp_path / "input").mkdir()
        seg = tmp_path / "input" / "segments.tsv"
        _dummy_ascat(seg)
        matrices = tmp_path / "matrices"
        with _read_only(tmp_path / "input"):
            _run(Analyze.cosmic_fit, tmp_path / "out", samples=str(seg), input_type="seg:ASCAT",
                 matrix_output=str(matrices))
        assert os.listdir(tmp_path / "input") == ["segments.tsv"]
        _run(Analyze.cosmic_fit, tmp_path / "check", samples=str(matrices / "ASCAT.CNV48.matrix.tsv"))
        assert _assignment_activities(tmp_path / "check").equals(_assignment_activities(tmp_path / "out"))
    def test_segment_file_name_without_folder(self, tmp_path, monkeypatch):
        # a bare file name means the current folder, as for the input itself
        monkeypatch.chdir(tmp_path)
        _dummy_ascat(tmp_path / "segments.tsv")
        _run(Analyze.cosmic_fit, tmp_path / "out", samples="segments.tsv", input_type="seg:ASCAT")
        assert os.path.isfile(tmp_path / "ASCAT.CNV48.matrix.tsv")
    @pytest.mark.parametrize("fn", [Analyze.cosmic_fit, Analyze.denovo_fit, Analyze.decompose_fit])
    def test_analyzer_defaults(self, fn):
        params = inspect.signature(fn).parameters
        assert params["matrix_output"].default is None
        assert params["seqInfo"].default is True


# ─── get_storage_dir ──────────────────────────────────────────────

class TestGetStorageDir:
    def test_none_without_volume_or_environment(self, monkeypatch):
        monkeypatch.delenv("SIGPROFILERASSIGNMENT_VOLUME", raising=False)
        assert decomp.get_storage_dir() is None

    def test_volume_is_created_and_resolved(self, monkeypatch, tmp_path):
        monkeypatch.delenv("SIGPROFILERASSIGNMENT_VOLUME", raising=False)
        target = tmp_path / "a" / "b"
        assert decomp.get_storage_dir(str(target)) == str(target.resolve())
        assert target.is_dir()

    def test_environment_variable_takes_precedence(self, monkeypatch, tmp_path):
        monkeypatch.setenv("SIGPROFILERASSIGNMENT_VOLUME", str(tmp_path / "env"))
        assert decomp.get_storage_dir(str(tmp_path / "param")) == str((tmp_path / "env").resolve())
        assert not (tmp_path / "param").exists()


# ─── sample statistics (Solution_Stats/<prefix>_Samples_Stats.txt) ──────────────────────────────────────────────

SOLUTIONS = {
    "cosmic_fit": ("Assignment_Solution", "Assignment_Solution"),
    "denovo_fit": ("De_Novo_Solution", "De_Novo"),
    "decompose_fit": ("Decompose_Solution", "Decompose_Solution"),
}


def _samples_stats(output, solution, prefix):
    path = os.path.join(output, solution, "Solution_Stats", prefix + "_Samples_Stats.txt")
    stats = pd.read_csv(path, sep="\t", index_col=0)
    for column in ("L1_Norm_%", "L2_Norm_%"):
        stats[column] = stats[column].str.rstrip("%").astype(float)
    return stats


def _assert_stats_match_the_fit(output, solution, prefix, samples):
    """The statistics must describe the written fit (any input): they are recomputed from the
    input samples, the written activities and the written signatures."""
    acts = _activities(output, solution, prefix)
    sigs = pd.read_csv(os.path.join(output, solution, "Signatures", prefix + "_Signatures.txt"),
                       sep="\t", index_col=0)
    stats = _samples_stats(output, solution, prefix)
    assert list(stats.index) == list(acts.index)
    estimate = sigs[acts.columns].to_numpy() @ acts.T.to_numpy()
    for i, sample in enumerate(acts.index):
        p = samples[sample].to_numpy(dtype=float)
        q = estimate[:, i]
        row = stats.loc[sample]
        assert row["Total Mutations"] == p.sum()
        assert row["Cosine Similarity"] == pytest.approx(p @ q / np.linalg.norm(p) / np.linalg.norm(q), abs=1e-3)
        assert row["L1 Norm"] == pytest.approx(np.abs(p - q).sum(), abs=1e-2)
        assert row["L1_Norm_%"] == pytest.approx(100 * np.abs(p - q).sum() / p.sum(), abs=1e-2)
        assert row["L2 Norm"] == pytest.approx(np.linalg.norm(p - q), abs=1e-2)
        assert row["L2_Norm_%"] == pytest.approx(100 * np.linalg.norm(p - q) / np.linalg.norm(p), abs=1e-2)


def _poor_fit_samples():
    # profiles that no COSMIC combination reproduces well: a flat profile and a single-context spike
    cosmic = _cosmic()
    samples = pd.DataFrame({"flat": 20, "spike": 0}, index=cosmic.index)
    samples.iloc[10, 1] = 500
    samples.index.name = "MutationType"
    return samples


@pytest.fixture(scope="module")
def poor_fit_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("poor_fit")
    samples = _poor_fit_samples()
    samples.to_csv(d / "samples.txt", sep="\t")
    return {"samples": samples, "out": _run(Analyze.cosmic_fit, d / "out", samples=str(d / "samples.txt"))}


class TestSamplesStats:
    @pytest.mark.parametrize("mode", list(SOLUTIONS))
    def test_match_the_fit_of_the_dummy_mixtures(self, mode, inputs, cosmic_run, denovo_run, decompose_run):
        output = {"cosmic_fit": cosmic_run, "denovo_fit": denovo_run, "decompose_fit": decompose_run}[mode]
        _assert_stats_match_the_fit(output, *SOLUTIONS[mode], inputs["samples"])

    def test_match_the_fit_of_poorly_fitted_samples(self, poor_fit_run):
        _assert_stats_match_the_fit(poor_fit_run["out"], *SOLUTIONS["cosmic_fit"], poor_fit_run["samples"])

    def test_values_for_the_dummy_mixtures(self, cosmic_run):
        # noise-free mixtures of reference signatures: near-perfect fit; only the integer
        # rounding of the dummy profiles and of the activities is left
        stats = _samples_stats(cosmic_run, *SOLUTIONS["cosmic_fit"])
        assert stats["Total Mutations"].to_dict() == {"S1": 3500, "S2": 1801, "S3": 2602}
        assert (stats["Cosine Similarity"] == 1.0).all()
        assert stats["L1 Norm"].to_numpy() == pytest.approx([24.047, 24.888, 24.077], abs=4)
        assert stats["L2 Norm"].to_numpy() == pytest.approx([2.837, 2.918, 2.82], abs=2)

    def test_values_for_poorly_fitted_samples(self, poor_fit_run):
        # a poor fit is reported as such, not hidden
        stats = _samples_stats(poor_fit_run["out"], *SOLUTIONS["cosmic_fit"])
        assert stats["Cosine Similarity"].to_dict() == {"flat": 0.932, "spike": 0.757}
        assert stats.loc["flat", "L1_Norm_%"] == pytest.approx(31.109, abs=0.5)
        assert stats.loc["spike", "L1_Norm_%"] == pytest.approx(126.987, abs=0.5)


# ─── background signatures (add_background_signatures) ──────────────────────────────────────────────

# 2000 SBS13 mutations plus a small SBS1 contribution
BACKGROUND_MIX = {"SBS13": 2000, "SBS1": 60}


@pytest.fixture(scope="module")
def background_runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("background")
    cosmic = _cosmic()
    profile = sum(n * cosmic[sig] for sig, n in BACKGROUND_MIX.items())
    samples = pd.DataFrame({"S": np.round(profile).astype(int)}, index=cosmic.index)
    samples.index.name = "MutationType"
    samples.to_csv(d / "samples.txt", sep="\t")
    return {flag: _assignment_activities(_run(Analyze.cosmic_fit, d / "out_{}".format(flag),
                                              samples=str(d / "samples.txt"),
                                              add_background_signatures=flag))
            for flag in (True, False)}


class TestBackgroundSignatures:
    def test_small_background_signature_is_kept(self, background_runs):
        _assert_close(background_runs[True], {"S": {"SBS13": 1996, "SBS1": 60}})

    def test_without_background_signatures_it_is_dropped(self, background_runs):
        _assert_close(background_runs[False], {"S": {"SBS13": 2056}})


# ─── import side effects ──────────────────────────────────────────────

class TestImportSideEffects:
    def test_package_import_keeps_backend_and_warning_filters(self, tmp_path):
        # run in a fresh interpreter: the test session has already imported matplotlib and SPA
        code = (
            "import warnings, matplotlib\n"
            "before = (matplotlib.get_backend(), list(warnings.filters))\n"
            "import SigProfilerAssignment\n"
            "after = (matplotlib.get_backend(), list(warnings.filters))\n"
            "print(before == after, before[0], after[0])\n"
        )
        env = dict(os.environ, MPLBACKEND="svg")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                env=env, cwd=str(tmp_path), check=True)
        assert result.stdout.split() == ["True", "svg", "svg"]


# ─── running twice into the same output folder ──────────────────────────────────────────────

class TestRerunSameOutput:
    @pytest.fixture(scope="class")
    def rerun(self, inputs, tmp_path_factory):
        d = tmp_path_factory.mktemp("rerun")
        second = d / "second_samples.txt"
        inputs["samples"][["S2"]].rename(columns={"S2": "Z"}).to_csv(second, sep="\t")
        out = d / "out"
        _run(Analyze.cosmic_fit, out, samples=inputs["samples_path"])
        _run(Analyze.cosmic_fit, out, samples=str(second))
        return {"out": out, "second": str(second)}

    def test_activities_replaced(self, rerun):
        acts = _assignment_activities(rerun["out"])
        assert list(acts.index) == ["Z"]

    def test_assignment_log_replaced(self, rerun):
        assert _assignment_log(rerun["out"]).count("################ Sample") == 1

    def test_metadata_replaced(self, rerun):
        with open(os.path.join(rerun["out"], "JOB_METADATA_SPA.txt")) as fh:
            text = fh.read()
        assert text.count("THIS FILE CONTAINS THE METADATA ABOUT SYSTEM AND RUNTIME") == 1
        assert "samples: " + rerun["second"] in text


# ─── signature assignment log ──────────────────────────────────────────────

SAMPLE_LOG_SECTIONS = (
    "Initial Composition",
    "Composition After Initial Remove",
    "Performing Add-Remove Step",
    "Composition After Add-Remove",
)


class TestAssignmentLog:
    def test_one_block_per_sample_in_order(self, cosmic_run):
        log = _assignment_log(cosmic_run)
        starts = [log.index("################ Sample {} ####".format(i)) for i in (1, 2, 3)]
        assert starts == sorted(starts)
        blocks = [log[a:b] for a, b in zip(starts, starts[1:] + [len(log)])]
        for block in blocks:
            positions = [block.index(section) for section in SAMPLE_LOG_SECTIONS]
            assert positions == sorted(positions)

    def test_parallel_run_logs_every_sample_once(self, inputs, tmp_path):
        with contextlib.redirect_stdout(io.StringIO()):
            Analyze.cosmic_fit(samples=inputs["samples_path"], output=str(tmp_path), make_plots=False, cpu=2)
        log = _assignment_log(tmp_path)
        for i in (1, 2, 3):
            assert log.count("################ Sample {} ####".format(i)) == 1
        for section in SAMPLE_LOG_SECTIONS:
            assert log.count(section) == 3, section


# ─── exact activities for the other contexts, genome builds and exome references ──────────────────────────────────────────────
# Dummy samples are noise-free mixtures of three packaged COSMIC v3.6 signatures with the counts in
# CONTEXT_MIX; the de novo signatures are 0.6 * first + 0.4 * second, and the third signature alone.
# Expected activities were obtained with the current code and are compared within +-TOLERANCE.

REFERENCE_DIR = os.path.join(os.path.dirname(spa.__file__), "data", "Reference_Signatures")
CONTEXT_MIX = {"S1": (1000, 2000, 500), "S2": (300, 1500, 0), "S3": (800, 600, 1200)}


def _context_inputs(directory, reference, names, label):
    ref = pd.read_csv(os.path.join(REFERENCE_DIR, reference), sep="\t", index_col=0)
    samples = pd.DataFrame(
        {s: np.round(sum(n * ref[sig] for n, sig in zip(counts, names))).astype(int)
         for s, counts in CONTEXT_MIX.items()},
        index=ref.index,
    )
    samples.index.name = "MutationType"
    denovo = pd.DataFrame({label + "A": 0.6 * ref[names[0]] + 0.4 * ref[names[1]], label + "B": ref[names[2]]},
                          index=ref.index)
    denovo.index.name = "MutationType"
    samples_path, denovo_path = directory / "samples.txt", directory / "denovo.txt"
    samples.to_csv(samples_path, sep="\t")
    denovo.to_csv(denovo_path, sep="\t")
    return samples, str(samples_path), str(denovo_path)


CONTEXT_CASES = {
    "DBS78": {
        "reference": "GRCh37/COSMIC_v3.6_DBS_GRCh37.txt", "names": ["DBS2", "DBS4", "DBS11"],
        "genome_build": "GRCh37",
        "cosmic": {"S1": {"DBS2": 1000, "DBS4": 2000, "DBS11": 500}, "S2": {"DBS2": 299, "DBS4": 1497},
                   "S3": {"DBS2": 800, "DBS4": 600, "DBS11": 1199}},
        "denovo": {"S1": {"DBS78A": 2861, "DBS78B": 639}, "S2": {"DBS78A": 1796},
                   "S3": {"DBS78A": 1382, "DBS78B": 1217}},
        "mapping": ("Signature DBS2 (60.00%) & Signature DBS4 (40.00%)", "Signature DBS11 (100.00%)"),
    },
    "ID83": {
        "reference": "GRCh37/COSMIC_v3.6_ID_GRCh37.txt", "names": ["ID1", "ID2", "ID8"],
        "genome_build": "GRCh37",
        "cosmic": {"S1": {"ID1": 998, "ID2": 1998, "ID8": 500}, "S2": {"ID1": 300, "ID2": 1499},
                   "S3": {"ID1": 799, "ID2": 600, "ID8": 1197}},
        "denovo": {"S1": {"ID83A": 2929, "ID83B": 567}, "S2": {"ID83A": 1799},
                   "S3": {"ID83A": 1389, "ID83B": 1207}},
        "mapping": ("Signature ID1 (60.00%) & Signature ID2 (40.00%)", "Signature ID8 (100.00%)"),
    },
    "CNV48": {
        "reference": "GRCh37/COSMIC_v3.6_CN_GRCh37.txt", "names": ["CN1", "CN9", "CN20"],
        "genome_build": "GRCh37",
        "cosmic": {"S1": {"CN1": 1000, "CN9": 2000, "CN20": 500}, "S2": {"CN1": 300, "CN9": 1503},
                   "S3": {"CN1": 800, "CN9": 600, "CN20": 1198}},
        "denovo": {"S1": {"CNV48A": 2662, "CNV48B": 838}, "S2": {"CNV48A": 1543, "CNV48B": 260},
                   "S3": {"CNV48A": 1374, "CNV48B": 1224}},
        "mapping": ("Signature CN1 (60.00%) & Signature CN9 (40.00%)", "Signature CN20 (100.00%)"),
    },
    "SV32": {
        "reference": "GRCh38/COSMIC_v3.6_SV_GRCh38.txt", "names": ["SV2", "SV4", "SV6"],
        "genome_build": "GRCh38",
        "cosmic": {"S1": {"SV2": 1002, "SV4": 2000, "SV6": 500}, "S2": {"SV2": 299, "SV4": 1498},
                   "S3": {"SV2": 800, "SV4": 600, "SV6": 1198}},
        "denovo": {"S1": {"SV32A": 2980, "SV32B": 522}, "S2": {"SV32A": 1797},
                   "S3": {"SV32A": 1401, "SV32B": 1197}},
        "mapping": ("Signature SV2 (60.00%) & Signature SV4 (40.00%)", "Signature SV6 (100.00%)"),
    },
}


@pytest.fixture(scope="module", params=sorted(CONTEXT_CASES))
def context_runs(request, tmp_path_factory):
    label = request.param
    case = CONTEXT_CASES[label]
    d = tmp_path_factory.mktemp("context_" + label)
    samples, samples_path, denovo_path = _context_inputs(d, case["reference"], case["names"], label)
    common = {"samples": samples_path, "genome_build": case["genome_build"]}
    _run(Analyze.cosmic_fit, d / "cosmic", **common)
    _run(Analyze.denovo_fit, d / "denovo", signatures=denovo_path, **common)
    _run(Analyze.decompose_fit, d / "decompose", signatures=denovo_path, **common)
    return {"label": label, "case": case, "dir": d, "samples": samples}


class TestOtherContexts:
    def test_cosmic_fit_activities(self, context_runs):
        acts = _assignment_activities(context_runs["dir"] / "cosmic")
        _assert_close(acts, context_runs["case"]["cosmic"])

    def test_denovo_fit_activities(self, context_runs):
        acts = _activities(context_runs["dir"] / "denovo", "De_Novo_Solution", "De_Novo")
        _assert_close(acts, context_runs["case"]["denovo"])

    def test_decompose_fit_activities(self, context_runs):
        acts = _activities(context_runs["dir"] / "decompose", "Decompose_Solution", "Decompose_Solution")
        _assert_close(acts, context_runs["case"]["cosmic"])

    def test_decomposition_mapping(self, context_runs):
        label = context_runs["label"]
        path = os.path.join(context_runs["dir"] / "decompose", "Decompose_Solution",
                            "De_Novo_map_to_COSMIC_{}.csv".format(label))
        table = pd.read_csv(path, skipinitialspace=True)
        mapping = dict(zip(table.iloc[:, 0], table.iloc[:, 1]))
        size = label[-2:]  # number of contexts
        first, second = context_runs["case"]["mapping"]
        assert mapping["Signature {}-{}A".format(size, label)] == first
        assert mapping["Signature {}-{}B".format(size, label)] == second

    def test_activities_conserve_mutation_burden(self, context_runs):
        burden = context_runs["samples"].sum()
        for acts in (
            _assignment_activities(context_runs["dir"] / "cosmic"),
            _activities(context_runs["dir"] / "denovo", "De_Novo_Solution", "De_Novo"),
            _activities(context_runs["dir"] / "decompose", "Decompose_Solution", "Decompose_Solution"),
        ):
            assert (acts.sum(axis=1) == burden.loc[acts.index]).all()


REFERENCE_CASES = {
    "SBS96 exome": {
        "reference": "GRCh37/COSMIC_v3.6_SBS_GRCh37_exome.txt", "names": ["SBS1", "SBS5", "SBS13"],
        "options": {"exome": True},
        "expected": {"S1": {"SBS1": 1000, "SBS5": 2000, "SBS13": 500}, "S2": {"SBS1": 301, "SBS5": 1495},
                     "S3": {"SBS1": 801, "SBS5": 603, "SBS13": 1200}},
    },
    "SBS96 GRCh38": {
        "reference": "GRCh38/COSMIC_v3.6_SBS_GRCh38.txt", "names": ["SBS1", "SBS5", "SBS13"],
        "options": {"genome_build": "GRCh38"},
        "expected": {"S1": {"SBS1": 1000, "SBS5": 1997, "SBS13": 500}, "S2": {"SBS1": 301, "SBS5": 1497},
                     "S3": {"SBS1": 801, "SBS5": 600, "SBS13": 1199}},
    },
    "DBS78 GRCh38 exome": {
        "reference": "GRCh38/COSMIC_v3.6_DBS_GRCh38_exome.txt", "names": ["DBS2", "DBS4", "DBS11"],
        "options": {"genome_build": "GRCh38", "exome": True},
        "expected": {"S1": {"DBS2": 1000, "DBS4": 1999, "DBS11": 500}, "S2": {"DBS2": 300, "DBS4": 1500},
                     "S3": {"DBS2": 799, "DBS4": 600, "DBS11": 1200}},
    },
}


class TestReferenceVariants:
    @pytest.mark.parametrize("case", sorted(REFERENCE_CASES))
    def test_cosmic_fit_uses_the_matching_reference(self, case, tmp_path):
        spec = REFERENCE_CASES[case]
        _, samples_path, _ = _context_inputs(tmp_path, spec["reference"], spec["names"], "X")
        out = _run(Analyze.cosmic_fit, tmp_path / "out", samples=samples_path, **spec["options"])
        _assert_close(_assignment_activities(out), spec["expected"])
        with open(os.path.join(out, "JOB_METADATA_SPA.txt")) as fh:
            assert "Reference signatures: " + os.path.basename(spec["reference"]) in fh.read()


class TestExtractorSignatureStats:
    def test_signature_stats_written_from_devopts(self, extractor_run):
        path = os.path.join(extractor_run["denovo"], "Solution_Stats", "SBS96_De-Novo_Signatures_Stats.txt")
        written = pd.read_csv(path, sep="\t", index_col=0)
        assert written.index.name == "Signatures"
        assert list(written.index) == ["SBS96A", "SBS96B"]
        expected = extractor_run["devopts"]["signature_stats"]
        assert list(written.columns) == list(expected.columns)
        assert np.allclose(written.to_numpy(), expected.to_numpy())

    def test_signature_plot_labels_from_devopts(self, monkeypatch, tmp_path):
        # the de novo signature plots keep the stability and total-mutation texts sent by the caller
        from SigProfilerAssignment import decompose_subroutines as sub
        calls = []
        monkeypatch.setattr(sub.plot, "plotSBS",
                            lambda *args, **kwargs: calls.append((args[2], kwargs)))
        run = _extractor_call(tmp_path, samples_as_frame=False)
        denovo = [kwargs for project, kwargs in calls if project == "SBS96_De-Novo"]
        assert len(denovo) == 1
        assert denovo[0]["custom_text_upper"] == run["devopts"]["signature_stabilities"]
        assert denovo[0]["custom_text_middle"] == run["devopts"]["signature_total_mutations"]


class TestParallelAssignmentLog:
    # 40 noise-free dummy samples: random mixtures (fixed seed) of six packaged COSMIC signatures
    @pytest.fixture(scope="class")
    def many_samples(self, tmp_path_factory):
        d = tmp_path_factory.mktemp("many_samples")
        ref = _cosmic()
        names = ["SBS1", "SBS5", "SBS13", "SBS2", "SBS18", "SBS40a"]
        weights = np.random.default_rng(3).integers(0, 1500, size=(len(names), 40))
        samples = pd.DataFrame(np.round(ref[names].to_numpy() @ weights).astype(int), index=ref.index,
                               columns=["S{:02d}".format(i) for i in range(40)])
        samples.index.name = "MutationType"
        path = d / "samples.txt"
        samples.to_csv(path, sep="\t")
        return str(path)

    def _fit(self, samples, output, cpu):
        with contextlib.redirect_stdout(io.StringIO()):
            Analyze.cosmic_fit(samples=samples, output=str(output), make_plots=False, cpu=cpu)
        return output

    def test_parallel_log_identical_to_sequential(self, many_samples, tmp_path):
        sequential = self._fit(many_samples, tmp_path / "cpu1", 1)
        parallel = self._fit(many_samples, tmp_path / "cpu4", 4)
        assert _assignment_log(parallel) == _assignment_log(sequential)

    def test_no_temporary_files_left(self, many_samples, tmp_path):
        out = self._fit(many_samples, tmp_path, 4)
        assert sorted(os.listdir(out / "Assignment_Solution" / "Solution_Stats")) == [
            "Assignment_Solution_Samples_Stats.txt",
            "Assignment_Solution_Signature_Assignment_log.txt",
        ]


# ─── previous results in the same output folder ──────────────────────────────────────────────

PREVIOUS_RUN = re.compile(r"^Assignment_Solution_previous_run_\d{8}-\d{6}$")


def _fit_quiet(fn, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(make_plots=False, cpu=1, **kwargs)
    return buf.getvalue()


class TestPreviousResults:
    @pytest.fixture(scope="class")
    def two_runs(self, inputs, tmp_path_factory):
        d = tmp_path_factory.mktemp("two_runs")
        second = d / "second_samples.txt"
        inputs["samples"][["S2"]].rename(columns={"S2": "Z"}).to_csv(second, sep="\t")
        out = d / "out"
        _fit_quiet(Analyze.cosmic_fit, samples=inputs["samples_path"], output=str(out), export_probabilities=True)
        printed = _fit_quiet(Analyze.cosmic_fit, samples=str(second), output=str(out), export_probabilities=False)
        archived = [name for name in os.listdir(out) if PREVIOUS_RUN.match(name)]
        return {"out": out, "printed": printed, "archived": archived, "first": inputs["samples_path"]}

    def test_previous_solution_moved_aside(self, two_runs):
        assert len(two_runs["archived"]) == 1
        previous = two_runs["out"] / two_runs["archived"][0]
        acts = pd.read_csv(previous / "Activities" / "Assignment_Solution_Activities.txt", sep="\t", index_col=0)
        assert sorted(acts.index) == ["S1", "S2", "S3"]
        assert (previous / "Activities" / "Decomposed_MutationType_Probabilities.txt").is_file()

    def test_new_solution_holds_only_new_results(self, two_runs):
        solution = two_runs["out"] / "Assignment_Solution"
        assert list(_assignment_activities(two_runs["out"]).index) == ["Z"]
        assert not (solution / "Activities" / "Decomposed_MutationType_Probabilities.txt").exists()

    def test_previous_metadata_kept_with_its_solution(self, two_runs):
        previous = two_runs["out"] / two_runs["archived"][0]
        with open(previous / "JOB_METADATA_SPA.txt") as fh:
            assert "samples: " + two_runs["first"] in fh.read()

    def test_move_is_reported(self, two_runs):
        message = "Previous results in Assignment_Solution were moved to {}.".format(two_runs["archived"][0])
        assert message in two_runs["printed"]
        with open(two_runs["out"] / "JOB_METADATA_SPA.txt") as fh:
            assert message in fh.read()

    def test_other_mode_solution_kept_with_its_metadata(self, inputs, tmp_path):
        _fit_quiet(Analyze.cosmic_fit, samples=inputs["samples_path"], output=str(tmp_path))
        _fit_quiet(Analyze.denovo_fit, samples=inputs["samples_path"], signatures=inputs["denovo_path"],
                   output=str(tmp_path))
        assert not [name for name in os.listdir(tmp_path) if "_previous_run_" in name]
        with open(tmp_path / "Assignment_Solution" / "JOB_METADATA_SPA.txt") as fh:
            assert "cosmic_fit_option: True" in fh.read()
        with open(tmp_path / "De_Novo_Solution" / "JOB_METADATA_SPA.txt") as fh:
            assert "denovo_refit_option: True" in fh.read()

    def test_extractor_call_moves_nothing(self, tmp_path):
        _extractor_call(tmp_path, samples_as_frame=False)
        _extractor_call(tmp_path, samples_as_frame=False)
        suggested = tmp_path / "SBS96" / "Suggested_Solution"
        assert sorted(os.listdir(suggested)) == ["COSMIC_SBS96_Decomposed_Solution", "SBS96_De-Novo_Solution"]


class TestArchivePreviousSolutions:
    def test_moves_existing_folders_and_skips_missing(self, tmp_path):
        from SigProfilerAssignment.decomposition import archive_previous_solutions
        (tmp_path / "Assignment_Solution").mkdir()
        messages = archive_previous_solutions(
            [str(tmp_path / "Assignment_Solution"), str(tmp_path / "De_Novo_Solution")], "20261201-171500")
        assert sorted(os.listdir(tmp_path)) == ["Assignment_Solution_previous_run_20261201-171500"]
        assert messages == ["Previous results in Assignment_Solution were moved to "
                            "Assignment_Solution_previous_run_20261201-171500."]

    def test_same_timestamp_gets_a_suffix(self, tmp_path):
        from SigProfilerAssignment.decomposition import archive_previous_solutions
        for _ in range(2):
            (tmp_path / "Assignment_Solution").mkdir()
            archive_previous_solutions([str(tmp_path / "Assignment_Solution")], "20261201-171500")
        assert sorted(os.listdir(tmp_path)) == ["Assignment_Solution_previous_run_20261201-171500",
                                                "Assignment_Solution_previous_run_20261201-171500_2"]


# ─── settings recorded in JOB_METADATA_SPA.txt ──────────────────────────────────────────────

def _metadata(output):
    with open(os.path.join(output, "JOB_METADATA_SPA.txt")) as fh:
        return fh.read()


class TestMetadataSettings:
    def test_assignment_settings(self, cosmic_run):
        text = _metadata(cosmic_run)
        for line in ("\tconnected_sigs: True\n", "\tadd_background_signatures: True\n",
                     "\texclude_signature_subgroups: None\n", "\texport_probabilities_per_mutation: False\n",
                     "\tmake_plots: False\n", "\tsample_reconstruction_plots: False\n"):
            assert line in text, line

    def test_library_versions(self, cosmic_run):
        text = _metadata(cosmic_run)
        for name in ("Scipy version: ", "Matplotlib version: ", "Joblib version: "):
            assert name in text, name

    def test_signatures_path(self, denovo_run, inputs):
        assert "\tsignatures: {}\n".format(inputs["denovo_path"]) in _metadata(denovo_run)

    def test_signature_database_path(self, inputs, tmp_path):
        _run(Analyze.cosmic_fit, tmp_path, samples=inputs["samples_path"], signature_database=inputs["db_path"])
        assert "\tsignature_database: {}\n".format(inputs["db_path"]) in _metadata(tmp_path)

    def test_no_signature_lines_when_not_given(self, cosmic_run):
        text = _metadata(cosmic_run)
        assert "\tsignatures: " not in text
        assert "\tsignature_database: " not in text
