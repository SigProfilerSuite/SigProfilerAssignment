#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 19 12:21:06 2019

@author: mishugeb
"""

from cmath import cos
import datetime
import platform

from SigProfilerAssignment import decompose_subroutines as sub
from SigProfilerAssignment.DecompositionPlots import PlotDecomposition as plot_decomp
import SigProfilerAssignment

import shutil

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import SigProfilerMatrixGenerator
from SigProfilerMatrixGenerator.scripts import (
    SigProfilerMatrixGeneratorFunc as datadump,
)
from SigProfilerMatrixGenerator.scripts import CNVMatrixGenerator as scna
from sigProfilerPlotting import sigProfilerPlotting as sigPlot
import sigProfilerPlotting
import os, sys
from pypdf import PdfWriter, PdfReader
from pdf2image import convert_from_path
import time
from pathlib import Path


def get_storage_dir(volume=None):
    """
    Get the directory for saving/loading storage files.

    :param volume: Optional; User specified directory for saving/loading storage files. SIGPROFILERASSIGNMENT_VOLUME takes precedence over this parameter.
    :return: The absolute path to the directory to be used for saving/loading storage files as a string, or None if no directory is specified.
    """
    # Environment variable name
    env_var_name = "SIGPROFILERASSIGNMENT_VOLUME"

    # Check if the environment variable is set
    env_directory = os.getenv(env_var_name)

    # Determine the directory to use
    if env_directory:
        storage_dir = Path(env_directory)
    elif volume:
        storage_dir = Path(volume)
    else:
        storage_dir = None

    # Create the directory if it is not None and does not exist
    if storage_dir:
        storage_dir.mkdir(parents=True, exist_ok=True)
        return str(storage_dir.resolve())

    return None


def convert_PDF_to_PNG(input_file_name, output_directory, page_names):
    """
    Converts each page of the PDF to a PNG image with names from page_names.
    Requires the 'pdf2image' Python package and the 'poppler' binary.

    Parameters:
    - input_file_name (str): Path to the input PDF file.
    - output_directory (str): Directory where PNGs will be saved.
    - page_names (List[str]): List of names (without extensions) to name PNGs.
    """
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    # Convert PDF pages to PIL images
    try:
        images = convert_from_path(input_file_name, dpi=300)
    except Exception as e:
        raise RuntimeError(f"Error converting PDF to images: {e}")

    if len(images) != len(page_names):
        raise ValueError(
            "Error: The number of samples and number of plots do not match."
        )

    for image, sample_name in zip(images, page_names):
        output_path = os.path.join(output_directory, sample_name + ".png")
        image.save(output_path, "PNG")


# Create sample reconstruction plots
def generate_sample_reconstruction(
    cosmic_sigs,
    samples_input,
    activities,
    output_dir,
    recon_output_types,
    execution_parameters,
):
    # recon_output_types does the following:
    #       pdf     = pdf generation
    #       both    = pdf generation + png conversion
    #       png     = pdf generation + png conversion + pdf removal
    project = "test_run"
    mtype = "96"
    is_custom_database = execution_parameters.get("signature_database") is not None
    cosmic_version_label = (
        "Custom" if is_custom_database else str(execution_parameters["cosmic_version"])
    )

    final_pdf = PdfWriter()
    samples = samples_input.copy(deep=True)
    samples.reset_index(inplace=True)
    for sample_name in samples.columns[1:]:
        # basis names and their corresponding weights
        subset = activities[activities["Samples"] == sample_name]
        subset = subset.loc[:, (subset != 0).any(axis=0)]
        basis_names = (
            subset[subset["Samples"].str.contains(sample_name)].columns[1:].tolist()
        )
        # subset has one row: take scalars (pandas >= 3 does not convert a Series with int())
        recon_tmb = subset.select_dtypes(include=["number"]).sum(axis=1).iloc[0]
        weights = []
        for i in range(len(basis_names)):
            weights.append(
                str(
                    float(
                        "{0:.6f}".format(
                            100 * int(subset[basis_names[i]].iloc[0]) / int(recon_tmb)
                        )
                    )
                )
                + "%"
            )

        names_copy = basis_names.copy()
        names_copy.insert(0, cosmic_sigs.columns[0])
        result = plot_decomp.run_PlotSSDecomposition(
            samples[[samples.columns[0], sample_name]],
            sample_name,
            cosmic_sigs[names_copy],
            basis_names,
            weights,
            output_dir,
            project,
            mtype,
            genome_build=execution_parameters["reference_genome"],
            cosmic_version=cosmic_version_label,
            exome=execution_parameters["exome"],
            volume=get_storage_dir(execution_parameters["volume"]),
            use_custom_basis=is_custom_database,
        )

        result.seek(0)
        reader = PdfReader(result)
        for page in reader.pages:
            final_pdf.add_page(page)

    pdf_output_path = os.path.join(
        output_dir, "Reconstructed_Sample_Plots_" + str(mtype) + ".pdf"
    )
    web_png_path = os.path.join(output_dir, "WebPNGs")

    # write out pdf
    final_pdf.write(pdf_output_path)

    # write out pngs if png (then remove the pdf), or keep both
    if recon_output_types.lower() == "png" or recon_output_types.lower() == "both":
        convert_PDF_to_PNG(pdf_output_path, web_png_path, samples.columns[1:])
        if recon_output_types.lower() == "png":
            # remove the PDF
            os.remove(pdf_output_path)

    return pdf_output_path


def archive_previous_solutions(directories, timestamp):
    """Rename existing solution folders to <folder>_previous_run_<timestamp> (with _2, _3... if that
    name exists), so that a new run never mixes its outputs with those of a previous run. Missing
    folders are skipped. Returns one message per renamed folder."""
    messages = []
    for directory in directories:
        directory = os.path.normpath(directory)
        if not os.path.isdir(directory):
            continue
        base = "{}_previous_run_{}".format(directory, timestamp)
        target, n = base, 1
        while os.path.exists(target):
            n += 1
            target = "{}_{}".format(base, n)
        os.rename(directory, target)
        messages.append(
            "Previous results in {} were moved to {}.".format(
                os.path.basename(directory), os.path.basename(target)
            )
        )
    return messages


def record_parameters(sysdata, execution_parameters, start_time):
    sysdata.write("\n--------------EXECUTION PARAMETERS--------------\n")
    sysdata.write("INPUT DATA\n")
    sysdata.write("\tinput_type: {}\n".format(execution_parameters["input_type"]))
    sysdata.write("\toutput: {}\n".format(execution_parameters["output"]))
    if isinstance(execution_parameters["samples"], str):
        sysdata.write("\tsamples: {}\n".format(execution_parameters["samples"]))
    else:
        sysdata.write("\tsamples: {}\n".format(type(execution_parameters["samples"])))
    for key in ("signatures", "signature_database"):
        value = execution_parameters.get(key)
        if value is not None:
            if not isinstance(value, (str, os.PathLike)):
                value = type(value)
            sysdata.write("\t{}: {}\n".format(key, value))

    sysdata.write("\tcpu: {}\n".format(execution_parameters["cpu"]))
    if execution_parameters["volume"] is not None:
        sysdata.write("\tvolume: {}\n".format(execution_parameters["volume"]))
    if execution_parameters.get("matrix_output") is not None:
        sysdata.write("\tmatrix_output: {}\n".format(execution_parameters["matrix_output"]))
    if execution_parameters["input_type"].lower() == "vcf" and "seqInfo" in execution_parameters:
        sysdata.write("\tseqInfo: {}\n".format(execution_parameters["seqInfo"]))
    sysdata.write(
        "\treference_genome: {}\n".format(execution_parameters["reference_genome"])
    )
    sysdata.write("\tcontext_types: {}\n".format(execution_parameters["context_type"]))
    sysdata.write("\texome: {}\n".format(execution_parameters["exome"]))

    sysdata.write("COSMIC MATCH\n")
    sysdata.write(
        "\tcosmic_version: {}\n".format(execution_parameters["cosmic_version"])
    )
    sysdata.write(
        "\tnnls_add_penalty: {}\n".format(execution_parameters["nnls_add_penalty"])
    )
    sysdata.write(
        "\tnnls_remove_penalty: {}\n".format(
            execution_parameters["nnls_remove_penalty"]
        )
    )
    sysdata.write(
        "\tinitial_remove_penalty: {}\n".format(
            execution_parameters["initial_remove_penalty"]
        )
    )
    sysdata.write(
        "\tde_novo_fit_penalty: {}\n".format(
            execution_parameters["de_novo_fit_penalty"]
        )
    )
    sysdata.write(
        "\texport_probabilities: {}\n".format(
            execution_parameters["export_probabilities"]
        )
    )
    sysdata.write(
        "\tcollapse_to_SBS96: {}\n".format(execution_parameters["collapse_to_SBS96"])
    )
    sysdata.write(
        "\tdenovo_refit_option: {}\n".format(
            execution_parameters["denovo_refit_option"]
        )
    )
    sysdata.write(
        "\tdecompose_fit_option: {}\n".format(
            execution_parameters["decompose_fit_option"]
        )
    )
    sysdata.write(
        "\tcosmic_fit_option: {}\n".format(execution_parameters["cosmic_fit_option"])
    )
    for key in (
        "connected_sigs",
        "add_background_signatures",
        "exclude_signature_subgroups",
        "export_probabilities_per_mutation",
        "make_plots",
        "sample_reconstruction_plots",
    ):
        if key in execution_parameters:
            sysdata.write("\t{}: {}\n".format(key, execution_parameters[key]))
    sysdata.write("\n-------Analysis Progress------- \n")
    sysdata.write("[{}] Analysis started: \n".format(str(start_time).split(".")[0]))


def spa_analyze(
    samples,
    output,
    input_type="matrix",
    context_type="96",
    signatures=None,
    signature_database=None,
    decompose_fit_option=True,
    denovo_refit_option=True,
    cosmic_fit_option=True,
    nnls_add_penalty=0.05,
    nnls_remove_penalty=0.01,
    initial_remove_penalty=0.05,
    de_novo_fit_penalty=0.02,
    genome_build="GRCh37",
    cosmic_version=3.6,
    make_plots=True,
    collapse_to_SBS96=True,
    connected_sigs=True,
    verbose=False,
    devopts=None,
    new_signature_thresh_hold=0.8,
    exclude_signature_subgroups=None,
    exome=False,
    export_probabilities=True,
    export_probabilities_per_mutation=False,
    sample_reconstruction_plots=None,
    make_metadata=True,
    volume=None,
    cpu=-1,
    add_background_signatures=True,
    matrix_output=None,
    seqInfo=True,
):
    """
    Decomposes the De Novo Signatures into COSMIC Signatures and assigns COSMIC signatures into samples.

    Parameters:

        signatures: A string. Path to a  tab delimited file that contains the signaure table where the rows are mutation types and colunms are signature IDs.
        activities: A string. Path to a tab delimilted file that contains the activity table where the rows are sample IDs and colunms are signature IDs.
        samples: A string. Path to a tab delimilted file that contains the activity table where the rows are mutation types and colunms are sample IDs.
        output: A string. Path to the output folder.
        genome_build = A string. The reference genome build. List of supported genomes: "GRCh37", "GRCh38", "mm9", "mm10", "mm39", "rn6", and "rn7". The default value is "GRCh37". If the selected genome is not in the supported list, the default genome will be used.
        verbose = Boolean. Prints statements. Default value is False.
        exome = Boolean. Defines if the exome renormalized signatures will be used. The default value is False.
        sample_reconstruction_plots (str): Select output format for sample reconstruction plots. Valid options are {'pdf', 'png', 'both', 'none'}. Default is 'none'.
        matrix_output = A string. Folder for the intermediate files built from VCF or segment input (matrices, logs and sequence information). The default None writes them next to the input, as in earlier versions.
        seqInfo = Boolean. For VCF input, write the sequence information files needed by export_probabilities_per_mutation. The default value is True.

    Values:
        The files below will be generated in the output folder.

        Cluster_of_Samples.txt
        comparison_with_global_ID_signatures.csv
        Decomposed_Solution_Activities.txt
        Decomposed_Solution_Samples_stats.txt
        Decomposed_Solution_Signatures.txt
        decomposition_logfile.txt
        dendogram.pdf
        Mutation_Probabilities.txt
        Signature_assaignment_logfile.txt
        Signature_plot[MutatutionContext]_plots_Decomposed_Solution.pdf

    Example:
        >>>from SigProfilerExtractor import decomposition as decomp
        >>>signatures = "path/to/dDe_Novo_Solution_Signatures.txt"
        >>>activities="path/to/De_Novo_Solution_Activities.txt"
        >>>samples="path/to/Samples.txt"
        >>>output="name or path/to/output.txt"
        decomp.decompose(signatures, activities, samples, output, genome_build="GRCh37", verbose=False)

    """

    volume = get_storage_dir(volume)

    if devopts == None:
        layer_directory1 = output + "/De_Novo_Solution"
        layer_directory2 = output + "/Decompose_Solution"
        layer_directory3 = output + "/Assignment_Solution"
    else:
        layer_directory1 = devopts["denovo_outpath"]
        layer_directory2 = devopts["decompose_outpath"]
        layer_directory3 = devopts["Assignment_outpath"]

    if (
        denovo_refit_option == True or decompose_fit_option == True
    ) and signatures is None:
        raise Exception(
            "If denovo_refit or decompose_fit is True, signatures cannot be empty"
        )

    is_vcf = input_type.lower() == "vcf"
    is_seg = input_type.split(":")[0].lower() == "seg"
    if is_vcf and not seqInfo and export_probabilities and export_probabilities_per_mutation:
        raise ValueError(
            "seqInfo=False cannot be combined with export_probabilities_per_mutation=True: "
            "the per-mutation probabilities are computed from the sequence information files."
        )
    if (is_vcf or is_seg) and matrix_output is None:
        # without matrix_output the intermediate files go next to the input
        input_folder = samples if is_vcf else os.path.dirname(os.path.abspath(samples))
        if os.path.isdir(input_folder) and not os.access(input_folder, os.W_OK):
            raise PermissionError(
                "Cannot write intermediate files next to the input ({}). "
                "Use matrix_output to choose another folder.".format(input_folder)
            )

    if is_vcf:
        project_name = "Input_vcffiles"
        vcf_context = context_type
        data = datadump.SigProfilerMatrixGeneratorFunc(
            project_name,
            genome_build,
            samples,
            exome=exome,
            bed_file=None,
            chrom_based=False,
            plot=False,
            gs=False,
            volume=volume,
            seqInfo=seqInfo,
            output_directory=matrix_output,
        )
        genomes = data[vcf_context]

    elif is_seg:
        cnv_file_type = input_type.split(":")[1].upper()
        context_type = "CNV48"
        if matrix_output is None:
            cnv_output = os.path.dirname(os.path.abspath(samples))
        else:
            cnv_output = matrix_output
        genomes = scna.generateCNVMatrix(
            cnv_file_type, samples, cnv_file_type, os.path.join(cnv_output, "")
        )
        genomes = genomes.set_index("MutationType")

    elif input_type.lower() == "matrix":
        if isinstance(samples, (str, os.PathLike)):
            if not os.path.isfile(samples):
                raise FileNotFoundError(
                    "Input samples file not found: '{}'. "
                    "Check the path passed in 'samples'.".format(samples)
                )
            genomes = pd.read_csv(samples, sep="\t", index_col=0)
        else:
            # DataFrame or array input is used as given
            genomes = samples
    else:
        raise ValueError("Invalid input_type specified: '{}'".format(input_type))

    # validate the input mutation counts; warnings are printed now and recorded in the metadata
    input_warnings = sub.check_samples_matrix(genomes, allow_proportions=decompose_fit_option == True)
    # samples without mutations cannot be assigned: remove them (all modes) and say so
    genomes, zero_samples_warning = sub.drop_zero_samples(genomes)
    if zero_samples_warning:
        input_warnings.append(zero_samples_warning)
    for message in input_warnings:
        print(message)

    mutation_type = str(genomes.shape[0])
    m = mutation_type

    # Re-indexing the input matrix file by using process_input function from SigProfilePlotting
    genomes = sigPlot.process_input(genomes, m)

    m_for_subgroups = ""
    if m == "96" or m == "288" or m == "1536":
        m_for_subgroups = "SBS"
    if m == "78":
        m_for_subgroups = "DBS"
    if m == "83":
        m_for_subgroups = "ID"

    default_subgroups_dict = {
        "MMR_deficiency_signatures": False,
        "POL_deficiency_signatures": False,
        "HR_deficiency_signatures": False,
        "BER_deficiency_signatures": False,
        "Chemotherapy_signatures": False,
        "Immunosuppressants_signatures": False,
        "Treatment_signatures": False,
        "APOBEC_signatures": False,
        "Tobacco_signatures": False,
        "UV_signatures": False,
        "AA_signatures": False,
        "Colibactin_signatures": False,
        "Artifact_signatures": False,
        "Lymphoid_signatures": False,
    }

    default_subgroups_siglists = {
        "MMR_deficiency_signatures": {
            "SBS": ["6", "14", "15", "20", "21", "26", "44"],
            "DBS": ["7", "10"],
            "ID": ["7"],
        },
        "POL_deficiency_signatures": {
            "SBS": ["10a", "10b", "10c", "10d"],
            "DBS": ["3"],
            "ID": [],
        },
        "HR_deficiency_signatures": {"SBS": ["3"], "DBS": ["13"], "ID": ["6"]},
        "BER_deficiency_signatures": {"SBS": ["30", "36"], "DBS": [], "ID": []},
        "Chemotherapy_signatures": {
            "SBS": ["11", "25", "31", "35", "86", "87", "90", "99"],
            "DBS": ["5"],
            "ID": [],
        },
        "Immunosuppressants_signatures": {"SBS": ["32"], "DBS": [], "ID": []},
        "Treatment_signatures": {
            "SBS": ["11", "25", "31", "32", "35", "86", "87", "90", "99", "113"],
            "DBS": ["5"],
            "ID": [],
        },
        "APOBEC_signatures": {"SBS": ["2", "13"], "DBS": [], "ID": []},
        "Tobacco_signatures": {"SBS": ["4", "29", "92", "100", "109"], "DBS": ["2"], "ID": ["3"]},
        "UV_signatures": {
            "SBS": ["7a", "7b", "7c", "7d", "38"],
            "DBS": ["1"],
            "ID": ["13"],
        },
        "AA_signatures": {"SBS": ["22", "22a", "22b", "22c"], "DBS": ["20"], "ID": ["23"]},
        "Colibactin_signatures": {"SBS": ["88"], "DBS": [], "ID": ["18"]},
        "Artifact_signatures": {
            "SBS": [
                "27",
                "43",
                "45",
                "46",
                "47",
                "48",
                "49",
                "50",
                "51",
                "52",
                "53",
                "54",
                "55",
                "56",
                "57",
                "58",
                "59",
                "60",
                "95",
            ],
            "DBS": ["14"],
            "ID": [],
        },
        "Lymphoid_signatures": {"SBS": ["9", "84", "85"], "DBS": [], "ID": []},
    }

    signature_subgroups_dict = default_subgroups_dict.copy()
    if exclude_signature_subgroups == None:
        pass
    else:
        if type(exclude_signature_subgroups) is not list:
            raise ValueError(
                "exclude_signature_subgroups input should be a list of appropriate flags, please refer to documentation."
            )
        else:
            for key in default_subgroups_dict:
                if key in exclude_signature_subgroups:
                    signature_subgroups_dict[key] = True

    sig_exclusion_list = []
    if exclude_signature_subgroups == None:
        sig_exclusion_list = []
    else:
        for key in signature_subgroups_dict:
            if signature_subgroups_dict[key]:
                sig_exclusion_list.append(
                    default_subgroups_siglists[key][m_for_subgroups]
                )

    sig_exclusion_list = [item for sublist in sig_exclusion_list for item in sublist]

    try:
        if not os.path.exists(output):
            os.makedirs(output)
    except:
        print("The {} folder could not be created".format("output"))

    # solution folders written by this run; one left by a previous run is renamed so that the
    # outputs of two runs are never mixed (SigProfilerExtractor manages its own folders)
    run_directories = [
        directory
        for directory, used in (
            (layer_directory1, denovo_refit_option),
            (layer_directory2, decompose_fit_option),
            (layer_directory3, cosmic_fit_option),
        )
        if used
    ]
    if devopts is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        for message in archive_previous_solutions(run_directories, timestamp):
            print(message)
            input_warnings.append(message)

    start_time = datetime.datetime.now()  # start time

    execution_parameters = {
        "input_type": input_type,
        "context_type": context_type,
        "signatures": signatures,
        "signature_database": signature_database,
        "denovo_refit_option": denovo_refit_option,
        "decompose_fit_option": decompose_fit_option,
        "cosmic_fit_option": cosmic_fit_option,
        "output": output,
        "samples": samples,
        "reference_genome": genome_build,
        "cosmic_version": cosmic_version,
        "context_type": context_type,
        "exome": exome,
        "nnls_add_penalty": nnls_add_penalty,
        "nnls_remove_penalty": nnls_remove_penalty,
        "initial_remove_penalty": initial_remove_penalty,
        "de_novo_fit_penalty": de_novo_fit_penalty,
        "collapse_to_SBS96": collapse_to_SBS96,
        "export_probabilities": export_probabilities,
        "make_plots": make_plots,
        "volume": volume,
        "cpu": cpu,
        "connected_sigs": connected_sigs,
        "add_background_signatures": add_background_signatures,
        "exclude_signature_subgroups": exclude_signature_subgroups,
        "export_probabilities_per_mutation": export_probabilities_per_mutation,
        "sample_reconstruction_plots": sample_reconstruction_plots,
        "matrix_output": matrix_output,
        "seqInfo": seqInfo,
    }

    if make_metadata:
        # create JOB_METADATA_SPA
        sysdata = open(os.path.join(output, "JOB_METADATA_SPA.txt"), "w")
        sysdata.write("THIS FILE CONTAINS THE METADATA ABOUT SYSTEM AND RUNTIME\n\n\n")
        sysdata.write("-------System Info-------\n")
        sysdata.write(
            "Operating System Name: "
            + platform.uname()[0]
            + "\n"
            + "Nodename: "
            + platform.uname()[1]
            + "\n"
            + "Release: "
            + platform.uname()[2]
            + "\n"
            + "Version: "
            + platform.uname()[3]
            + "\n"
        )
        sysdata.write("\n-------Python and Package Versions------- \n")
        sysdata.write(
            "Python Version: "
            + str(platform.sys.version_info.major)
            + "."
            + str(platform.sys.version_info.minor)
            + "."
            + str(platform.sys.version_info.micro)
            + "\n"
        )
        sysdata.write(
            "SigProfilerPlotting Version: " + sigProfilerPlotting.__version__ + "\n"
        )
        sysdata.write(
            "SigProfilerMatrixGenerator Version: "
            + SigProfilerMatrixGenerator.__version__
            + "\n"
        )
        sysdata.write(
            "SigProfilerAssignment Version: " + SigProfilerAssignment.__version__ + "\n"
        )
        sysdata.write("Pandas version: " + pd.__version__ + "\n")
        sysdata.write("Numpy version: " + np.__version__ + "\n")
        sysdata.write("Scipy version: " + scipy.__version__ + "\n")
        sysdata.write("Matplotlib version: " + matplotlib.__version__ + "\n")
        sysdata.write("Joblib version: " + joblib.__version__ + "\n")
        record_parameters(sysdata, execution_parameters, start_time)
        sysdata.close()
        if input_warnings:
            with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                for message in input_warnings:
                    sysdata.write("\n " + message)
    # Add sequence parameter to control the tmbplot y-axis scale
    if exome == True:
        sequence = "exome"
    else:
        sequence = "genome"

        #################
        # Denovo refiting #
        #################

    if denovo_refit_option == True:
        if isinstance(signatures, (str, os.PathLike)):
            if not os.path.isfile(signatures):
                raise FileNotFoundError(
                    "Input signatures file not found: '{}'. "
                    "Check the path passed in 'signatures'.".format(signatures)
                )
            processAvg = pd.read_csv(signatures, sep="\t", index_col=0)
        else:
            # DataFrame input is used as given
            processAvg = signatures
        # match the signature rows to the sample contexts by label
        if devopts == None and isinstance(processAvg, pd.DataFrame):
            processAvg = sub.align_signatures_to_contexts(
                processAvg, genomes.index, "The matrix passed in 'signatures'", "'signatures'"
            )

        if devopts == None:
            listOfSignatures = processAvg.columns
            index = genomes.index
            colnames = genomes.columns
        else:
            listOfSignatures = devopts["listOfSignatures"]
            index = devopts["index"]
            colnames = devopts["colnames"]
            # Convert index to pandas Index to handle StringArray compatibility in Python 3.12+
            # StringArray is unhashable and cannot be used directly with set_index
            if isinstance(index, str):
                # If it's a column name, use set_index normally
                genomes = genomes.set_index(index)
            else:
                # Convert to list first, then create pandas Index and assign directly
                if hasattr(index, 'tolist'):
                    index_list = index.tolist()
                else:
                    index_list = list(index)
                # Assign index directly instead of using set_index to avoid column lookup
                genomes.index = pd.Index(index_list)
            genomes.columns = colnames
            # genomes = genomes.rename_axis("Mutation Types", axis="columns")

        # creating list of mutational type to sync with the vcf type input
        if mutation_type == "78":
            mutation_context = "DBS78"
        elif mutation_type == "83":
            mutation_context = "ID83"
        elif mutation_type == "48":
            mutation_context = "CNV48"
        elif mutation_type == "32":
            mutation_context = "SV32"
        else:
            mutation_context = "SBS" + mutation_type
        try:
            allsigids = processAvg.columns.to_list()
        except:
            allsigids = list(listOfSignatures)
        processAvg = np.array(processAvg)
        signature_names = sub.make_letter_ids(
            idlenth=processAvg.shape[1], mtype=mutation_context
        )

        # create the folder for the final solution/ De Novo Solution
        exposureAvg_dummy = (
            pd.DataFrame(
                np.ones((processAvg.shape[1], genomes.shape[1])),  # only the non-zero pattern is used
                index=listOfSignatures,
                columns=colnames.to_list(),
            )
            .transpose()
            .rename_axis("Samples")
        )
        exposureAvg = exposureAvg_dummy
        exposureAvg.columns = signature_names

        refit_denovo_signatures = True
        init_rem_denovo = 0.0

        # make the texts for signature plotting
        # layer_directory1 = output+"/De_Novo_Solution"
        try:
            if not os.path.exists(layer_directory1):
                os.makedirs(layer_directory1)
        except:
            print("The {} folder could not be created".format("De_Novo_Solution"))

        listOfSignatures = sub.make_letter_ids(
            idlenth=processAvg.shape[1], mtype=mutation_context
        )
        genomes = pd.DataFrame(genomes)
        denovo_exposureAvg = np.array(exposureAvg.T)
        print("\n De Novo Fitting .....")
        current_time_start = datetime.datetime.now()
        if make_metadata:
            with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                sysdata.write("\n De Novo Fitting .....")

        # exposureAvg = sub.make_final_solution(processAvg, genomes, listOfSignatures, layer_directory1, mutation_type, index,\
        # colnames,denovo_exposureAvg  = denovo_exposureAvg, add_penalty=nnls_add_penalty, remove_penalty=nnls_remove_penalty, initial_remove_penalty=initial_remove_penalty, de_novo_fit_penalty=de_novo_fit_penalty, connected_sigs=connected_sigs, refit_denovo_signatures=refit_denovo_signatures)
        #
        #######
        attribution = {}
        for i in allsigids:
            attribution[i] = [i]
        # only for SBS96
        if mutation_type == "96" or mutation_type == "288" or mutation_type == "1536":
            if add_background_signatures:
                background_sigs = sub.get_indeces(list(allsigids), ["SBS1", "SBS5"])
            else:
                background_sigs = []
            # add connected signatures
            # different_signatures = ss.add_connected_sigs(different_signatures, list(signames))
        # for other contexts
        else:
            background_sigs = []
        exposureAvg_dummy = (
            pd.DataFrame(
                np.ones((processAvg.shape[1], genomes.shape[1])),  # only the non-zero pattern is used
                index=allsigids,
                columns=colnames.to_list(),
            )
            .transpose()
            .rename_axis("Samples")
        )

        if devopts == None:
            exposureAvg = sub.make_final_solution(
                processAvg,
                genomes,
                allsigids,
                layer_directory1,
                mutation_type,
                index,
                colnames,
                cosmic_sigs=True,
                attribution=attribution,
                denovo_exposureAvg=exposureAvg_dummy,
                sequence=sequence,
                background_sigs=background_sigs,
                verbose=verbose,
                genome_build=genome_build,
                add_penalty=nnls_add_penalty,
                remove_penalty=nnls_remove_penalty,
                initial_remove_penalty=init_rem_denovo,
                connected_sigs=connected_sigs,
                refit_denovo_signatures=False,
                make_plots=make_plots,
                export_probabilities=export_probabilities,
                export_probabilities_per_mutation=export_probabilities_per_mutation,
                samples=samples,
                input_type=input_type,
                matrix_output=matrix_output,
                denovo_refit_option=denovo_refit_option,
                exome=exome,
                volume=volume,
                cpu=cpu,
            )

        else:
            signature_stabilities = devopts["signature_stabilities"]
            signature_total_mutations = devopts["signature_total_mutations"]
            signature_stats = devopts["signature_stats"]
            sequence = devopts["sequence"]
            processSTE = devopts["processSTE"]

            exposureAvg = sub.make_final_solution(
                processAvg,
                genomes,
                allsigids,
                layer_directory1,
                mutation_type,
                index,
                colnames,
                cosmic_sigs=True,
                attribution=attribution,
                denovo_exposureAvg=exposureAvg_dummy,
                sequence=sequence,
                background_sigs=background_sigs,
                verbose=verbose,
                genome_build=genome_build,
                signature_total_mutations=signature_total_mutations,
                signature_stats=signature_stats,
                add_penalty=nnls_add_penalty,
                remove_penalty=nnls_remove_penalty,
                process_std_error=processSTE,
                signature_stabilities=signature_stabilities,
                initial_remove_penalty=init_rem_denovo,
                connected_sigs=connected_sigs,
                refit_denovo_signatures=True,
                export_probabilities=export_probabilities,
                export_probabilities_per_mutation=export_probabilities_per_mutation,
                samples=samples,
                input_type=input_type,
                matrix_output=matrix_output,
                denovo_refit_option=denovo_refit_option,
                exome=exome,
                volume=volume,
                cpu=cpu,
            )

        if make_metadata:
            with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                current_time_end = datetime.datetime.now()
                sysdata.write(
                    f"\n Finished Denovo fitting! \nExecution time:{str(current_time_end-current_time_start)}\n"
                )

                #################
                # Decomposition
                #################
    if decompose_fit_option == True:
        if isinstance(signatures, (str, os.PathLike)):
            if not os.path.isfile(signatures):
                raise FileNotFoundError(
                    "Input signatures file not found: '{}'. "
                    "Check the path passed in 'signatures'.".format(signatures)
                )
            processAvg = pd.read_csv(signatures, sep="\t", index_col=0)
        else:
            # DataFrame input is used as given
            processAvg = signatures

        # without a signature_database the samples must have a COSMIC reference context
        if signature_database is None and genomes.shape[0] not in (96, 288, 1536, 78, 83, 48, 32):
            raise ValueError(
                "Input samples have {} rows (mutation contexts) and no COSMIC reference exists "
                "for that context. Provide a signature_database with the same mutation contexts "
                "as the samples (e.g. for SBS4608), or check the input matrix for missing or "
                "extra rows.".format(genomes.shape[0])
            )
        # the de novo signatures are aligned to the sample contexts below
        if processAvg.shape[0] != genomes.shape[0]:
            raise ValueError(
                "The matrix passed in 'signatures' has {} rows but the samples have {}. "
                "Samples and signatures must have the same mutation contexts.".format(
                    processAvg.shape[0], genomes.shape[0]
                )
            )
        # match the signature rows to the sample contexts by label
        if devopts == None and isinstance(processAvg, pd.DataFrame):
            processAvg = sub.align_signatures_to_contexts(
                processAvg, genomes.index, "The matrix passed in 'signatures'", "'signatures'"
            )

        if devopts == None:
            listOfSignatures = processAvg.columns
            index = genomes.index
            colnames = genomes.columns
            make_decomposition_plots = make_plots
        else:
            listOfSignatures = devopts["listOfSignatures"]
            index = devopts["index"]
            colnames = devopts["colnames"]
            # Convert index to pandas Index to handle StringArray compatibility in Python 3.12+
            # StringArray is unhashable and cannot be used directly with set_index
            if isinstance(index, str):
                # If it's a column name, use set_index normally
                genomes = genomes.set_index(index)
            else:
                # Convert to list first, then create pandas Index and assign directly
                if hasattr(index, 'tolist'):
                    index_list = index.tolist()
                else:
                    index_list = list(index)
                # Assign index directly instead of using set_index to avoid column lookup
                genomes.index = pd.Index(index_list)
            genomes.columns = colnames
            make_decomposition_plots = devopts["make_decomposition_plots"]
            # genomes = genomes.rename_axis("Mutation Types", axis="columns")

        # creating list of mutational type to sync with the vcf type input
        if mutation_type == "78":
            mutation_context = "DBS78"
        elif mutation_type == "83":
            mutation_context = "ID83"
        elif mutation_type == "48":
            mutation_context = "CNV48"
        elif mutation_type == "32":
            mutation_context = "SV32"
        else:
            mutation_context = "SBS" + mutation_type
        try:
            allsigids = processAvg.columns.to_list()
        except:
            allsigids = list(listOfSignatures)
        
        # Preserve originalProcessAvg with original column names BEFORE converting to numpy array
        # This is needed to maintain original de novo signature names in decomposition plots
        if isinstance(processAvg, pd.DataFrame):
            originalProcessAvg = processAvg.copy()
        else:
            originalProcessAvg = pd.DataFrame(
                processAvg, index=index, columns=listOfSignatures
            )
        
        processAvg = np.array(processAvg)
        signature_names = sub.make_letter_ids(
            idlenth=processAvg.shape[1], mtype=mutation_context
        )
        
        # Use original signature names if available (preserve original names regardless of database type)
        # This ensures exposureAvg column names match attribution dictionary keys
        if originalProcessAvg is not None and hasattr(originalProcessAvg, 'columns') and len(originalProcessAvg.columns) > 0:
            # Use original column names from the signatures file
            exposure_signature_names = list(listOfSignatures)
        else:
            # Fallback to default naming convention
            exposure_signature_names = signature_names

        exposureAvg_dummy = (
            pd.DataFrame(
                np.ones((processAvg.shape[1], genomes.shape[1])),  # only the non-zero pattern is used
                index=listOfSignatures,
                columns=colnames.to_list(),
            )
            .transpose()
            .rename_axis("Samples")
        )
        exposureAvg = exposureAvg_dummy
        exposureAvg.columns = exposure_signature_names

        #############################
        # layer_directory2 = output+"/Decompose_Solution"
        try:
            if not os.path.exists(layer_directory2):
                os.makedirs(layer_directory2)
        except:
            print("The {} folder could not be created".format("Decomposed_Solution"))

        # collapse extended SBS contexts (SBS288, SBS1536, SBS4608, ...) into SBS96 only for the
        # decomposition; the de novo signatures are aligned to the sample contexts
        if collapse_to_SBS96 == True and sub.is_extended_sbs(index):
            # np.array copies: the decomposition writes into this matrix
            processAvg = np.array(sub.collapse_to_sbs96(pd.DataFrame(processAvg, index=index)))
            genomes = sub.collapse_to_sbs96(pd.DataFrame(genomes, index=index))
            index = genomes.index
            # originalProcessAvg keeps the de novo names; collapse it from its own labels
            if sub.is_extended_sbs(originalProcessAvg.index):
                originalProcessAvg = sub.collapse_to_sbs96(originalProcessAvg)
        elif collapse_to_SBS96 == True and len(index) != 96:
            message = sub.collapse_not_applicable_message(len(index))
            print(message)
            if make_metadata:
                with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                    sysdata.write("\n " + message)

        print("\n Decomposing De Novo Signatures  .....")
        current_time_start = datetime.datetime.now()
        if make_metadata:
            with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                sysdata.write("\n Decomposing De Novo Signatures  .....")
        if isinstance(signature_database, (str, os.PathLike)) and os.path.isfile(signature_database):
            try:
                database_to_check = pd.read_csv(signature_database, sep="\t", index_col=0)
            except Exception:
                database_to_check = None  # format errors are reported by signature_decomposition
            if database_to_check is not None:
                for message in sub.check_signature_database(database_to_check):
                    print(message)
                    if make_metadata:
                        with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                            sysdata.write("\n " + message)
        final_signatures = sub.signature_decomposition(
            processAvg,
            mutation_type,
            layer_directory2,
            genome_build=genome_build,
            cosmic_version=cosmic_version,
            signature_database=signature_database,
            mutation_context=mutation_context,
            add_penalty=nnls_add_penalty,
            connected_sigs=connected_sigs,
            remove_penalty=nnls_remove_penalty,
            make_decomposition_plots=make_decomposition_plots,
            originalProcessAvg=originalProcessAvg,
            new_signature_thresh_hold=new_signature_thresh_hold,
            sig_exclusion_list=sig_exclusion_list,
            exome=exome,
            m_for_subgroups=m_for_subgroups,
            volume=volume,
            add_background_signatures=add_background_signatures,
            collapse_to_SBS96=collapse_to_SBS96,
        )
        # final_signatures = sub.signature_decomposition(processAvg, m, layer_directory2, genome_build=genome_build)
        # extract the global signatures and new signatures from the final_signatures dictionary
        globalsigs = final_signatures["globalsigs"]
        globalsigs = np.array(globalsigs)
        newsigs = final_signatures["newsigs"]
        processAvg = np.hstack([globalsigs, newsigs])
        allsigids = final_signatures["globalsigids"] + final_signatures["newsigids"]
        attribution = final_signatures["dictionary"]
        background_sigs = final_signatures["background_sigs"]
        index = genomes.index
        colnames = genomes.columns

        print("\n Assigning decomposed signature")
        if make_metadata:
            with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                sysdata.write(
                    "\n [{}] Assigning decomposed signature \n".format(
                        str(start_time).split(".")[0]
                    )
                )

        result = sub.make_final_solution(
            processAvg,
            genomes,
            allsigids,
            layer_directory2,
            mutation_type,
            index,
            colnames,
            cosmic_sigs=True,
            attribution=attribution,
            denovo_exposureAvg=exposureAvg,
            sequence=sequence,
            background_sigs=background_sigs,
            verbose=verbose,
            genome_build=genome_build,
            add_penalty=nnls_add_penalty,
            remove_penalty=nnls_remove_penalty,
            initial_remove_penalty=initial_remove_penalty,
            connected_sigs=connected_sigs,
            collapse_to_SBS96=collapse_to_SBS96,
            refit_denovo_signatures=False,
            make_plots=make_plots,
            export_probabilities=export_probabilities,
            export_probabilities_per_mutation=export_probabilities_per_mutation,
            samples=samples,
            input_type=input_type,
            matrix_output=matrix_output,
            denovo_refit_option=denovo_refit_option,
            exome=exome,
            volume=volume,
            cpu=cpu,
        )

        if make_metadata:
            with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                current_time_end = datetime.datetime.now()
                sysdata.write(
                    f"\n Finished Decompose fitting! \nExecution time:{str(current_time_end-current_time_start)}\n"
                )
                #################
                # Cosmic Fitting
                #################

    if cosmic_fit_option == True:
        try:
            if not os.path.exists(layer_directory3):
                os.makedirs(layer_directory3)
        except:
            print("The {} folder could not be created".format("Assignment_Solution"))
        # if signatures == None:
        #     processAvg = sub.getProcessAvg(genomes, genome_build, "3.2")
        #     processAvg = processAvg.set_index('Type').rename_axis('MutationType')
        # else:
        #     try:
        #         processAvg = pd.read_csv(signatures,sep='\t', index_col=0)
        #     except:
        #         sys.exit("Something is wrong with the format of input signatures, Pass a text file of signatures in the format of COSMIC sig database")
        index = genomes.index
        colnames = genomes.columns
        n_input_contexts = genomes.shape[0]  # before any collapse to SBS96

        # collapse extended SBS contexts (SBS288, SBS1536, SBS4608, ...) into SBS96; the samples
        # and the signature database are collapsed separately, each from its own labels
        if collapse_to_SBS96 == True and sub.is_extended_sbs(genomes.index):
            genomes = sub.collapse_to_sbs96(pd.DataFrame(genomes, index=index))
            index = genomes.index
        elif collapse_to_SBS96 == True and genomes.shape[0] != 96:
            message = sub.collapse_not_applicable_message(genomes.shape[0])
            print(message)
            if make_metadata:
                with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                    sysdata.write("\n " + message)

        if signature_database == None:
            processAvg = sub.getProcessAvg(
                genomes,
                genome_build=genome_build,
                cosmic_version=cosmic_version,
                exome=exome,
            )[0]
            if make_metadata:
                with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                    sysdata.write(
                        "\n " + sub.cosmic_reference_message(genomes.shape[0], genome_build, cosmic_version, exome)
                    )
        else:
            if not os.path.isfile(signature_database):
                raise FileNotFoundError(
                    "Signature database file not found: '{}'. "
                    "Check the path passed in 'signature_database'.".format(signature_database)
                )
            try:
                processAvg = pd.read_csv(signature_database, sep="\t", index_col=0)
            except Exception as e:
                raise ValueError(
                    "Something is wrong with the format of signature database, Pass a text file of signatures in the format of COSMIC sig database"
                ) from e
            for message in sub.check_signature_database(processAvg):
                print(message)
                if make_metadata:
                    with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                        sysdata.write("\n " + message)
            n_database_contexts = processAvg.shape[0]
            if collapse_to_SBS96 == True and sub.is_extended_sbs(processAvg.index):
                processAvg = sub.collapse_to_sbs96(processAvg)
            # the database must describe the same contexts as the samples (both possibly collapsed)
            if processAvg.shape[0] != genomes.shape[0]:
                raise ValueError(
                    "Input samples have {} rows but signature_database has {}. "
                    "Samples and signatures must have the same mutation contexts.".format(
                        n_input_contexts, n_database_contexts
                    )
                )
            # match the database rows to the sample contexts by label
            processAvg = sub.align_signatures_to_contexts(
                processAvg, genomes.index, "signature_database", "signature_database"
            )

        # processAvg is sigdatabase: remove sigs corresponding to exclusion rules.
        sig_exclusion_list = [m_for_subgroups + items for items in sig_exclusion_list]
        if sig_exclusion_list:
            print(
                "The following signatures are excluded: "
                + " ".join(str(item) for item in sig_exclusion_list)
            )
        # #
        processAvg.drop(sig_exclusion_list, axis=1, inplace=True, errors="ignore")

        # for sample reconstruction plots; built after collapsing/exclusion so it
        # matches the signatures actually used, whether from COSMIC or a custom
        # signature_database.
        cosmic_sig_ref = processAvg.copy(deep=True)
        cosmic_sig_ref.reset_index(inplace=True)

        # processAvg= originalProcessAvg
        # index = genomes.index
        # colnames = genomes.columns
        allsigids = processAvg.columns.to_list()
        processAvg = processAvg.values
        attribution = {}
        for i in allsigids:
            attribution[i] = [i]
        # only for SBS96
        if mutation_type == "96" or mutation_type == "288" or mutation_type == "1536":
            if add_background_signatures:
                background_sigs = sub.get_indeces(list(allsigids), ["SBS1", "SBS5"])
            else:
                background_sigs = []
            # add connected signatures
            # different_signatures = ss.add_connected_sigs(different_signatures, list(signames))
        # for other contexts
        else:
            background_sigs = []
        exposureAvg_dummy = (
            pd.DataFrame(
                np.ones((processAvg.shape[1], genomes.shape[1])),  # only the non-zero pattern is used
                index=allsigids,
                columns=colnames.to_list(),
            )
            .transpose()
            .rename_axis("Samples")
        )
        print("Assigning COSMIC sigs or Signature Database ...... ")
        current_time_start = datetime.datetime.now()
        if make_metadata:
            with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                sysdata.write("\n Assigning COSMIC sigs or Signature Database ...... ")
        sub.make_final_solution(
            processAvg,
            genomes,
            allsigids,
            layer_directory3,
            mutation_type,
            index,
            colnames,
            cosmic_sigs=True,
            attribution=attribution,
            denovo_exposureAvg=exposureAvg_dummy,
            sequence=sequence,
            background_sigs=background_sigs,
            verbose=verbose,
            genome_build=genome_build,
            add_penalty=nnls_add_penalty,
            remove_penalty=nnls_remove_penalty,
            initial_remove_penalty=initial_remove_penalty,
            connected_sigs=connected_sigs,
            collapse_to_SBS96=collapse_to_SBS96,
            refit_denovo_signatures=False,
            make_plots=make_plots,
            export_probabilities=export_probabilities,
            export_probabilities_per_mutation=export_probabilities_per_mutation,
            samples=samples,
            input_type=input_type,
            matrix_output=matrix_output,
            denovo_refit_option=denovo_refit_option,
            exome=exome,
            volume=volume,
            cpu=cpu,
        )
        if make_metadata:
            with open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a") as sysdata:
                current_time_end = datetime.datetime.now()
                sysdata.write(
                    f"\n Finished Cosmic fitting! \nExecution time:{str(current_time_end-current_time_start)}\n"
                )

    recon_output_types = ["png", "pdf", "both"]
    # Generate sample reconstruction plots
    if (
        isinstance(sample_reconstruction_plots, str)
        and sample_reconstruction_plots.lower() in recon_output_types
        and mutation_type == "96"
    ):
        ss_recon_odir = os.path.join(
            layer_directory3, "Activities", "SampleReconstruction"
        )
        if not os.path.exists(ss_recon_odir):
            os.makedirs(ss_recon_odir)
        acts_path = os.path.join(
            layer_directory3, "Activities", "Assignment_Solution_Activities.txt"
        )
        cosmic_activities = pd.read_csv(acts_path, sep="\t")
        # Create sample reconstruction plots
        generate_sample_reconstruction(
            cosmic_sig_ref,
            genomes,
            cosmic_activities,
            ss_recon_odir,
            sample_reconstruction_plots,
            execution_parameters,
        )

    # Complete JOB_METADATA_SPA
    if make_metadata:
        sysdata = open(os.path.join(output, "JOB_METADATA_SPA.txt"), "a")
        end_time = datetime.datetime.now()
        sysdata.write("\n[{}] Analysis ended: \n".format(str(end_time).split(".")[0]))
        sysdata.write("\n-------Job Status------- \n")
        sysdata.write(
            "Assignment of mutational signatures completed successfully! \nTotal execution time: "
            + str(end_time - start_time).split(".")[0]
            + " \nResults can be found in: "
            + " "
            + output
            + " "
            + " folder"
        )
        sysdata.close()
        # each solution folder keeps the metadata of the run that wrote it
        if devopts is None:
            for directory in run_directories:
                if os.path.isdir(directory):
                    shutil.copyfile(
                        os.path.join(output, "JOB_METADATA_SPA.txt"),
                        os.path.join(directory, "JOB_METADATA_SPA.txt"),
                    )
        print(
            "\n\n \nYour Job Is Successfully Completed! Thank You For Using SigProfilerAssignment.\n "
        )
