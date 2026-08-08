import hashlib
import logging
import os
import time

from collections import defaultdict
from os import PathLike
from typing import DefaultDict, Optional, Union

import cyvcf2 as cv
import numpy as np
import polars as pl

from numpy.typing import NDArray
from scipy.io import mmread
from scipy.sparse import csc_matrix


_DEFAULT_VCF_PROGRESS_SECONDS = 60.0


def _genotype_digest(genotypes: NDArray) -> bytes:
    """Return a fixed-size digest without retaining the genotype array."""

    contiguous = np.ascontiguousarray(genotypes)
    digest = hashlib.blake2b(digest_size=16)
    digest.update(contiguous.dtype.str.encode())
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(memoryview(contiguous).cast("B"))
    return digest.digest()


def read_vcf(
    path: Union[str, PathLike],
    phased: bool = True,
    region: Optional[str] = None,
    flip_minor_alleles: bool = False,
    samples: Optional[list[str]] = None,
    maf_filter: float = None,
    remove_indels: bool = False,
    remove_multiallelics: bool = False,
    sex: np.array = None,
    split_multiallelics: bool = False,
    logger: Optional[logging.Logger] = None,
):
    """Load genotype calls from a VCF/BCF file into sparse CSC format.

    Rows correspond to haplotypes when `phased=True` and to diploid samples
    when `phased=False`. Columns correspond to retained variant records.

    !!! info

        When `sex` is provided, male haplotypes are treated as haploid on sex
        chromosomes and non-binary haplotype calls after filtering raise an
        assertion error.

        `flip_minor_alleles=True` rewrites columns so returned allele
        frequencies are at most $0.5$, and the accompanying `flip` vector
        records which columns were complemented.

    **Arguments:**

    - `path`: Input VCF/BCF path.
    - `phased`: If `True`, read phased haplotypes; otherwise read diploid genotype types.
    - `region`: Optional region string (`chrom:start-end`) for targeted loading.
    - `flip_minor_alleles`: If `True`, flips variants with allele frequency > 0.5.
    - `samples`: Optional sample IDs to include.
    - `maf_filter`: Optional MAF threshold for variant filtering.
    - `remove_indels`: If `True`, skip indel records.
    - `remove_multiallelics`: If `True`, skip multiallelic variants. If
      `False`, multiallelic variants raise a `ValueError`.
    - `split_multiallelics`: If `True`, emit one binary/dosage column per ALT.
      This option is mutually exclusive with `remove_multiallelics`.
    - `sex`: Optional sex vector (`0` female / `1` male) for ploidy-aware filtering.
    - `logger`: Optional logger for audit counters, timings, and duplicate warnings.

    **Returns:**

    - Tuple `(genotypes, flip, variant_info, iids)` where:
      - `genotypes` is a CSC matrix with samples/haplotypes on rows and variants on columns.
      - `flip` is a boolean array identifying minor-allele flips.
      - `variant_info` is a polars DataFrame with VCF metadata.
      - `iids` is the sample ID list from the VCF.
    - If no variants pass filters, returns `(None, None, None, None)`.

    **Raises:**

    - `ValueError`: If `samples` is provided but none are present in the VCF,
      if multiallelic removal and splitting are both enabled, or if a
      multiallelic variant is encountered without either policy enabled.
    """

    def _update_dict_from_vcf(
        var: cv.Variant, alt: str, data: DefaultDict[str, list]
    ) -> DefaultDict[str, list]:
        data["CHROM"].append(var.CHROM)
        data["POS"].append(var.POS)
        data["ID"].append(var.ID)
        data["REF"].append(var.REF)
        data["ALT"].append(alt)

        return data

    if remove_multiallelics and split_multiallelics:
        raise ValueError("remove_multiallelics and split_multiallelics are mutually exclusive")

    active_logger = logger or logging.getLogger(__name__)
    started_at = time.perf_counter()
    progress_interval_raw = os.getenv(
        "KODAMA_VCF_PROGRESS_SECONDS", str(_DEFAULT_VCF_PROGRESS_SECONDS)
    )
    try:
        progress_interval_seconds = float(progress_interval_raw)
        if progress_interval_seconds < 0:
            raise ValueError
    except ValueError:
        active_logger.warning(
            "Invalid KODAMA_VCF_PROGRESS_SECONDS=%r; using %.0f seconds",
            progress_interval_raw,
            _DEFAULT_VCF_PROGRESS_SECONDS,
        )
        progress_interval_seconds = _DEFAULT_VCF_PROGRESS_SECONDS
    last_progress_at = started_at
    counters = {
        "input_records": 0,
        "biallelic_records": 0,
        "multiallelic_records": 0,
        "emitted_columns": 0,
        "biallelic_columns_emitted": 0,
        "multiallelic_alt_columns_emitted": 0,
        "missing_call_records_removed": 0,
        "zero_carrier_alts_removed": 0,
        "exact_duplicates_removed": 0,
        "conflicting_duplicates_removed": 0,
        "indel_alts_removed": 0,
        "maf_alts_removed": 0,
    }

    if samples is not None:
        # we parse header twice; once to pull samples, and then again later on with subset of samples
        vcf_samples = cv.VCF(path, lazy=True).samples
        samples_to_load = list(set(samples) & set(vcf_samples))
        if not samples_to_load:
            raise ValueError("Samples specified but none found in VCF")

        if len(samples_to_load) == len(vcf_samples):
            # optimization to not bother when all samples were present
            samples_to_load = None
    else:
        samples_to_load = None

    vcf = cv.VCF(path, gts012=True, strict_gt=True, samples=samples_to_load)
    iids = vcf.samples
    data = []
    idxs = []
    ptrs = [0]
    flip = []

    ploidy = 1 if phased else 2

    if sex is not None:
        if not phased:
            raise ValueError("sex/ploidy masking is supported only when phased=True")
        if len(sex) != len(vcf.samples):
            raise ValueError("sex vector length must match the number of loaded VCF samples")
        haplotypes_to_keep = np.ones(2 * len(vcf.samples), dtype=bool)
        haplotypes_to_keep[2 * np.where(sex == 1)[0] + 1] = False
        indices_to_keep = np.flatnonzero(haplotypes_to_keep)

    def read_alleles(var):
        alleles = np.asarray(var.genotype.array())[:, :2]
        if phased:
            alleles = np.ravel(alleles)
            if sex is not None:
                alleles = alleles[indices_to_keep]
            return alleles
        return alleles

    def derive_alt_column(alleles, alt_index):
        if phased:
            return (alleles == alt_index).astype(np.int8)
        return np.sum(alleles == alt_index, axis=1, dtype=np.int8)

    var_table = defaultdict(list)
    if region:
        tmp = region.split(":")[1]
        start = int(float(tmp.split("-")[0]))
        end = int(float(tmp.split("-")[1]))
    else:
        tmp = None
        start = 0
        end = np.inf

    variants = vcf(region) if region else vcf
    seen_variants = {}

    active_logger.info(
        "Starting VCF iteration: path=%s region=%s samples=%s phased=%s split_multiallelics=%s "
        "progress_interval_seconds=%s",
        path, region, len(iids), phased, split_multiallelics, progress_interval_seconds,
    )

    for var in variants:
        if (var.POS < start) or (var.POS > end):
            continue  # ignore indels that are outside of region

        counters["input_records"] += 1
        now = time.perf_counter()
        if progress_interval_seconds and now - last_progress_at >= progress_interval_seconds:
            active_logger.info(
                "VCF progress: records=%s emitted_columns=%s unique_keys=%s "
                "exact_duplicates=%s conflicting_duplicates=%s buffered_nonzeros=%s "
                "elapsed_seconds=%.1f",
                counters["input_records"], counters["emitted_columns"], len(seen_variants),
                counters["exact_duplicates_removed"],
                counters["conflicting_duplicates_removed"], ptrs[-1], now - started_at,
            )
            last_progress_at = now
        is_multiallelic = len(var.ALT) > 1
        counters["multiallelic_records" if is_multiallelic else "biallelic_records"] += 1

        if is_multiallelic:
            if remove_multiallelics:
                continue
            if not split_multiallelics:
                variant_id = var.ID if var.ID is not None else "."
                raise ValueError(
                    "Multiallelic variant encountered in VCF/BCF input: "
                    f"{var.CHROM}:{var.POS} ID={variant_id} REF={var.REF} ALT={','.join(var.ALT)}. "
                    "Multiallelic variants are not supported by default; use "
                    "`remove_multiallelics=True`/`--remove-multiallelics` to exclude them or "
                    "`split_multiallelics=True`/`--split-multiallelics` to split them."
                )

        alleles = read_alleles(var)
        if split_multiallelics:
            # -1 is a VCF missing allele. cyvcf2 uses -2 only as padding for a
            # valid haploid call, and sex/ploidy masking removes that slot above.
            if np.any(alleles == -1):
                counters["missing_call_records_removed"] += 1
                continue
            if phased and np.any(alleles < 0):
                raise ValueError(
                    f"Unexpected ploidy at {var.CHROM}:{var.POS}; "
                    "provide a sex vector for haploid chromosome calls"
                )
        elif phased and sex is not None:
            assert np.all(
                (alleles == 0) | (alleles == 1)
            ), "Haplotype vector contains non 0 or 1 values. Check genotype data or sex vector."

        alts = var.ALT if split_multiallelics else var.ALT[:1]
        for alt_index, alt in enumerate(alts, start=1):
            if remove_indels and (len(var.REF) != 1 or len(alt) != 1):
                counters["indel_alts_removed"] += 1
                continue

            if split_multiallelics:
                raw_gts = derive_alt_column(alleles, alt_index)
            elif phased:
                raw_gts = alleles
            else:
                raw_gts = var.gt_types
            key = (var.CHROM, var.POS, var.REF, alt)
            if split_multiallelics and key in seen_variants:
                first_id, first_digest = seen_variants[key]
                if first_digest == _genotype_digest(raw_gts):
                    counters["exact_duplicates_removed"] += 1
                else:
                    counters["conflicting_duplicates_removed"] += 1
                    active_logger.warning(
                        "Conflicting duplicate variant skipped at %s:%s %s>%s (first ID=%s, later ID=%s)",
                        var.CHROM,
                        var.POS,
                        var.REF,
                        alt,
                        first_id if first_id is not None else ".",
                        var.ID if var.ID is not None else ".",
                    )
                continue

            if split_multiallelics and not np.any(raw_gts):
                counters["zero_carrier_alts_removed"] += 1
                continue

            af = np.mean(raw_gts) / ploidy
            if maf_filter is not None and (af < maf_filter or 1 - af < maf_filter):
                counters["maf_alts_removed"] += 1
                continue

            is_flipped = bool(flip_minor_alleles and af > 0.5)
            gts = ploidy - raw_gts if is_flipped else raw_gts
            (idx,) = np.where(gts != 0)

            # These aligned structures are updated together only after every
            # filter and duplicate check for this ALT has passed.
            data.append(gts[idx])
            idxs.append(idx)
            ptrs.append(ptrs[-1] + len(idx))
            flip.append(is_flipped)
            var_table = _update_dict_from_vcf(var, alt, var_table)
            if split_multiallelics:
                seen_variants[key] = (var.ID, _genotype_digest(raw_gts))
            counters["emitted_columns"] += 1
            counters["multiallelic_alt_columns_emitted" if is_multiallelic else "biallelic_columns_emitted"] += 1

    active_logger.info(
        "Finished VCF iteration: records=%s emitted_columns=%s unique_keys=%s "
        "buffered_nonzeros=%s elapsed_seconds=%.1f",
        counters["input_records"], counters["emitted_columns"], len(seen_variants),
        ptrs[-1], time.perf_counter() - started_at,
    )
    v_info = pl.DataFrame(var_table)

    if len(data) == 0:
        active_logger.info(
            "VCF read audit: %s elapsed_seconds=%.3f matrix_shape=None nnz=0",
            counters,
            time.perf_counter() - started_at,
        )
        return None, None, None, None

    active_logger.info(
        "Starting array concatenation: columns=%s buffered_nonzeros=%s", len(data), ptrs[-1]
    )
    data = np.concatenate(data)
    idxs = np.concatenate(idxs)
    ptrs = np.array(ptrs)
    active_logger.info(
        "Finished array concatenation: columns=%s nonzeros=%s elapsed_seconds=%.1f",
        len(ptrs) - 1, len(data), time.perf_counter() - started_at,
    )
    active_logger.info(
        "Starting CSC construction: rows=%s columns=%s nonzeros=%s",
        gts.shape[0], len(ptrs) - 1, len(data),
    )
    genotypes = csc_matrix(
        (data, idxs, ptrs), shape=(gts.shape[0], len(ptrs) - 1)
    )  # some samples may have no variants, so shape must be specified
    flip = np.array(flip)
    active_logger.info(
        "Finished CSC construction: matrix_shape=%s nnz=%s elapsed_seconds=%.1f",
        genotypes.shape, genotypes.nnz, time.perf_counter() - started_at,
    )

    active_logger.info(
        "VCF read audit: %s elapsed_seconds=%.3f matrix_shape=%s nnz=%s",
        counters,
        time.perf_counter() - started_at,
        genotypes.shape,
        genotypes.nnz,
    )

    return genotypes, flip, v_info, iids


def load_genotypes(
    input_file_prefix: str,
    flip_minor_alleles: bool = False,
    maf_threshold: Optional[float] = None,
    rsq_threshold: Optional[float] = None,
    skiprows: int = 0,
) -> tuple[csc_matrix, NDArray, NDArray]:
    """Load genotype data from Matrix Market or text files and apply basic QC.

    !!! info

        The routine optionally binarizes dosages, filters by MAF, and flips
        high-frequency alternate alleles, returning both the filtered matrix and
        the retained original column indices.

    **Arguments:**

    - `input_file_prefix`: Prefix used to locate genotype files.
    - `flip_minor_alleles`: Whether to flip variants with frequency > 0.5.
    - `maf_threshold`: Optional minor-allele-frequency cutoff.
    - `rsq_threshold`: Optional dosage-to-hardcall correlation cutoff.
    - `skiprows`: Number of rows to skip when loading text genotype files.

    **Returns:**

    - Tuple `(genotypes, kept_variants, flipped_variants)` where `genotypes` is the
      filtered CSC matrix, `kept_variants` are original variant indices retained, and
      `flipped_variants` are indices flipped after filtering (or `None`).

    **Raises:**

    - `FileNotFoundError`: If neither `<prefix>.mtx` nor `<prefix>.txt` exists.
    """

    mtx_file = f"{input_file_prefix}.mtx"
    txt_file = f"{input_file_prefix}.txt"
    if os.path.exists(mtx_file):
        genotype_file = mtx_file
        input_type = "mtx"
    elif os.path.exists(txt_file):
        genotype_file = txt_file
        input_type = "txt"
    else:
        raise FileNotFoundError(f"No genotype matrix file found with prefix: {input_file_prefix}")

    # Initialize Linarg based on input file type
    if input_type == "mtx":
        genotypes = csc_matrix(mmread(genotype_file))
    else:
        genotypes = np.loadtxt(genotype_file, skiprows=skiprows)

    if rsq_threshold is None:
        well_imputed_variants = np.arange(genotypes.shape[1])
    else:
        genotypes, well_imputed_variants = binarize(genotypes, rsq_threshold)

    ploidy = np.max(genotypes).astype(int)
    if maf_threshold is None:
        common_variants = np.arange(genotypes.shape[1])
    else:
        genotypes, common_variants = apply_maf_threshold(genotypes, ploidy, maf_threshold)

    kept_variants = well_imputed_variants[common_variants]
    logging.getLogger(__name__).debug("kept_variants: %s", kept_variants.shape)

    if flip_minor_alleles:
        genotypes, flipped_variants = flip_alleles(genotypes, ploidy)
    else:
        flipped_variants = None

    return genotypes, kept_variants, flipped_variants


def compute_af(genotypes: csc_matrix, ploidy: int = 1) -> NDArray:
    """Compute per-column allele frequencies.

    Let $G \\in \\mathbb{R}^{n \\times p}$ denote the genotype matrix and let
    $c$ denote the ploidy. The returned vector is
    $f = \\mathbf{1}^\\top G / (n c)$.

    **Arguments:**

    - `genotypes`: Genotype matrix with variants on columns.
    - `ploidy`: Ploidy scaling factor used to normalize column sums.

    **Returns:**

    - NumPy array of allele frequencies for each variant column.
    """

    n, p = genotypes.shape

    column_sums = genotypes.sum(axis=0)

    # Convert column sums to a flat array (necessary for sparse matrices)
    column_sums = np.ravel(column_sums)
    af = column_sums / n / ploidy

    return af


def flip_alleles(genotypes: csc_matrix, ploidy: int = 1) -> tuple[csc_matrix, NDArray]:
    """Flip columns whose alternate-allele frequency exceeds $0.5$.

    For each selected column $j$, the routine replaces genotypes $g_j$ with
    $c - g_j$, where $c$ is `ploidy`, so the returned alternate allele becomes
    the minor allele.

    **Arguments:**

    - `genotypes`: Input CSC genotype matrix.
    - `ploidy`: Ploidy scaling used for allele-frequency computation.

    **Returns:**

    - Tuple `(flipped_genotypes, flipped_indices)` where `flipped_genotypes` is a
      CSC matrix after allele flipping and `flipped_indices` are variant indices that
      were flipped.
    """

    n, p = genotypes.shape

    # Calculate allele frequencies
    af = compute_af(genotypes, ploidy)
    flip = af > 0.5

    # list-of-columns format
    genotypes_lil = genotypes.T.tolil()

    for i in range(genotypes_lil.shape[0]):
        if flip[i]:
            af[i] = 1 - af[i]

            # Convert the row to dense, flip the alleles, and assign it back
            row_dense = genotypes_lil[i, :].toarray()
            flipped_row_dense = ploidy - row_dense
            genotypes_lil[i, :] = flipped_row_dense

    f_idxs = np.where(flip)[0]
    return genotypes_lil.T.tocsc(), f_idxs


def apply_maf_threshold(genotypes: csc_matrix, ploidy: int = 1, threshold: float = 0.0) -> tuple[csc_matrix, NDArray]:
    """Filter genotype columns by minor-allele-frequency threshold.

    A column is kept when $\\min(f_j, 1-f_j) > \\text{threshold}$, where $f_j$
    is the allele frequency computed by [`linear_dag.genotype.compute_af`][].

    **Arguments:**

    - `genotypes`: Input CSC genotype matrix.
    - `ploidy`: Ploidy scaling used for allele-frequency computation.
    - `threshold`: Strict MAF cutoff (`maf > threshold` retained).

    **Returns:**

    - Tuple `(filtered_genotypes, kept_indices)` where `kept_indices` are the
      original variant column positions retained after filtering.
    """

    # Calculate allele frequencies
    af = compute_af(genotypes, ploidy)

    # Calculate MAF (ensure p is a flat array for element-wise operations)
    maf = np.minimum(af, 1 - af)

    # Find indices where MAF is above the threshold
    maf_above_threshold_indices = np.where(maf > threshold)[0]

    # Keep only the columns of self.genotypes where MAF is above the threshold
    return genotypes[:, maf_above_threshold_indices], maf_above_threshold_indices


def binarize(genotypes: csc_matrix, r2_threshold: float = 0.0) -> tuple[csc_matrix, NDArray]:
    """Round dosages to hard calls and filter by dosage-call agreement.

    Each column is rounded to the nearest integer genotype. The routine then
    computes the per-column Pearson correlation between the original dosage and
    rounded hard calls, retaining columns with correlation at least
    `r2_threshold`.

    **Arguments:**

    - `genotypes`: Input CSC genotype matrix containing dosages.
    - `r2_threshold`: Minimum correlation between dosage and rounded hard calls.

    **Returns:**

    - Tuple `(discretized_genotypes, kept_indices)` where `kept_indices` are
      original variant column positions retained after thresholding.
    """

    n, p = genotypes.shape
    discretized_genotypes = np.rint(genotypes).astype(int)

    # TODO: vectorize
    # Correlations between dosages + calls
    correlations = []
    for i in range(p):
        corr_coef = np.corrcoef(genotypes[:, i].todense().T, discretized_genotypes[:, i].todense().T)[0, 1]
        correlations.append(corr_coef)

    # Thresholding
    well_imputed = np.asarray(correlations) >= r2_threshold
    r2_idxs = np.where(well_imputed)[0]

    # Update the genotypes with the discretized values
    genotypes = discretized_genotypes[:, well_imputed]

    return genotypes, r2_idxs
