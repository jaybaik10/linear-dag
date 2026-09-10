# Maximal-support block factorization

## Combined AoU fork branch

This integration combines upstream `741abd6477481ba63d6e3f5d808a9f968b08a5e1`,
native multiallelic splitting from `7083d7cd631d5c90d41bb205a75f855131cff2d5`,
and rare-variant augmentation from fork main `a3bbc0d26f5dec5a0f6d91bad4bdeca7a6e96c51`.

Use `--split-multiallelics` during `compress` or multi-step `step0`, and
`--recombination-method msbf` during `compress` or each of multi-step `step2`
and `step3`. Splitting emits one ALT-specific column per retained ALT and,
as in the latest multiallelic branch, retains duplicate variant columns.

```python
linarg = LinearARG.from_vcf(
    "input.vcf.gz", split_multiallelics=True, recombination_method="msbf"
)
```

The fork's packed Step 2 construction and direct Step 3 construction remain
enabled for `legacy`. MSBF uses upstream's graph construction paths; it does
not inherit those two legacy-specific memory optimizations. Measure runtime
and memory in an AoU pilot before choosing production resources.

Rare-variant augmentation is available through `augment_rare_variants_file`
and `LinearARG.augment_rare_variants_file`. It accepts one IID per individual
or matching adjacent IID pairs from haplotype-level compression. Ambiguous
pairs and duplicate individual IDs are rejected. Added rare variants preserve
diploid dosages; their phase is not inferred.

For fork compatibility, the trailing positional `split_multiallelics` argument
is retained in `LinearARG.from_vcf` and `compress_vcf`; select the new
`recombination_method` by keyword.

## Selecting the algorithm

Compression uses `legacy`, the existing heap-based two-parent method, by
default. Select `msbf` to factor maximal shared parent blocks:

```python
linarg = LinearARG.from_genotypes(genotypes, flip, recombination_method="msbf")
linarg = LinearARG.from_vcf("input.vcf.gz", recombination_method="msbf")
```

The same `recombination_method` keyword is supported by
`linear_arg_from_genotypes`, `compress_vcf`, `msc_step2`, and `msc_step3`.
`find_recombinations=False` on genotype inference skips the pass and its
workspace allocation. Invalid method names raise `ValueError` before input
processing, including when the pass is disabled.

```bash
kodama compress input.vcf.gz output.h5 --recombination-method msbf
kodama multi-step-compress step2 --job-metadata jobs.parquet --small-job-id 0 --recombination-method msbf
kodama multi-step-compress step3 --job-metadata jobs.parquet --large-job-id 0 --recombination-method msbf
```

For an all-MSBF multi-step run, pass the flag to every Step 2 job and every
Step 3 job. Each stage selects its method independently; mixed-method runs
are supported. Step 1 does not perform recombination.

Both methods preserve the genotype matrix, but their factor nodes and edge
counts can differ. Step 2 and Step 3 outputs record the method in an optional
HDF5 attribute. Resuming with the same method reuses the output. Requesting a
different method raises an error; use a separate output directory to compare
algorithms. Outputs without this attribute are treated as `legacy`; use a
fresh output directory for any unannotated experimental MSBF files.

The low-level `linear_dag.core.recombination.Recombination` class retains the
legacy implementation. The MSBF class is available as
`linear_dag.core.recombination_msbf.Recombination`.

## Algorithm

MSBF requires a directed acyclic graph with unique parents in each child list.
Parallel edges are rejected before factorization because the support-count
bounds assume at most one occurrence of a parent pair per child.

The recombination pass represents every active adjacency in a child's ordered
parent list with one stable boundary slot. Boundary slots, not graph-edge
indices, are the identities stored in pair-class occurrence lists. An active
slot stores the 32-bit index of its left in-edge; the right edge is always
`left_edge.next_in` and is therefore not stored redundantly. All input and
reused edges stay in the graph's first edge array, so resolving an index is one
array access rather than a general edge-pool lookup. The slot is invalidated
before either edge can be released to the reusable edge pool.

Each ordered parent pair has one class. Its active boundary occurrences form an
intrusive doubly linked list, and the class itself belongs to the exact-frequency
bucket matching that list's count. The largest nonempty bucket cursor only moves
downward. When a maximum-frequency class with support $C$ and frequency $f$ is
extended through an adjacent class $D$, the observed occurrences show
$C \subseteq \operatorname{support}(D)$. Maximal-frequency selection gives
$\lvert\operatorname{support}(D)\rvert \leq f$, so extension is valid precisely
when `count[D] == f`; then the supports are equal.

Factoring a maximal block keeps one existing in-edge in each affected child,
removes the other block edges, redirects the retained edge to the fresh factor,
and creates the factor's defining in-edges from the released edge pool. Internal
boundary slots are exhausted from every active child list before those edges are
released. Defining in-edges are frozen: no boundary slots are created for their
adjacencies. Because the factor is fresh, moved external occurrences from the
same old class share one new class. Separate left and right maps enforce that
grouping without pair lookup. Class identifiers increase monotonically, so a
mapping is current exactly when its value is at least the class count recorded
at the start of the factor; no timestamps are needed. Maximality ensures every
such new class has frequency strictly below $f$, so the maximum-frequency
cursor never increases.

All internal classes selected for a factor are removed from their frequency
buckets once before their occurrences are exhausted. Each affected external old
class is also removed from its bucket once. When an old class is exposed more
than once, the implementation records logical insertion events and physically
replays only each class's final event, in chronological order. When every
exposed occurrence comes from a distinct old class, batching cannot eliminate a
bucket mutation, so each class is reinserted as its occurrence moves and no
event replay is recorded. Both paths preserve the former deterministic tie
order.

Initialization scans only the original node domain, not the factor-node reserve
allocated for later mutations. The graph reserves worst-case factor-node
address space before any edge points into the node array, but initializes a
node record only when a factor is created. Temporary initialization maps and
frequency buckets are sized to the original node domain, while pair-class
storage grows geometrically with the number of distinct pairs instead of
reserving one class per input edge. Graph indices are bounded by `INT_MAX`, so
boundary links, class records, class maps, and scratch arrays use 32-bit fields.
On a 64-bit build, a boundary record is 24 bytes, a class record is 16 bytes,
and each side-specific class-map entry is 4 bytes.

Initialization visits each original child list and each active boundary once.
During
factorization, snapshot work is charged to internal boundaries removed by the
selected class, extension work is charged to the additional internal boundaries
it consumes, and at most two external occurrences move per selected occurrence.
Every factor removes at least $f$ internal boundaries, so all boundary removals,
external moves, class creations, and scratch growth total $O(n+m)$ amortized work
and $O(n+m)$ storage. No heap, sorting, Python container, or NumPy allocation is
required in the factorization loop.
