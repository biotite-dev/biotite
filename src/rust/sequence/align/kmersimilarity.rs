//! Hot path for [`ScoreThresholdRule`](biotite).
//!
//! [`similar_kmers`] enumerates, for a given *k-mer*, every *k-mer* whose
//! summed substitution score against it reaches a threshold. It uses the
//! *branch-and-bound* traversal of :footcite:`Hauser2013`: the *k-mer* is
//! filled chunk by chunk from left to right and a branch is pruned as soon as
//! the partial score can no longer reach the threshold even with the best
//! possible remaining chunks.
//! As the substitutions of each chunk are tried in the order of descending
//! score, the first pruned substitution ends a chunk: almost only *k-mers*
//! that reach the threshold are visited.
//! Chunks of multiple symbols make the tree of the traversal flat, so it
//! mostly runs through long lists of substitutions.
//! The traversal is inherently sequential and stateful, so it stays in Rust
//! while `ScoreThresholdRule` itself lives in Python.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

/// The substitutions of one chunk of consecutive *k-mer* symbols, best first.
struct Chunk<'a> {
    /// The codes of the substituted chunks in the order of descending score.
    codes: &'a [i64],
    /// The score of each chunk in `codes` against the chunk of the reference
    /// *k-mer*.
    scores: &'a [i32],
    /// The number of possible codes of a chunk.
    n_codes: i64,
    /// The score the *k-mer* prefix ending with this chunk must reach, for
    /// the threshold to be still reachable with the remaining chunks.
    min_prefix_score: i32,
}

/// The similar *k-mers* and, if wanted, their scores.
type SimilarKmers<'py> = (Bound<'py, PyArray1<i64>>, Option<Bound<'py, PyArray1<i32>>>);

/// The state of the traversal at one chunk.
#[derive(Clone, Default)]
struct Level {
    /// The index of the next substitution to try in [`Chunk::codes`].
    next: usize,
    /// The score of the prefix before this chunk.
    score: i32,
    /// The *k-mer* code of the prefix before this chunk.
    code: i64,
}

/// similar_kmers(substitutions, kmer, k, threshold, kmer_alphabet_length, with_scores=False)
///
/// Find all *k-mers* whose substitution score against `kmer` is greater
/// than or equal to `threshold`.
///
/// Parameters
/// ----------
/// substitutions : list of tuple(ndarray, ndarray)
///     The element at index ``i`` describes the substitutions of chunks of
///     ``i + 1`` symbols:
///     For each chunk of the given *k-mer* (first dimension), the codes of
///     all chunks of the similar *k-mers* in the order of descending score
///     (``dtype=int64``) and these scores (``dtype=int32``).
///     A chunk code is computed from its symbol codes like a *k-mer* code,
///     where the number of rows of the first element is the alphabet length
///     for chunks of the given *k-mer*.
/// kmer : int
///     The reference *k-mer* code.
/// k : int
///     The length of the *k-mer*.
/// threshold : int
///     The minimum similarity score a *k-mer* must reach to be reported.
/// kmer_alphabet_length : int
///     The number of symbols in the base alphabet of the given *k-mer*.
/// with_scores : bool, optional
///     If true, the similarity scores are returned as well.
///
/// Returns
/// -------
/// similar_kmers : ndarray, dtype=int64, shape=(m,)
///     The codes of the similar *k-mers*, without duplicates.
///     Includes `kmer` itself, if it reaches the threshold.
/// scores : ndarray, dtype=int32, shape=(m,) or None
///     The similarity score of each similar *k-mer*, if `with_scores` is
///     true.
#[pyfunction]
#[pyo3(signature = (substitutions, kmer, k, threshold, kmer_alphabet_length, with_scores=false))]
pub fn similar_kmers<'py>(
    py: Python<'py>,
    substitutions: Vec<(PyReadonlyArray2<'py, i64>, PyReadonlyArray2<'py, i32>)>,
    kmer: i64,
    k: usize,
    threshold: i32,
    kmer_alphabet_length: usize,
    with_scores: bool,
) -> PyResult<SimilarKmers<'py>> {
    // Index the arrays through flat C-contiguous slices instead of `ndarray`'s
    // per-element 2D indexing, which dominates run time otherwise
    let tables = substitutions
        .iter()
        .map(|(codes, scores)| Ok((codes.as_slice()?, scores.as_slice()?)))
        .collect::<PyResult<Vec<_>>>()?;
    let n_reference_symbols = substitutions[0].0.as_array().nrows();
    let n_symbols = substitutions[0].0.as_array().ncols();

    let chunks = chunks(
        &tables,
        n_reference_symbols,
        n_symbols,
        &split(kmer, k, kmer_alphabet_length),
        threshold,
    );
    let mut scores = with_scores.then(Vec::new);
    let similar_kmers = traverse(&chunks, scores.as_mut());
    Ok((
        similar_kmers.into_pyarray(py),
        scores.map(|scores| scores.into_pyarray(py)),
    ))
}

/// Split a *k-mer* code into its symbol codes.
fn split(kmer: i64, k: usize, alphabet_length: usize) -> Vec<usize> {
    let mut symbols = vec![0; k];
    let mut remainder = kmer;
    for symbol in symbols.iter_mut().rev() {
        *symbol = (remainder % alphabet_length as i64) as usize;
        remainder /= alphabet_length as i64;
    }
    symbols
}

/// Divide the reference *k-mer* into chunks and look up the sorted
/// substitutions and the required prefix score of each one.
fn chunks<'a>(
    tables: &[(&'a [i64], &'a [i32])],
    n_reference_symbols: usize,
    n_symbols: usize,
    split_kmer: &[usize],
    threshold: i32,
) -> Vec<Chunk<'a>> {
    // Use chunks as long as possible; a shorter one comes first,
    // so that the traversal ends in the long lists of a full chunk
    let first_length = match split_kmer.len() % tables.len() {
        0 => tables.len(),
        remainder => remainder,
    };
    let (first, rest) = split_kmer.split_at(first_length);
    let mut chunks: Vec<Chunk> = std::iter::once(first)
        .chain(rest.chunks(tables.len()))
        .map(|reference| {
            let (codes, scores) = tables[reference.len() - 1];
            let n_codes = n_symbols.pow(reference.len() as u32);
            let row = reference
                .iter()
                .fold(0, |code, &symbol| code * n_reference_symbols + symbol);
            Chunk {
                codes: &codes[row * n_codes..(row + 1) * n_codes],
                scores: &scores[row * n_codes..(row + 1) * n_codes],
                n_codes: n_codes as i64,
                min_prefix_score: 0,
            }
        })
        .collect();
    // The best score the chunks behind a chunk can still add
    let mut max_remaining_score = 0;
    for chunk in chunks.iter_mut().rev() {
        chunk.min_prefix_score = threshold - max_remaining_score;
        max_remaining_score += chunk.scores[0];
    }
    chunks
}

/// Enumerate the *k-mers* that reach the required prefix score with every
/// chunk; their scores are appended to `scores`, if given.
fn traverse(chunks: &[Chunk], mut scores: Option<&mut Vec<i32>>) -> Vec<i64> {
    let mut similar_kmers = Vec::new();
    let (last, inner) = chunks.split_last().unwrap();
    if inner.is_empty() {
        complete(&mut similar_kmers, scores, last, 0, 0);
        return similar_kmers;
    }
    let mut levels = vec![Level::default(); inner.len()];
    let mut depth = 0;
    loop {
        let chunk = &inner[depth];
        let Level { next, score, code } = levels[depth];
        // The substitutions are sorted by score:
        // if this one misses the required score, all following ones do as well
        if next == chunk.codes.len() || score + chunk.scores[next] < chunk.min_prefix_score {
            if depth == 0 {
                return similar_kmers;
            }
            depth -= 1;
            continue;
        }
        levels[depth].next += 1;
        let score = score + chunk.scores[next];
        let code = code * chunk.n_codes + chunk.codes[next];
        if depth + 1 == inner.len() {
            complete(&mut similar_kmers, scores.as_deref_mut(), last, score, code);
        } else {
            depth += 1;
            levels[depth] = Level {
                next: 0,
                score,
                code,
            };
        }
    }
}

/// Append the *k-mers* that complete the given prefix with a substitution of
/// the last chunk, and their scores, if wanted.
fn complete(
    similar_kmers: &mut Vec<i64>,
    scores: Option<&mut Vec<i32>>,
    last: &Chunk,
    score: i32,
    code: i64,
) {
    let min_score = last.min_prefix_score - score;
    let prefix = code * last.n_codes;
    let n_before = similar_kmers.len();
    similar_kmers.extend(
        last.codes
            .iter()
            .zip(last.scores)
            .take_while(|&(_, &score)| score >= min_score)
            .map(|(&chunk, _)| prefix + chunk),
    );
    if let Some(scores) = scores {
        let n_added = similar_kmers.len() - n_before;
        scores.extend(last.scores[..n_added].iter().map(|&last| score + last));
    }
}
