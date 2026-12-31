//! Vector encoding and classification for the SQLite vector index.
//!
//! `sqlite-vec` stores one little-endian `f32` blob per row and scores
//! cosine distance as `1 - dot / (sqrt(‖a‖²) · sqrt(‖b‖²))` in `f32`
//! without rescaling, so a vector whose squared components overflow (or
//! whose norm is zero) scores `NaN` there — which SQLite then stores as
//! `NULL`, a value the extension orders *first* in a KNN query. This
//! module is the bridge: [`Prepared`] classifies a vector once, on the way
//! in, so every row that reaches the extension is one it can always score,
//! and the rows it cannot are the caller's zero-norm and non-finite vectors,
//! which [`loopctl::memory::vector::cosine_similarity`] scores `0.0` against
//! everything.
//!
//! The rescaling leaves every cosine unchanged — `cosine_similarity`
//! divides by the largest component for its own robustness — and puts each
//! stored component in `-1.0..=1.0`, so no accumulation inside the
//! extension can overflow or underflow.

use loopctl::memory::vector::cosine_similarity;

use crate::error::SqliteMemoryError;

/// A vector rescaled so its largest absolute component is `1.0`.
///
/// Built by [`Prepared::new`], stored as the [`blob`](Prepared::blob) the
/// extension reads. The rescaling is cosine's own invariance: only the
/// direction of a vector scores, so dividing by the largest absolute
/// component changes no similarity while keeping every component of a
/// finite, non-zero vector inside `-1.0..=1.0`.
///
/// Also the query side's form: a query that classifies as [`Some`] is
/// rescaled the same way before it reaches the KNN operator or the scalar
/// distance function, so a query of huge magnitude cannot overflow the
/// extension's arithmetic either.
#[derive(Debug, Clone, PartialEq)]
pub struct Prepared {
    /// The rescaled components, each in `-1.0..=1.0`, with the largest
    /// absolute component exactly `1.0`.
    ///
    /// Private to the type: [`Prepared::new`] is the only writer, so every
    /// value [`blob`](Self::blob) encodes is one the scaling has already put
    /// in range.
    components: Vec<f32>,
}

impl Prepared {
    /// Rescale `vector`, or `None` when no cosine is defined for it.
    ///
    /// `None` covers exactly the vectors
    /// [`cosine_similarity`](loopctl::memory::vector::cosine_similarity)
    /// scores `0.0` against everything: one with a non-finite component, or
    /// one whose every component is zero (including the empty vector). Such
    /// a vector has no direction to store, so the index keeps its id in the
    /// unscored table instead of the vector table.
    #[must_use]
    pub fn new(vector: &[f32]) -> Option<Self> {
        let mut scale = 0.0_f32;
        for component in vector {
            if !component.is_finite() {
                return None;
            }
            scale = scale.max(component.abs());
        }
        if scale == 0.0 {
            return None;
        }
        Some(Self {
            components: vector.iter().map(|component| component / scale).collect(),
        })
    }

    /// The row's blob: the rescaled components as little-endian `f32`s.
    ///
    /// This is the form `sqlite-vec` reads for a `FLOAT[n]` column; the
    /// extension decodes it by the column's declared dimension, so the blob
    /// length is fixed at `4 × dim` bytes by construction.
    #[must_use]
    pub fn blob(&self) -> Vec<u8> {
        self.components
            .iter()
            .flat_map(|component| component.to_le_bytes())
            .collect()
    }

    /// The rescaled components, each in `-1.0..=1.0`.
    ///
    /// The form the rescoring path compares stored vectors against, so both
    /// operands of `cosine_similarity` sit in one scale; [`blob`](Self::blob)
    /// is the same numbers as the little-endian bytes the extension reads.
    #[must_use]
    pub fn components(&self) -> &[f32] {
        &self.components
    }
}

/// Decode a stored blob back into `dim` components.
///
/// The reverse of [`Prepared::blob`], used to rescore a candidate with
/// `cosine_similarity` in Rust. A blob whose length is not exactly
/// `4 × dim` bytes is refused: the extension writes only `dim` components
/// into a column declared `FLOAT[dim]`, so a different length means the row
/// was written by something else.
///
/// # Errors
///
/// [`SqliteMemoryError::InvalidEntry`] when `blob` does not hold exactly
/// `dim` little-endian `f32` components.
pub fn decode(blob: &[u8], dim: usize) -> Result<Vec<f32>, SqliteMemoryError> {
    let (chunks, remainder) = blob.as_chunks::<4>();
    if !remainder.is_empty() || chunks.len() != dim {
        return Err(SqliteMemoryError::InvalidEntry(format!(
            "a stored vector holds {} bytes, not the {} a {dim}-dimensional row needs",
            blob.len(),
            dim.saturating_mul(4)
        )));
    }
    Ok(chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

/// Score a candidate's stored blob against the prepared query vector.
///
/// Uses `cosine_similarity` — the very function
/// [`LinearVectorIndex`](loopctl::memory::vector::LinearVectorIndex) scores
/// with — over the query as [`Prepared`] rescaled it and the vector as
/// stored, so both operands sit in the same `-1.0..=1.0` range: a query of
/// huge or tiny magnitude cannot underflow the scoring the way the caller's
/// raw slice did, while every ordinary query is the cosine the reference
/// index computes. Scores agree with the reference index to within the
/// rounding the rescaling introduces (documented on
/// [`SqliteVectorIndex`](crate::SqliteVectorIndex) as `1e-6`).
///
/// # Errors
///
/// [`SqliteMemoryError::InvalidEntry`] when the stored blob is not a
/// `dim`-dimensional vector.
pub fn score(query: &[f32], blob: &[u8], dim: usize) -> Result<f32, SqliteMemoryError> {
    let stored = decode(blob, dim)?;
    Ok(cosine_similarity(query, &stored))
}

#[cfg(test)]
mod tests {
    use super::{Prepared, decode, score};

    #[test]
    fn a_prepared_vector_scales_its_largest_component_to_one() {
        let prepared = Prepared::new(&[3.0, -4.0, 0.0]).expect("a non-zero vector prepares");
        assert_eq!(
            prepared.blob(),
            Prepared::new(&[0.75, -1.0, 0.0]).unwrap().blob()
        );
    }

    #[test]
    fn scaling_leaves_the_cosine_unchanged() {
        let prepared = Prepared::new(&[3.0, 4.0]).expect("a non-zero vector prepares");
        let original = score(&[1.0, 0.0], &prepared.blob(), 2).expect("the blob decodes");
        assert!(
            (original - 0.6).abs() < 1e-6,
            "cosine 3/5 survives the rescale: {original}"
        );
    }

    #[test]
    fn a_zero_or_non_finite_vector_has_no_defined_cosine() {
        assert!(
            Prepared::new(&[0.0, 0.0]).is_none(),
            "the zero vector has no direction"
        );
        assert!(
            Prepared::new(&[]).is_none(),
            "the empty vector has no direction"
        );
        assert!(
            Prepared::new(&[f32::NAN, 1.0]).is_none(),
            "NaN poisons a cosine"
        );
        assert!(
            Prepared::new(&[f32::INFINITY, 1.0]).is_none(),
            "an infinity poisons a cosine"
        );
        assert!(
            Prepared::new(&[1e-40, 0.0]).is_some(),
            "a subnormal still has a direction"
        );
    }

    #[test]
    fn a_huge_vector_prepares_without_overflowing() {
        let prepared = Prepared::new(&[1e30, 1e30]).expect("a huge finite vector prepares");
        let decoded = decode(&prepared.blob(), 2).expect("the blob decodes");
        assert!(
            decoded
                .iter()
                .all(|component| component.is_finite() && component.abs() <= 1.0),
            "every stored component stays in range: {decoded:?}"
        );
    }

    #[test]
    fn a_blob_of_the_wrong_length_is_refused() {
        assert!(
            decode(&[0_u8; 8], 3).is_err(),
            "8 bytes is not three f32 components"
        );
        assert!(
            decode(&[0_u8; 5], 2).is_err(),
            "a partial component is refused"
        );
        assert!(
            decode(&[0_u8; 12], 3).is_ok(),
            "12 bytes is three f32 components"
        );
    }
}
