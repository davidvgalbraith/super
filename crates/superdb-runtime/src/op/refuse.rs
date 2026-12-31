//! Fusing the records of a vector that are of many fused types to one.
//!
//! This isn't in Go: see "sorted records are fused again" in DIVERGENCES.md.

use superdb::Fuser;
use superdb_vector::types::{TypeView, view};
use superdb_vector::{Any, Kind, merge_same_types};

use crate::context::Context;
use crate::expr::function::fuse::Upcast;
use crate::expr::superdefuse::SuperChecker;
use crate::expr::{Evaluator, SuperDefuse};
use crate::op::spill::leaf_columns;

/// The fewest vectors of a Dynamic that's fused again.  Fewer are little to save,
/// and are left as a query or reader made them.
const MIN_VECTORS: usize = 16;

/// The most values of the average vector of a Dynamic that's fused again.
/// Fusing adds to each value and saves a set of columns for each vector, so
/// with more it can take more space than it saves.
const MAX_VECTOR_LEN: usize = 256;

/// The most values for each column of a vector that's fused again.  With more
/// (e.g., narrow records), there are too few columns to save to be worth it.
const MAX_VALUES_PER_COLUMN: usize = 4;

/// The most types of records fused.  Each is upcast on its own, so more take
/// longer than they save.
const MAX_TYPES: usize = 512;

/// Whether `vec` has records of many types, any of which are fused, for
/// [`refuse`] to fuse to one.
///
/// Each batch of JSON has a fused type of its own, so a vector of sorted JSON
/// has records of about as many types as the input has batches, and a BSUP
/// frame of them would have a full set of columns for each.
pub fn can_refuse(vec: &Any) -> bool {
    let Any::Dynamic(d) = vec else {
        return false;
    };
    let mut supers = SuperChecker::default();
    let min_columns = d.tags.len() / MAX_VALUES_PER_COLUMN;
    d.values.len() >= MIN_VECTORS
        && d.tags.len() / d.values.len() <= MAX_VECTOR_LEN
        && d.values.iter().all(is_record)
        && d.values.iter().any(|v| supers.check(&v.typ()))
        && leaf_columns(vec, min_columns) > min_columns
}

/// `vec`, for which [`can_refuse`] is true, with its records superfused to one
/// type, or as it is if that would take too long.
pub fn refuse(vec: &Any) -> Any {
    try_refuse(vec).unwrap_or_else(|| vec.clone())
}

fn try_refuse(vec: &Any) -> Option<Any> {
    // The types made on the way go in a context that's freed with the result
    // rather than the query's.
    let rctx = Context::new(superdb::Context::new());
    let mut defuser = SuperDefuse::new(&rctx);
    let defused = merge_same_types(&defuser.eval(vec));
    let vecs = match &defused {
        Any::Dynamic(d) => &d.values[..],
        v => std::slice::from_ref(v),
    };
    // A value that isn't of its subtype defuses to an error.
    if vecs.len() > MAX_TYPES || vecs.iter().any(|v| v.kind() != Kind::Record) {
        return None;
    }
    let mut fuser = Fuser::new(&rctx.sctx);
    for v in vecs {
        fuser.fuse(&v.typ()).ok()?;
    }
    let fused = Upcast::new(&rctx).cast(&defused, &fuser.fused_type()?)?;
    Some(merge_same_types(&fused))
}

fn is_record(vec: &Any) -> bool {
    match view(&vec.typ()) {
        TypeView::Super(inner) => matches!(view(inner), TypeView::Record(_)),
        t => matches!(t, TypeView::Record(_)),
    }
}
