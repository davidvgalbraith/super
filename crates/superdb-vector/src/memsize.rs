//! Estimates of the memory that vectors and values hold.

use std::mem::size_of;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bytes::BytesTable;
use crate::{Any, Dynamic, pick};

impl Any {
    /// An estimate of the bytes of memory `self` holds: the elements of
    /// its buffers and of those of the vectors in it.  It doesn't count a
    /// buffer's spare capacity, the vectors' own small structs, or type
    /// values' tables, and it counts a vector that is shared, in an `Arc`,
    /// each time it appears.  The BSUP reader uses it to bound the memory
    /// of the frames it has decoded ahead of the query.
    pub fn heap_size(&self) -> usize {
        fn vec<T>(v: &[T]) -> usize {
            size_of_val(v)
        }
        let mut size = 0;
        // A stack, not recursion, as vectors may nest deeply.
        let mut todo = vec![self];
        while let Some(any) = todo.pop() {
            size += match any {
                Any::Int(v) => vec(&v.values),
                Any::Uint(v) => vec(&v.values),
                Any::Float(v) => vec(&v.values),
                Any::Bool(v) => v.bits.heap_size(),
                Any::Bytes(v) => v.table.heap_size(),
                Any::String(v) => v.table.heap_size(),
                Any::Ip(v) => vec(&v.values),
                Any::Net(v) => vec(&v.values),
                Any::Uuid(v) => vec(&v.values),
                Any::TypeValue(v) => v.len() as usize * size_of::<u32>(),
                Any::Enum(v) => vec(&v.uint.values),
                Any::Null(_)
                | Any::Missing(_)
                | Any::None(_)
                | Any::Empty(_)
                | Any::TypeOnly(_) => 0,
                Any::Record(v) => {
                    todo.extend(&v.fields);
                    0
                }
                Any::Array(v) => {
                    todo.push(&v.values);
                    vec(&v.offsets)
                }
                Any::Set(v) => {
                    todo.push(&v.values);
                    vec(&v.offsets)
                }
                Any::Map(v) => {
                    todo.push(&v.keys);
                    todo.push(&v.values);
                    vec(&v.offsets)
                }
                Any::Union(v) => {
                    todo.extend(v.values());
                    v.len() as usize * size_of::<u32>()
                }
                Any::Dynamic(v) => {
                    todo.extend(&v.values);
                    vec(&v.tags)
                }
                Any::Error(v) => {
                    todo.push(&v.vals);
                    0
                }
                Any::Named(v) => {
                    todo.push(&v.any);
                    0
                }
                Any::Super(v) => {
                    todo.push(&v.values);
                    0
                }
                Any::Option(v) => {
                    todo.push(&v.any);
                    0
                }
                Any::Const(v) => {
                    todo.push(&v.any);
                    0
                }
                Any::Dict(v) => {
                    todo.push(&v.any);
                    vec(&v.index) + vec(&v.counts)
                }
                Any::View(v) => {
                    todo.push(&v.any);
                    vec(&v.index)
                }
                Any::NoRip(v) => {
                    todo.push(&v.any);
                    0
                }
                Any::Labeled(v) => {
                    todo.extend(&v.any);
                    0
                }
                Any::Control(v) => {
                    todo.push(&v.any);
                    0
                }
            };
        }
        size
    }
}

/// The length of the longest of the lists or byte sequences that a vector's
/// offsets delimit, found when it's first needed.  It's kept in the low half,
/// with the number of offsets it's of in the high half, so appending needn't
/// clear it.
#[derive(Debug, Default)]
pub(crate) struct MaxLen(AtomicU64);

impl MaxLen {
    /// The longest length in `offsets`, which must be those of the last call
    /// or those with more appended.
    pub(crate) fn get(&self, offsets: &[u32]) -> usize {
        let n = offsets.len() as u64;
        let known = self.0.load(Ordering::Relaxed);
        if known >> 32 == n {
            return known as u32 as usize;
        }
        // A fold over two slices, unlike `max` over windows, uses vector
        // instructions.
        let ends = offsets.get(1..).unwrap_or_default();
        let max = (ends.iter().zip(offsets)).fold(0, |max, (end, start)| max.max(end - start));
        self.0.store(n << 32 | u64::from(max), Ordering::Relaxed);
        max as usize
    }
}

impl Clone for MaxLen {
    fn clone(&self) -> MaxLen {
        MaxLen(AtomicU64::new(self.0.load(Ordering::Relaxed)))
    }
}

// It's determined by the offsets, whether or not it has been found.
impl PartialEq for MaxLen {
    fn eq(&self, _: &MaxLen) -> bool {
        true
    }
}

impl Eq for MaxLen {}

/// The bytes counted for a value of a type whose values are all small, and
/// for each value in addition to the values in it.
pub(crate) const SLOT: usize = 8;

impl Any {
    /// An estimate of the bytes that the values in `slots` would take if
    /// each were copied, wherever they are: a value that many slots of a
    /// view, constant or dictionary share counts for each of them.
    pub fn value_size(&self, slots: Range<u32>) -> usize {
        // Values may nest deeply.
        crate::stack::grow(|| self.value_size_of(slots))
    }

    fn value_size_of(&self, slots: Range<u32>) -> usize {
        if slots.is_empty() {
            return 0;
        }
        let n = slots.len();
        let (lo, hi) = (slots.start as usize, slots.end as usize);
        match self {
            Any::String(v) => SLOT * n + v.table.byte_count(slots),
            Any::Bytes(v) => SLOT * n + v.table.byte_count(slots),
            Any::Record(v) => {
                let fields = v.fields.iter().map(|f| f.value_size(slots.clone()));
                fields.sum::<usize>().max(SLOT * n)
            }
            Any::Array(v) => SLOT * n + v.values.value_size(v.offsets[lo]..v.offsets[hi]),
            Any::Set(v) => SLOT * n + v.values.value_size(v.offsets[lo]..v.offsets[hi]),
            Any::Map(v) => {
                let entries = v.offsets[lo]..v.offsets[hi];
                SLOT * n + v.keys.value_size(entries.clone()) + v.values.value_size(entries)
            }
            Any::Union(v) => dynamic_value_size(v.dynamic(), slots),
            Any::Dynamic(v) => dynamic_value_size(v, slots),
            Any::Error(v) => v.vals.value_size(slots),
            Any::Named(v) => v.any.value_size(slots),
            Any::Super(v) => v.values.value_size(slots),
            Any::Option(v) => v.any.value_size(slots),
            Any::NoRip(v) => v.any.value_size(slots),
            Any::Const(v) => n * v.any.value_size(0..1),
            Any::Dict(v) => match v.any.fixed_value_size() {
                Some(size) => n * size,
                None => dict_size(&v.any, v.index[lo..hi].iter().copied()),
            },
            Any::View(v) => match v.any.fixed_value_size() {
                Some(size) => n * size,
                None => view_size(&v.any, &v.index[lo..hi]),
            },
            _ => SLOT * n,
        }
    }

    /// [`Any::value_size`] for each slot.
    pub fn value_sizes(&self) -> Vec<usize> {
        let n = self.len();
        if let Some(size) = self.fixed_value_size() {
            return vec![size; n as usize];
        }
        let lists = |offsets: &[u32], values: &Any| -> Vec<usize> {
            let ends = offsets[..n as usize + 1].windows(2);
            match values.fixed_value_size() {
                Some(size) => ends.map(|w| SLOT + (w[1] - w[0]) as usize * size).collect(),
                None => ends.map(|w| SLOT + values.value_size(w[0]..w[1])).collect(),
            }
        };
        let shared = |any: &Any, slots: &mut dyn Iterator<Item = u32>| {
            let mut sizes = Vec::with_capacity(n as usize);
            for (size, count) in repeated_sizes(any, slots) {
                sizes.extend(std::iter::repeat_n(size, count));
            }
            sizes
        };
        crate::stack::grow(|| match self {
            Any::Record(v) => {
                let mut sizes = vec![0; n as usize];
                for f in &v.fields {
                    match f.fixed_value_size() {
                        Some(size) => sizes.iter_mut().for_each(|s| *s += size),
                        None => (sizes.iter_mut().zip(f.value_sizes())).for_each(|(s, f)| *s += f),
                    }
                }
                sizes
            }
            Any::Array(v) => lists(&v.offsets, &v.values),
            Any::Set(v) => lists(&v.offsets, &v.values),
            Any::Named(v) => v.any.value_sizes(),
            Any::Dict(v) => shared(&v.any, &mut v.index.iter().map(|&i| u32::from(i))),
            Any::View(v) => shared(&v.any, &mut v.index.iter().copied()),
            _ => (0..n).map(|slot| self.value_size(slot..slot + 1)).collect(),
        })
    }

    /// No less than the [`Any::value_size`] of all the slots, found without
    /// visiting their values, as that's slow for a view whose slots are in no
    /// order: each slot of a view counts as the largest value it could be.
    pub(crate) fn size_bound(&self) -> usize {
        self.bound(false)
    }

    /// As [`Any::size_bound`], but closer if a few of the values are large and
    /// views don't repeat slots, as a sort's don't.  It visits the slots of
    /// views, but not their values.
    pub(crate) fn close_size_bound(&self) -> usize {
        self.bound(true)
    }

    fn bound(&self, close: bool) -> usize {
        let n = self.len() as usize;
        let slots = SLOT.saturating_mul(n);
        let sum = |vecs: &[Any]| {
            let sizes = vecs.iter().map(|v| v.bound(close));
            sizes.fold(0, usize::saturating_add)
        };
        crate::stack::grow(|| match self {
            Any::String(v) => slots + v.table.raw_bytes().len(),
            Any::Bytes(v) => slots + v.table.raw_bytes().len(),
            Any::Record(v) => sum(&v.fields).max(slots),
            Any::Array(v) => slots.saturating_add(v.values.bound(close)),
            Any::Set(v) => slots.saturating_add(v.values.bound(close)),
            Any::Map(v) => slots
                .saturating_add(v.keys.bound(close))
                .saturating_add(v.values.bound(close)),
            Any::Union(v) => slots.saturating_add(sum(v.values())),
            Any::Dynamic(v) => slots.saturating_add(sum(&v.values)),
            Any::Error(v) => v.vals.bound(close),
            Any::Named(v) => v.any.bound(close),
            Any::Super(v) => v.values.bound(close),
            Any::Option(v) => v.any.bound(close),
            Any::NoRip(v) => v.any.bound(close),
            Any::Const(_) | Any::Dict(_) | Any::View(_) if n > 0 => {
                let size = self.max_value_size().saturating_mul(n);
                if close && let Any::View(v) = self {
                    let all = v.any.bound(close);
                    if all < size && !repeats(&v.index, v.any.len()) {
                        return all;
                    }
                }
                size
            }
            _ => slots,
        })
    }

    /// No less than the [`Any::value_size`] of any one slot.
    fn max_value_size(&self) -> usize {
        // A sort's output has many small views of each vector of records.
        match self {
            Any::View(v) => v.any.max_value_size(),
            Any::Record(v) => *v.max_size.get_or_init(|| self.find_max_value_size()),
            _ => self.find_max_value_size(),
        }
    }

    fn find_max_value_size(&self) -> usize {
        let list = |max_len: usize, values: &Any| match max_len {
            0 => 0,
            len => len.saturating_mul(values.max_value_size()),
        };
        let max = |vecs: &[Any]| vecs.iter().map(Any::max_value_size).max().unwrap_or(0);
        crate::stack::grow(|| match self {
            Any::String(v) => SLOT + v.table.max_len(),
            Any::Bytes(v) => SLOT + v.table.max_len(),
            Any::Record(v) => {
                let fields = v.fields.iter().map(Any::max_value_size);
                fields.fold(0, usize::saturating_add).max(SLOT)
            }
            Any::Array(v) => list(v.max_len.get(&v.offsets), &v.values).saturating_add(SLOT),
            Any::Set(v) => list(v.max_len.get(&v.offsets), &v.values).saturating_add(SLOT),
            Any::Map(v) => {
                let len = v.max_len.get(&v.offsets);
                list(len, &v.keys)
                    .saturating_add(list(len, &v.values))
                    .saturating_add(SLOT)
            }
            Any::Union(v) => max(v.values()).saturating_add(SLOT),
            Any::Dynamic(v) => max(&v.values).saturating_add(SLOT),
            Any::Error(v) => v.vals.max_value_size(),
            Any::Named(v) => v.any.max_value_size(),
            Any::Super(v) => v.values.max_value_size(),
            Any::Option(v) => v.any.max_value_size(),
            Any::NoRip(v) => v.any.max_value_size(),
            Any::Const(v) => v.any.max_value_size(),
            Any::Dict(v) => v.any.max_value_size(),
            Any::View(v) => v.any.max_value_size(),
            _ => SLOT,
        })
    }

    /// `self` in pieces of at most `max` bytes, by [`Any::value_size`], or of
    /// one value, with the size of each.
    pub(crate) fn split_by_size(&self, max: usize) -> Vec<(Any, usize)> {
        let size = self.value_size(0..self.len());
        if size <= max || self.len() <= 1 {
            return vec![(self.clone(), size)];
        }
        let mut out = Vec::new();
        let (mut start, mut size) = (0, 0);
        let mut piece = |slots: Range<u32>, size| {
            out.push((pick(self, &slots.collect::<Vec<_>>()), size));
        };
        for (slot, n) in (0..).zip(self.value_sizes()) {
            if slot > start && size + n > max {
                piece(start..slot, size);
                (start, size) = (slot, 0);
            }
            size += n;
        }
        piece(start..self.len(), size);
        out
    }

    /// The [`Any::value_size`] of every slot if it's the same for all by
    /// the vector's structure.
    fn fixed_value_size(&self) -> Option<usize> {
        crate::stack::grow(|| match self {
            Any::String(_) | Any::Bytes(_) | Any::Array(_) | Any::Set(_) | Any::Map(_) => None,
            Any::Union(_) | Any::Dynamic(_) => None,
            Any::Record(v) => {
                let sizes = v.fields.iter().map(Any::fixed_value_size);
                Some(sizes.sum::<Option<usize>>()?.max(SLOT))
            }
            Any::Error(v) => v.vals.fixed_value_size(),
            Any::Named(v) => v.any.fixed_value_size(),
            Any::Super(v) => v.values.fixed_value_size(),
            Any::Option(v) => v.any.fixed_value_size(),
            Any::NoRip(v) => v.any.fixed_value_size(),
            Any::Const(v) => Some(v.any.value_size(0..1)),
            Any::Dict(v) => v.any.fixed_value_size(),
            Any::View(v) => v.any.fixed_value_size(),
            _ => Some(SLOT),
        })
    }
}

/// Returns true if any of the slots in `index`, which are less than `len`, is
/// repeated.
fn repeats(index: &[u32], len: u32) -> bool {
    let mut seen = vec![0u64; len.div_ceil(64) as usize];
    index.iter().any(|&i| {
        let (word, bit) = (&mut seen[i as usize / 64], 1 << (i % 64));
        let repeated = *word & bit != 0;
        *word |= bit;
        repeated
    })
}

/// The most slots of an array's values that [`view_size`] gathers at once.
const GATHER: usize = 1 << 16;

/// The size of the values of `any` at `index`.  It goes a vector at a time
/// rather than a slot at a time, as the slots of a sort's views are in no
/// order and there may be many of them.
fn view_size(any: &Any, index: &[u32]) -> usize {
    if let Some(size) = any.fixed_value_size() {
        return index.len() * size;
    }
    let Some(&first) = index.first() else {
        return 0;
    };
    // As in a view of part of a vector, or of one value.
    if index.iter().zip(first..).all(|(&i, want)| i == want) {
        return any.value_size(first..first + index.len() as u32);
    }
    let n = index.len();
    crate::stack::grow(|| match any {
        Any::String(v) => SLOT * n + bytes_size(&v.table, index),
        Any::Bytes(v) => SLOT * n + bytes_size(&v.table, index),
        Any::Record(v) => {
            let fields = v.fields.iter().map(|f| view_size(f, index));
            fields.sum::<usize>().max(SLOT * n)
        }
        Any::Array(v) => SLOT * n + lists_size(&v.offsets, &v.values, index),
        Any::Set(v) => SLOT * n + lists_size(&v.offsets, &v.values, index),
        Any::Map(v) => {
            SLOT * n
                + lists_size(&v.offsets, &v.keys, index)
                + lists_size(&v.offsets, &v.values, index)
        }
        Any::Union(v) => dynamic_view_size(v.dynamic(), index),
        Any::Dynamic(v) => dynamic_view_size(v, index),
        Any::Error(v) => view_size(&v.vals, index),
        Any::Named(v) => view_size(&v.any, index),
        Any::Super(v) => view_size(&v.values, index),
        Any::Option(v) => view_size(&v.any, index),
        Any::NoRip(v) => view_size(&v.any, index),
        Any::Dict(v) => dict_size(&v.any, index.iter().map(|&i| v.index[i as usize])),
        Any::View(v) => {
            let index: Vec<u32> = index.iter().map(|&i| v.index[i as usize]).collect();
            view_size(&v.any, &index)
        }
        _ => index.iter().map(|&i| any.value_size(i..i + 1)).sum(),
    })
}

fn bytes_size(table: &BytesTable, index: &[u32]) -> usize {
    index.iter().map(|&i| table.byte_count(i..i + 1)).sum()
}

/// The size of the values of a dictionary of `any` at `index`.
fn dict_size(any: &Any, index: impl Iterator<Item = u8>) -> usize {
    let mut counts = [0usize; 256];
    index.for_each(|i| counts[usize::from(i)] += 1);
    (0..any.len())
        .zip(counts)
        .filter(|&(_, count)| count > 0)
        .map(|(slot, count)| count * any.value_size(slot..slot + 1))
        .sum()
}

/// The size of the elements in `values` of the lists at `index`, where
/// `offsets` has the start of each list.
fn lists_size(offsets: &[u32], values: &Any, index: &[u32]) -> usize {
    let range = |i: u32| offsets[i as usize]..offsets[i as usize + 1];
    if let Some(size) = values.fixed_value_size() {
        return size * index.iter().map(|&i| range(i).len()).sum::<usize>();
    }
    let mut size = 0;
    let mut slots: Vec<u32> = Vec::new();
    // A list may be repeated many times, as one copied to all the elements
    // of an array is, so its elements are measured once.
    for run in index.chunk_by(|a, b| a == b) {
        let r = range(run[0]);
        if run.len() > 1 || r.len() > GATHER {
            size += run.len() * values.value_size(r);
            continue;
        }
        slots.extend(r);
        if slots.len() > GATHER {
            size += view_size(values, &slots);
            slots.clear();
        }
    }
    size + view_size(values, &slots)
}

fn dynamic_view_size(d: &Dynamic, index: &[u32]) -> usize {
    let forward = d.forward_tag_map();
    let mut slots = vec![Vec::new(); d.values.len()];
    for &i in index {
        slots[d.tags[i as usize] as usize].push(forward[i as usize]);
    }
    let sizes = d.values.iter().zip(&slots).map(|(v, s)| view_size(v, s));
    SLOT * index.len() + sizes.sum::<usize>()
}

/// The size of the value of `any` at each of `slots`, and how many times in a
/// row the slot is repeated, as those of a value copied to all the elements
/// of an array are.
fn repeated_sizes<'a>(
    any: &'a Any,
    slots: &'a mut dyn Iterator<Item = u32>,
) -> impl Iterator<Item = (usize, usize)> + 'a {
    let mut slots = slots.peekable();
    std::iter::from_fn(move || {
        let slot = slots.next()?;
        let mut count = 1;
        while slots.next_if_eq(&slot).is_some() {
            count += 1;
        }
        Some((any.value_size(slot..slot + 1), count))
    })
}

fn dynamic_value_size(d: &Dynamic, slots: Range<u32>) -> usize {
    let n = slots.len();
    if n as u32 == d.len() {
        let sizes = d.values.iter().map(|v| v.value_size(0..v.len()));
        return SLOT * n + sizes.sum::<usize>();
    }
    let slots = slots.start as usize..slots.end as usize;
    let (tags, forward) = (&d.tags[slots.clone()], &d.forward_tag_map()[slots]);
    if let ([tag], [slot]) = (tags, forward) {
        return SLOT + d.values[*tag as usize].value_size(*slot..*slot + 1);
    }
    // The slots in each vector are adjacent.
    let mut ranges = vec![0..0; d.values.len()];
    for (&tag, &slot) in tags.iter().zip(forward) {
        let range = &mut ranges[tag as usize];
        if range.start == range.end {
            *range = slot..slot;
        }
        range.end = slot + 1;
    }
    let sizes = d.values.iter().zip(ranges).map(|(v, r)| v.value_size(r));
    SLOT * n + sizes.sum::<usize>()
}

#[cfg(test)]
mod tests {
    use superdb::Context;

    use super::*;
    use crate::{DynamicValueBuilder, pick};

    #[test]
    fn value_sizes_add_up() {
        let sctx = Context::new();
        let mut b = DynamicValueBuilder::new();
        for v in [
            "1",
            "\"abc\"",
            "{x:1,s:\"defg\"}",
            "{x:2,s:\"\"}",
            "[1,2,3]",
            "[]",
            "[1,\"a\",\"bcd\"]",
            "[\"b\",1]",
            "map{\"k\":[1,2]}",
            "{a:[{s:\"x\"},{s:\"yz\"}],e:error(\"bad\")}",
            "null",
            "\"hi\"",
        ] {
            b.write_value(&sctx, &superdb::sup::parse_value(&sctx, v).unwrap());
        }
        let all = b.build(&sctx);
        let Any::Dynamic(d) = &all else {
            panic!("not of mixed types");
        };
        let mut vecs = vec![all.clone(), pick(&all, &[3, 3, 3, 4, 5, 6, 2, 0])];
        for v in &d.values {
            let last = v.len() - 1;
            vecs.push(v.clone());
            vecs.push(pick(v, &[last, 0, 0]));
            vecs.push(pick(v, &(0..=last).chain(0..=last).collect::<Vec<_>>()));
        }
        for vec in &vecs {
            let sizes = vec.value_sizes();
            assert!(vec.size_bound() >= sizes.iter().sum());
            assert!(vec.close_size_bound() >= sizes.iter().sum());
            assert!(vec.max_value_size() >= sizes.iter().copied().max().unwrap_or(0));
            assert_eq!(sizes.len(), vec.len() as usize);
            for lo in 0..=vec.len() {
                for hi in lo..=vec.len() {
                    let want: usize = sizes[lo as usize..hi as usize].iter().sum();
                    assert_eq!(vec.value_size(lo..hi), want, "{lo}..{hi}");
                }
            }
        }
        // Shared values count each time.
        let copies = pick(&all, &[9; 5]);
        assert_eq!(copies.value_size(0..5), 5 * all.value_size(9..10));
    }

    #[test]
    fn max_len_follows_the_table() {
        let mut t = BytesTable::new_empty(0);
        assert_eq!(t.max_len(), 0);
        t.append(b"abc");
        assert_eq!(t.max_len(), 3);
        t.append(b"abcdef");
        assert_eq!(t.clone().max_len(), 6);
        t.extend(&[0, 9, 10], b"0123456789");
        assert_eq!(t.max_len(), 9);
        t.reset();
        t.extend(&[0, 1, 2, 3, 4], b"0123");
        assert_eq!(t.max_len(), 1);
    }

    #[test]
    fn view_sizes_add_up_in_any_order() {
        let sctx = Context::new();
        let vals: Vec<superdb::Value> = (0..600usize)
            .map(|i| {
                let s = "x".repeat(i * 7 % 23);
                let tags = vec![format!("\"{s}\""); i % 4].join(",");
                match i % 5 {
                    0 => format!("{{s:\"{s}\",tags:[{tags}],o:{{n:{i}}}}}"),
                    1 => format!("[{i},\"{s}\",[{tags}]]"),
                    2 => format!("map{{\"{s}\":[{tags}]}}"),
                    3 => format!("error({{e:\"{s}\",m:set[\"{s}\",{i}]}})"),
                    _ => format!("\"{s}\""),
                }
            })
            .map(|s| superdb::sup::parse_value(&sctx, &s).unwrap())
            .collect();
        let all = crate::from_values(&sctx, &vals).unwrap();
        let n = all.len();
        let sizes = all.value_sizes();
        // All in another order, some repeated in turn or in runs, and few.
        let indexes: [Vec<u32>; 4] = [
            (0..n).map(|i| i * 77 % n).collect(),
            (0..n).map(|i| i % 7 * 31).collect(),
            (0..n).rev().map(|i| i / 9).collect(),
            vec![500, 3],
        ];
        for index in &indexes {
            let want: usize = index.iter().map(|&i| sizes[i as usize]).sum();
            assert_eq!(view_size(&all, index), want);
            let view = pick(&all, index);
            assert!(view.size_bound() >= want);
            assert!(view.close_size_bound() >= want);
            assert!(view.close_size_bound() <= view.size_bound());
            assert_eq!(view.value_size(0..view.len()), want);
            // A view of a view.
            let twice: Vec<u32> = (0..view.len()).rev().collect();
            assert_eq!(view_size(&view, &twice), want);
        }
        // One large value doesn't make the bound on a sort's view high.
        let strings = ["a".repeat(9000), "b".repeat(9), "c".repeat(9)];
        let strings: Vec<superdb::Value> = (strings.iter())
            .map(|s| superdb::sup::parse_value(&sctx, &format!("\"{s}\"")).unwrap())
            .collect();
        let strings = crate::from_values(&sctx, &strings).unwrap();
        let view = |index: &[u32]| Any::from(crate::View::new(strings.clone(), index.to_vec()));
        assert!(view(&[2, 0, 1]).size_bound() > 27000);
        assert_eq!(view(&[2, 0, 1]).close_size_bound(), 9018 + 3 * SLOT);
        assert!(view(&[0, 1, 0]).close_size_bound() > 18000);
        // A dictionary of values of different sizes.
        let strings = pick(&all, &[4, 9, 14]);
        let index: Vec<u8> = (0..300).map(|i| (i * i % 3) as u8).collect();
        let mut counts = vec![0; 3];
        index.iter().for_each(|&i| counts[usize::from(i)] += 1);
        let dict: Any = crate::Dict::new(strings, index, counts).into();
        let want: usize = dict.value_sizes().iter().sum();
        assert_eq!(dict.value_size(0..300), want);
        let order: Vec<u32> = (0..300).map(|i| i * 7 % 300).collect();
        assert_eq!(view_size(&dict, &order), want);
    }
}
