//! The fuser, which computes the fused type of a sequence of types.  This is
//! a port of the Fuser of SuperDB (fuser.go and fieldorder.go), which
//! BSUP writers use to compute the fused types of frames and super frames,
//! so this crate writes the same fused types as SuperDB.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::context::Context;
use crate::error::Result;
use crate::types::{flatten, Field, Kind, Primitive, Type};

/// The error of [`Fuser::fuse`] for a type too deep to fuse (only in a
/// browser).
pub const TOO_DEEP: &str = "type too deeply nested to fuse";

/// Whether `e` is [`Fuser::fuse`]'s error for a type too deep to fuse or
/// to translate into its context.
pub fn is_too_deep(e: &crate::Error) -> bool {
    let e = e.to_string();
    e == TOO_DEEP || e.starts_with("type value nested more than ")
}

/// The depth of `t` (zero for a type that refers to no other), at `level`
/// in the type being measured, or more than `max` if it's deeper than that.
/// `memo` has the depths of the types measured so far.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn depth(t: &Type, memo: &mut HashMap<Type, usize>, max: usize, level: usize) -> usize {
    if level > max {
        return max + 1;
    }
    if let Some(&d) = memo.get(t) {
        return d;
    }
    let deepest = |ts: &mut dyn Iterator<Item = &Type>, memo: &mut HashMap<Type, usize>| {
        let mut d = 0;
        for t in ts {
            d = d.max(depth(t, memo, max, level + 1));
            if d > max {
                break;
            }
        }
        d + 1
    };
    let d = match t {
        Type::Record(fields) => deepest(&mut fields.iter().map(|f| &f.ty), memo),
        Type::Array(x) | Type::Set(x) | Type::Error(x) | Type::Super(x) | Type::Option(x) => {
            deepest(&mut std::iter::once::<&Type>(x), memo)
        }
        Type::Map(kv) => deepest(&mut [&kv.0, &kv.1].into_iter(), memo),
        Type::Union(members) => deepest(&mut members.iter(), memo),
        Type::Named(n) => deepest(&mut std::iter::once::<&Type>(n.inner()), memo),
        _ => 0,
    };
    memo.insert(t.clone(), d);
    d
}

/// Fuser computes a fused supertype of all the types passed to
/// [`Fuser::fuse`].
///
/// The supertype is a type of the type system: it has no super types and
/// `any` absorbs every type except `missing`.  The fused type (see
/// [`Fuser::fused_type`]) is a type of the data model, which marks with
/// super types where the supertype differs from the fused types so that
/// each value can carry its own type.
///
/// The fuser creates its types in a [`Context`], into which it translates
/// the types it's given.
pub struct Fuser {
    sctx: Context,
    sup: Option<Type>,
    subtypes: Vec<Type>,
    seen: HashSet<Type>,
    ordered: Option<Type>,
    fused: HashMap<(Type, Type), Type>,
    merged: HashMap<(Type, Type), Type>,
    normalized: HashMap<Type, Type>,
}

impl Fuser {
    /// Returns a new fuser whose types are types of `sctx`.
    pub fn new(sctx: &Context) -> Fuser {
        Fuser {
            sctx: sctx.clone(),
            sup: None,
            subtypes: Vec::new(),
            seen: HashSet::new(),
            ordered: None,
            fused: HashMap::new(),
            merged: HashMap::new(),
            normalized: HashMap::new(),
        }
    }

    /// Returns the fuser's context.
    pub fn context(&self) -> &Context {
        &self.sctx
    }

    /// Returns true if no types have been fused.
    pub fn is_empty(&self) -> bool {
        self.sup.is_none()
    }

    /// Fuses `t` into the supertype.  It fails if `t` can't be translated
    /// into the fuser's context (see [`Context::translate_type`]).
    pub fn fuse(&mut self, t: &Type) -> Result<()> {
        let t = &self.sctx.translate_type(t)?;
        if self.seen.contains(t) {
            return Ok(());
        }
        // In a browser, fusing recurses for each level of the types fused,
        // on a stack that can't grow, so types (and supertypes) too deep
        // are an error (see is_too_deep) before fusing them.
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        {
            let max = crate::typedefs::MAX_FUSED_TYPE_DEPTH;
            let mut memo = HashMap::new();
            if depth(t, &mut memo, max, 0) > max {
                return Err(crate::Error::msg(TOO_DEEP));
            }
            if let Some(s) = &self.sup {
                if depth(s, &mut memo, max, 0) > max {
                    return Err(crate::Error::msg(TOO_DEEP));
                }
            }
        }
        self.seen.insert(t.clone());
        self.subtypes.push(t.clone());
        self.ordered = None;
        let t = self.normalize(t);
        self.sup = Some(match self.sup.take() {
            None => t,
            Some(s) => self.fuse2(&s, &t),
        });
        Ok(())
    }

    /// Returns the supertype with the fields of each record type ordered by
    /// the field orders of the fused types, or `None` if no types have been
    /// fused.  The supertype has no super types (`Type::Super`); see
    /// [`Fuser::fused_type`] for the type that has them.
    pub fn super_type(&mut self) -> Option<Type> {
        if self.ordered.is_none() {
            if let Some(sup) = self.sup.clone() {
                let mut o = FieldOrderer::new(&self.sctx);
                for sub in &self.subtypes {
                    o.vote(&sup, sub);
                }
                self.ordered = Some(o.reorder(&sup));
            }
        }
        self.ordered.clone()
    }

    /// Returns the fused type of the types fused so far, or `None` if no
    /// types have been fused.
    pub fn fused_type(&mut self) -> Option<Type> {
        let mut sup = self.super_type()?;
        let subtypes = self.subtypes.clone();
        for sub in &subtypes {
            sup = self.merge(&sup, sub);
        }
        Some(self.sctx.any_to_super(&sup))
    }

    fn fuse2(&mut self, a: &Type, b: &Type) -> Type {
        crate::stack::grow(|| {
            if a == b {
                return a.clone();
            }
            let key = (a.clone(), b.clone());
            if let Some(t) = self.fused.get(&key) {
                return t.clone();
            }
            let t = self.fuse1(a, b);
            self.fused.insert(key, t.clone());
            t
        })
    }

    fn fuse1(&mut self, a: &Type, b: &Type) -> Type {
        if let Type::Super(t) = a {
            return self.fuse2(t, b);
        }
        if let Type::Super(t) = b {
            return self.fuse2(a, t);
        }
        if is_any(a) || is_any(b) {
            return any_type(&self.sctx, has_missing(a) || has_missing(b));
        }
        match (a, b) {
            (Type::Record(af), Type::Record(bf)) => {
                let mut fields = Vec::new();
                let (a_index, b_index) = (FieldIndex::new(af), FieldIndex::new(bf));
                for f in af.iter() {
                    let t = match b_index.get(&f.name) {
                        Some(i) => self.fuse2(&f.ty, &bf[i].ty),
                        None => self.fuse2(&f.ty, &Type::MISSING),
                    };
                    fields.push(Field::new(f.name.clone(), t));
                }
                for g in bf.iter() {
                    if a_index.get(&g.name).is_some() {
                        continue;
                    }
                    let t = self.fuse2(&g.ty, &Type::MISSING);
                    fields.push(Field::new(g.name.clone(), t));
                }
                fields.sort_by(|x, y| x.name.cmp(&y.name));
                return self.sctx.must_lookup_type_record(fields);
            }
            (Type::Array(x), Type::Array(y)) => {
                let t = self.fuse_elem(x, y);
                return self.sctx.lookup_type_array(&t);
            }
            (Type::Set(x), Type::Set(y)) => {
                let t = self.fuse_elem(x, y);
                return self.sctx.lookup_type_set(&t);
            }
            (Type::Map(x), Type::Map(y)) => {
                let k = self.fuse_elem(&x.0, &y.0);
                let v = self.fuse_elem(&x.1, &y.1);
                return self.sctx.lookup_type_map(&k, &v);
            }
            (Type::Union(_), _) => {
                let mut types = Vec::new();
                self.extend_union(&mut types, a, Combine::Fuse);
                self.extend_union(&mut types, b, Combine::Fuse);
                return union_of(&self.sctx, types);
            }
            (Type::Enum(x), Type::Enum(y)) => {
                let added: Vec<String> = y.iter().filter(|s| !x.contains(s)).cloned().collect();
                if added.is_empty() {
                    return a.clone();
                }
                let mut symbols = x.to_vec();
                symbols.extend(added);
                return self.sctx.lookup_type_enum(symbols);
            }
            (Type::Error(x), Type::Error(y)) => {
                let t = self.fuse2(x, y);
                return self.sctx.lookup_type_error(&t);
            }
            (Type::Option(x), Type::Option(y)) => {
                let t = self.fuse2(x, y);
                return option(&self.sctx, t);
            }
            _ => {}
        }
        // Named types are a barrier to fusion: they're fused with the other
        // type into a union.
        if matches!(b, Type::Union(_) | Type::Option(_)) {
            return self.fuse2(b, a);
        }
        make_union(&self.sctx, vec![a.clone(), b.clone()])
    }

    /// Fuses the element types of two containers.  The element type of an
    /// empty container is `none`, which is absorbed by the other.
    fn fuse_elem(&mut self, a: &Type, b: &Type) -> Type {
        if *a == Type::NONE {
            return b.clone();
        }
        if *b == Type::NONE {
            return a.clone();
        }
        self.fuse2(a, b)
    }

    fn normalize(&mut self, t: &Type) -> Type {
        if let Some(out) = self.normalized.get(t) {
            return out.clone();
        }
        let out = self.normalize1(t);
        self.normalized.insert(t.clone(), out.clone());
        out
    }

    fn normalize1(&mut self, t: &Type) -> Type {
        crate::stack::grow(|| {
            if let Type::Super(inner) = t {
                return self.normalize(inner);
            }
            if is_any(t) {
                return Type::ANY;
            }
            match t {
                Type::Record(fields) => {
                    let fields = fields
                        .iter()
                        .map(|f| Field::new(f.name.clone(), self.normalize(&f.ty)))
                        .collect();
                    self.sctx.must_lookup_type_record(fields)
                }
                Type::Array(x) => {
                    let t = self.normalize(x);
                    self.sctx.lookup_type_array(&t)
                }
                Type::Set(x) => {
                    let t = self.normalize(x);
                    self.sctx.lookup_type_set(&t)
                }
                Type::Map(kv) => {
                    let k = self.normalize(&kv.0);
                    let v = self.normalize(&kv.1);
                    self.sctx.lookup_type_map(&k, &v)
                }
                Type::Union(members) => {
                    let mut types = Vec::new();
                    for m in members.iter() {
                        let m = self.normalize(m);
                        self.extend_union(&mut types, &m, Combine::Fuse);
                    }
                    union_of(&self.sctx, types)
                }
                Type::Option(x) => {
                    let t = self.normalize(x);
                    option(&self.sctx, t)
                }
                Type::Error(x) => {
                    let t = self.normalize(x);
                    self.sctx.lookup_type_error(&t)
                }
                _ => t.clone(),
            }
        })
    }

    fn merge(&mut self, sup: &Type, sub: &Type) -> Type {
        let key = (sup.clone(), sub.clone());
        if let Some(t) = self.merged.get(&key) {
            return t.clone();
        }
        let t = self.merge1(sup, sub);
        self.merged.insert(key, t.clone());
        t
    }

    fn merge1(&mut self, sup: &Type, sub: &Type) -> Type {
        crate::stack::grow(|| {
            if is_any(sup) || union_has_any(sup) {
                // A value fused into any is a value of super(all), which
                // carries the value's own type.
                return self.sctx.super_all();
            }
            if sup == sub {
                return sup.clone();
            }
            if let Type::Super(inner) = sup {
                let t = self.merge(inner, sub);
                return to_super(&self.sctx, t);
            }
            if let Type::Super(inner) = sub {
                let t = self.merge(sup, inner);
                return to_super(&self.sctx, t);
            }
            if let Type::Union(members) = sub {
                if !matches!(sup, Type::Union(_)) {
                    // The members of sub were fused into the single type sup.
                    let mut s = sup.clone();
                    for m in members.iter() {
                        s = no_super(&self.merge(&s, m));
                    }
                    return to_super(&self.sctx, s);
                }
            }
            match (sup, sub) {
                (Type::Record(sf), Type::Record(bf)) => {
                    let mut fields: Vec<Field> = sf.to_vec();
                    let (s_index, b_index) = (FieldIndex::new(sf), FieldIndex::new(bf));
                    for g in bf.iter() {
                        if let Some(k) = s_index.get(&g.name) {
                            fields[k].ty = self.merge(&fields[k].ty, &g.ty);
                        }
                    }
                    // A field of sup that's not in sub is missing from sub's
                    // values.
                    for (k, f) in sf.iter().enumerate() {
                        if b_index.get(&f.name).is_none() {
                            fields[k].ty = self.merge(&fields[k].ty, &Type::MISSING);
                        }
                    }
                    let t = self.sctx.must_lookup_type_record(fields);
                    if !order_preserved(&s_index, bf) {
                        return to_super(&self.sctx, t);
                    }
                    t
                }
                (Type::Array(x), Type::Array(y)) => {
                    let t = self.merge_elem(x, y);
                    to_super(&self.sctx, self.sctx.lookup_type_array(&t))
                }
                (Type::Set(x), Type::Set(y)) => {
                    let t = self.merge_elem(x, y);
                    to_super(&self.sctx, self.sctx.lookup_type_set(&t))
                }
                (Type::Map(x), Type::Map(y)) => {
                    let k = self.merge_elem(&x.0, &y.0);
                    let v = self.merge_elem(&x.1, &y.1);
                    to_super(&self.sctx, self.sctx.lookup_type_map(&k, &v))
                }
                (Type::Union(members), _) => {
                    let mut types = members.to_vec();
                    self.extend_union(&mut types, sub, Combine::Merge);
                    if types.len() == 1 {
                        return types.pop().unwrap();
                    }
                    to_super(&self.sctx, make_union(&self.sctx, types))
                }
                (Type::Enum(x), Type::Enum(y)) => {
                    let added: Vec<String> = y.iter().filter(|s| !x.contains(s)).cloned().collect();
                    if added.is_empty() {
                        return sup.clone();
                    }
                    let mut symbols = x.to_vec();
                    symbols.extend(added);
                    to_super(&self.sctx, self.sctx.lookup_type_enum(symbols))
                }
                (Type::Error(x), Type::Error(y)) => {
                    let t = self.merge(x, y);
                    to_super(&self.sctx, self.sctx.lookup_type_error(&t))
                }
                (Type::Option(x), Type::Option(y)) => {
                    let t = no_super(&self.merge(x, y));
                    to_super(&self.sctx, option(&self.sctx, t))
                }
                // A named type is a barrier to fusion, as is any other pairing
                // the supertype doesn't allow.
                _ => sup.clone(),
            }
        })
    }

    fn merge_elem(&mut self, a: &Type, b: &Type) -> Type {
        if *a == Type::NONE {
            return b.clone();
        }
        if *b == Type::NONE {
            return a.clone();
        }
        self.merge(a, b)
    }

    /// Adds `t` to `types` maintaining the invariant that `types` holds at
    /// most one unnamed type of each complex kind and no unions.  A type of
    /// the same complex kind as a member is combined with it.
    fn extend_union(&mut self, types: &mut Vec<Type>, t: &Type, combine: Combine) {
        crate::stack::grow(|| {
            match t {
                // Named types, including the versions of one type, and ref
                // types are barriers to fusion, so distinct ones are members
                // of the union.
                Type::Named(n) => {
                    // Pointers are enough since both are types of the
                    // fuser's context, and a union can have many.
                    let same = |m: &Type| matches!(m, Type::Named(x) if Arc::ptr_eq(x, n));
                    if !types.iter().any(same) {
                        types.push(t.clone());
                    }
                    return;
                }
                Type::Ref(_) => {
                    if !types.contains(t) {
                        types.push(t.clone());
                    }
                    return;
                }
                Type::Union(members) => {
                    for m in members.iter() {
                        self.extend_union(types, m, combine);
                    }
                    return;
                }
                Type::Super(inner) => return self.extend_union(types, inner, combine),
                _ => {}
            }
            let kind = t.kind();
            #[allow(clippy::needless_range_loop)]
            for i in 0..types.len() {
                if types[i] == *t {
                    return;
                }
                if kind != Kind::Primitive && kind == types[i].kind() && !is_barrier(&types[i]) {
                    let m = types[i].clone();
                    let c = match combine {
                        Combine::Fuse => self.fuse2(&m, t),
                        Combine::Merge => self.merge(&m, t),
                    };
                    types[i] = no_super(&c);
                    return;
                }
            }
            types.push(no_super(t));
        })
    }
}

#[derive(Clone, Copy)]
enum Combine {
    Fuse,
    Merge,
}

fn is_any(t: &Type) -> bool {
    matches!(t, Type::Primitive(Primitive::Any | Primitive::All))
}

fn has_missing(t: &Type) -> bool {
    match t {
        Type::Primitive(Primitive::Missing) => true,
        Type::Union(members) => members.contains(&Type::MISSING),
        _ => false,
    }
}

fn any_type(sctx: &Context, missing: bool) -> Type {
    if missing {
        make_union(sctx, vec![Type::ANY, Type::MISSING])
    } else {
        Type::ANY
    }
}

fn union_of(sctx: &Context, types: Vec<Type>) -> Type {
    if types.iter().any(is_any) {
        return any_type(sctx, types.contains(&Type::MISSING));
    }
    if types.len() == 1 {
        return types.into_iter().next().unwrap();
    }
    make_union(sctx, types)
}

fn make_union(sctx: &Context, types: Vec<Type>) -> Type {
    let types = flatten(types);
    if types.len() == 1 {
        return types.into_iter().next().unwrap();
    }
    sctx.must_lookup_type_union(&types)
}

fn union_has_any(t: &Type) -> bool {
    matches!(t, Type::Union(members) if members.iter().any(is_any))
}

fn no_super(t: &Type) -> Type {
    crate::stack::grow(|| match t {
        Type::Super(inner) => (**inner).clone(),
        _ => t.clone(),
    })
}

fn to_super(sctx: &Context, t: Type) -> Type {
    match t {
        Type::Super(_) => t,
        _ => sctx.must_lookup_type_super(&t),
    }
}

fn option(sctx: &Context, t: Type) -> Type {
    sctx.lookup_type_option(&t)
}

fn order_preserved(fused: &FieldIndex, child: &[Field]) -> bool {
    let index = |name: &str| fused.get(name).map_or(-1, |i| i as i64);
    let mut off: i64 = -1;
    for f in child {
        if off < 0 {
            off = index(&f.name);
            continue;
        }
        let next = index(&f.name);
        if next < off {
            return false;
        }
        off = next;
    }
    true
}

/// Finds the fields of a record type by name.
struct FieldIndex<'a> {
    fields: &'a [Field],
    /// The index of each field, if there are enough that hashing is faster
    /// than comparing names.
    map: Option<HashMap<&'a str, usize>>,
}

impl<'a> FieldIndex<'a> {
    fn new(fields: &'a [Field]) -> FieldIndex<'a> {
        let entries = || fields.iter().enumerate().map(|(i, f)| (&*f.name, i));
        FieldIndex {
            fields,
            map: (fields.len() > 32).then(|| entries().collect()),
        }
    }

    fn get(&self, name: &str) -> Option<usize> {
        match &self.map {
            Some(map) => map.get(name).copied(),
            None => self.fields.iter().position(|f| &*f.name == name),
        }
    }
}

/// Orders the fields of the record types of a supertype by rank aggregation
/// over the field orders of the fused types (see fieldorder.go in SuperDB).
struct FieldOrderer {
    sctx: Context,
    /// For each record type, the orders of its fields (by index) in the fused
    /// types and the number of times each was voted for.
    votes: HashMap<Type, HashMap<Vec<u32>, i64>>,
    memo: HashMap<Type, Type>,
}

impl FieldOrderer {
    fn new(sctx: &Context) -> FieldOrderer {
        FieldOrderer {
            sctx: sctx.clone(),
            votes: HashMap::new(),
            memo: HashMap::new(),
        }
    }

    fn vote(&mut self, sup: &Type, sub: &Type) {
        crate::stack::grow(|| {
            let sub = no_super(sub);
            if let Type::Union(members) = &sub {
                if !matches!(sup, Type::Union(_)) {
                    for m in members.iter() {
                        self.vote(sup, m);
                    }
                    return;
                }
            }
            match sup {
                Type::Record(sf) => {
                    let Type::Record(bf) = &sub else { return };
                    let index = FieldIndex::new(sf);
                    let mut order = Vec::with_capacity(bf.len());
                    for g in bf.iter() {
                        if let Some(i) = index.get(&g.name) {
                            order.push(i as u32);
                            self.vote(&sf[i].ty, &g.ty);
                        }
                    }
                    let votes = self.votes.entry(sup.clone()).or_default();
                    *votes.entry(order).or_default() += 1;
                }
                Type::Array(x) => {
                    if let Type::Array(y) = &sub {
                        self.vote(x, y);
                    }
                }
                Type::Set(x) => {
                    if let Type::Set(y) = &sub {
                        self.vote(x, y);
                    }
                }
                Type::Map(x) => {
                    if let Type::Map(y) = &sub {
                        self.vote(&x.0, &y.0);
                        self.vote(&x.1, &y.1);
                    }
                }
                Type::Error(x) => {
                    if let Type::Error(y) = &sub {
                        self.vote(x, y);
                    }
                }
                Type::Option(x) => {
                    if let Type::Option(y) = &sub {
                        self.vote(x, y);
                    }
                }
                Type::Union(members) => {
                    if let Type::Union(sm) = &sub {
                        for m in sm.iter() {
                            self.vote(sup, m);
                        }
                        return;
                    }
                    if is_barrier(&sub) || sub.kind() == Kind::Primitive {
                        return;
                    }
                    for m in members.iter() {
                        if m.kind() == sub.kind() && !is_barrier(m) {
                            self.vote(m, &sub);
                            return;
                        }
                    }
                }
                // Named and ref types are barriers to fusion so their bodies
                // aren't reordered.
                _ => {}
            }
        })
    }

    fn reorder(&mut self, t: &Type) -> Type {
        crate::stack::grow(|| {
            if let Some(out) = self.memo.get(t) {
                return out.clone();
            }
            let out = match t {
                Type::Record(fields) => {
                    let mut fields: Vec<Field> = fields
                        .iter()
                        .map(|f| Field::new(f.name.clone(), self.reorder(&f.ty)))
                        .collect();
                    if let Some(votes) = self.votes.get(t) {
                        fields = rank(votes, fields);
                    }
                    self.sctx.must_lookup_type_record(fields)
                }
                Type::Array(x) => {
                    let t = self.reorder(x);
                    self.sctx.lookup_type_array(&t)
                }
                Type::Set(x) => {
                    let t = self.reorder(x);
                    self.sctx.lookup_type_set(&t)
                }
                Type::Map(kv) => {
                    let k = self.reorder(&kv.0);
                    let v = self.reorder(&kv.1);
                    self.sctx.lookup_type_map(&k, &v)
                }
                Type::Error(x) => {
                    let t = self.reorder(x);
                    self.sctx.lookup_type_error(&t)
                }
                Type::Option(x) => {
                    let t = self.reorder(x);
                    option(&self.sctx, t)
                }
                Type::Union(members) => {
                    let members: Vec<Type> = members.iter().map(|m| self.reorder(m)).collect();
                    make_union(&self.sctx, members)
                }
                _ => t.clone(),
            };
            self.memo.insert(t.clone(), out.clone());
            out
        })
    }
}

/// Orders `fields` by the pairwise margins of `votes`, the orders of fields
/// voted for and the number of votes for each: it repeatedly takes the best
/// remaining field (by Copeland score, then net margin, then name) that no
/// remaining field beats.
fn rank(votes: &HashMap<Vec<u32>, i64>, fields: Vec<Field>) -> Vec<Field> {
    match sole_order(votes, fields.len()) {
        Some(order) => order.into_iter().map(|i| fields[i].clone()).collect(),
        None => rank_by_score(votes, fields),
    }
}

/// The order of `n` fields that [`rank`] would compute, in linear time, if
/// the orders voted for agree and allow only one: if the graph that joins
/// the adjacent fields of each has a single topological order.  Each field
/// then beats the next, so the first remaining is always the only one
/// unbeaten.
fn sole_order(votes: &HashMap<Vec<u32>, i64>, n: usize) -> Option<Vec<usize>> {
    let mut nexts = vec![Vec::new(); n];
    let mut indegree = vec![0usize; n];
    for order in votes.keys() {
        for pair in order.windows(2) {
            nexts[pair[0] as usize].push(pair[1] as usize);
            indegree[pair[1] as usize] += 1;
        }
    }
    let mut ready: Vec<usize> = (0..n).filter(|&x| indegree[x] == 0).collect();
    let mut out = Vec::with_capacity(n);
    while let Some(x) = ready.pop() {
        if !ready.is_empty() {
            return None;
        }
        out.push(x);
        for &y in &nexts[x] {
            indegree[y] -= 1;
            if indegree[y] == 0 {
                ready.push(y);
            }
        }
    }
    // A cycle leaves fields out.
    (out.len() == n).then_some(out)
}

/// [`rank`] for any votes.
///
/// A record may have many thousands of fields, as when its field names are
/// data, so this avoids scoring every field against every other.  If two
/// fields are in the same orders and one is first in all of them, it beats
/// the other and does as well or better against any third, so it's taken
/// first.  The fields are thus divided into chains of such fields, and only
/// the first remaining field of each chain has a score.
fn rank_by_score(votes: &HashMap<Vec<u32>, i64>, fields: Vec<Field>) -> Vec<Field> {
    let n = fields.len();
    let mut names: Vec<usize> = (0..n).collect();
    names.sort_by(|&a, &b| fields[a].name.cmp(&fields[b].name));
    let mut name_rank = vec![0; n];
    for (i, &x) in names.iter().enumerate() {
        name_rank[x] = i;
    }
    let mut r = Ranker::new(votes, n);
    // The remaining fields of each chain, last to first, less the first,
    // which is in `heads` with its score.
    let mut chains = r.chains(&names);
    let mut heads: Vec<(usize, usize, Score)> = Vec::with_capacity(chains.len());
    // The index in `heads` of each field in it.
    let mut slots = vec![usize::MAX; n];
    for (c, chain) in chains.iter_mut().enumerate() {
        let x = chain.pop().expect("a chain has a field");
        slots[x] = heads.len();
        heads.push((x, c, r.score(x)));
    }
    let mut out = Vec::with_capacity(n);
    let key = |&(x, _, s): &(usize, usize, Score)| {
        let name = std::cmp::Reverse(name_rank[x]);
        (s.beaten == 0, s.copeland, s.net, name)
    };
    while let Some(best) = (0..heads.len()).max_by_key(|&i| key(&heads[i])) {
        let (x, c, score) = heads[best];
        out.push(fields[x].clone());
        r.taken[x] = true;
        slots[x] = usize::MAX;
        heads.swap_remove(best);
        if let Some(moved) = heads.get(best) {
            slots[moved.0] = best;
        }
        // Take x from the scores of the other heads.
        if heads.len() * r.places[x].len() < r.reach(x) {
            for (y, _, s) in heads.iter_mut() {
                s.add(r.margin(*y, x), -1);
            }
        } else {
            r.margins(x, |y, m| {
                if let Some((_, _, s)) = heads.get_mut(slots[y]) {
                    s.add(-m, -1);
                }
            });
        }
        if let Some(y) = chains[c].pop() {
            slots[y] = heads.len();
            heads.push((y, c, r.next_score(x, score, y)));
        }
    }
    out
}

/// How a field does against the remaining fields.
#[derive(Clone, Copy, Default)]
struct Score {
    /// The number that beat it.
    beaten: i64,
    /// The number it beats less the number that beat it.
    copeland: i64,
    /// The sum of its margins.
    net: i64,
}

impl Score {
    /// Adds (or, if `n` is -1, takes away) a field against which the margin
    /// is `m`.
    fn add(&mut self, m: i64, n: i64) {
        self.beaten += n * i64::from(m < 0);
        self.copeland += n * m.signum();
        self.net += n * m;
    }
}

/// The state of [`rank_by_score`].
struct Ranker<'a> {
    /// The orders voted for and the number of votes for each.
    orders: Vec<(&'a [u32], i64)>,
    /// The orders each field is in, ascending, and its place in each.
    places: Vec<Vec<(usize, usize)>>,
    taken: Vec<bool>,
    /// Zeros, for `margins`.
    row: Vec<i64>,
    /// The field for which `next_score` last saw each field.
    seen: Vec<usize>,
}

impl<'a> Ranker<'a> {
    fn new(votes: &'a HashMap<Vec<u32>, i64>, n: usize) -> Ranker<'a> {
        let orders: Vec<(&[u32], i64)> = votes.iter().map(|(o, &c)| (&o[..], c)).collect();
        let mut places = vec![Vec::new(); n];
        for (i, (order, _)) in orders.iter().enumerate() {
            for (at, &x) in order.iter().enumerate() {
                places[x as usize].push((i, at));
            }
        }
        Ranker {
            orders,
            places,
            taken: vec![false; n],
            row: vec![0; n],
            seen: vec![usize::MAX; n],
        }
    }

    /// Divides the fields, given in order of name, into chains, each last to
    /// first.
    fn chains(&self, names: &[usize]) -> Vec<Vec<usize>> {
        let mut groups: HashMap<Vec<usize>, Vec<usize>> = HashMap::new();
        for &x in names {
            let orders = self.places[x].iter().map(|p| p.0).collect();
            groups.entry(orders).or_default().push(x);
        }
        let mut chains: Vec<Vec<usize>> = Vec::new();
        for mut group in groups.into_values() {
            // Fields in no order all have the same score, so they stay in
            // order of name.
            group.sort_by_key(|&x| self.places[x].first().map(|p| p.1));
            let start = chains.len();
            for x in group {
                let follows = |chain: &&mut Vec<usize>| {
                    let last = &self.places[chain[chain.len() - 1]];
                    last.iter().zip(&self.places[x]).all(|(a, b)| a.1 < b.1)
                };
                match chains[start..].iter_mut().find(follows) {
                    Some(chain) => chain.push(x),
                    None => chains.push(vec![x]),
                }
            }
        }
        chains.iter_mut().for_each(|c| c.reverse());
        chains
    }

    /// The number of votes for `x` before `y` less those for `y` before `x`.
    fn margin(&self, x: usize, y: usize) -> i64 {
        let (mut xs, mut ys) = (&self.places[x][..], &self.places[y][..]);
        let mut m = 0;
        while let (Some(a), Some(b)) = (xs.first(), ys.first()) {
            if a.0 == b.0 {
                let count = self.orders[a.0].1;
                m += if a.1 < b.1 { count } else { -count };
            }
            if a.0 <= b.0 {
                xs = &xs[1..];
            }
            if b.0 <= a.0 {
                ys = &ys[1..];
            }
        }
        m
    }

    /// The total length of the orders `x` is in.
    fn reach(&self, x: usize) -> usize {
        self.places[x]
            .iter()
            .map(|p| self.orders[p.0].0.len())
            .sum()
    }

    /// Calls `f` with each remaining field that beats `x` or that it beats,
    /// and the margin of `x` against it.
    fn margins(&mut self, x: usize, mut f: impl FnMut(usize, i64)) {
        for &(i, at) in &self.places[x] {
            let (order, count) = self.orders[i];
            for &y in &order[..at] {
                self.row[y as usize] -= count;
            }
            for &y in &order[at + 1..] {
                self.row[y as usize] += count;
            }
        }
        for &(i, _) in &self.places[x] {
            for &y in self.orders[i].0 {
                let y = y as usize;
                let m = std::mem::take(&mut self.row[y]);
                if m != 0 && !self.taken[y] {
                    f(y, m);
                }
            }
        }
    }

    fn score(&mut self, x: usize) -> Score {
        let mut s = Score::default();
        self.margins(x, |_, m| s.add(m, 1));
        s
    }

    /// The score of `y`, which follows `x` in a chain, given that of `x`,
    /// just taken.  They differ only by the fields between the two in some
    /// order, which are usually few.
    fn next_score(&mut self, x: usize, mut score: Score, y: usize) -> Score {
        let pairs = self.places[x].iter().zip(&self.places[y]);
        let between: usize = pairs.map(|(a, b)| b.1 - a.1).sum();
        if between * self.places[y].len() > self.reach(y) {
            return self.score(y);
        }
        score.add(self.margin(x, y), -1);
        for (&(i, from), &(_, to)) in self.places[x].iter().zip(&self.places[y]) {
            for &z in &self.orders[i].0[from + 1..to] {
                let z = z as usize;
                if !self.taken[z] && std::mem::replace(&mut self.seen[z], y) != y {
                    score.add(self.margin(x, z), -1);
                    score.add(self.margin(y, z), 1);
                }
            }
        }
        score
    }
}

/// True if `t` is a barrier to fusion: a named or ref type, which is fused
/// with another type into a union instead of with its body.
fn is_barrier(t: &Type) -> bool {
    matches!(t, Type::Named(_) | Type::Ref(_))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(sctx: &Context, fields: &[(&str, Type)]) -> Type {
        sctx.must_lookup_type_record(
            fields
                .iter()
                .map(|(n, t)| Field::new(*n, t.clone()))
                .collect(),
        )
    }

    fn fused(types: &[Type]) -> String {
        // The fuser translates types from another context.
        let mut f = Fuser::new(&Context::new());
        for t in types {
            f.fuse(t).unwrap();
        }
        f.fused_type().unwrap().to_string()
    }

    #[test]
    fn same_type() {
        let sctx = Context::new();
        let t = rec(&sctx, &[("b", Type::INT64), ("a", Type::STRING)]);
        assert_eq!(fused(&[t.clone(), t]), "{b:int64,a:string}");
    }

    #[test]
    fn records() {
        let sctx = &Context::new();
        assert_eq!(
            fused(&[
                rec(sctx, &[("a", Type::INT64)]),
                rec(sctx, &[("a", Type::INT64), ("b", Type::STRING)])
            ]),
            "{a:int64,b:super(string|missing)}"
        );
        assert_eq!(
            fused(&[
                rec(sctx, &[("a", Type::INT64)]),
                rec(sctx, &[("a", Type::STRING)])
            ]),
            "{a:super(int64|string)}"
        );
        assert_eq!(
            fused(&[
                rec(sctx, &[("a", Type::INT64), ("b", Type::INT64)]),
                rec(sctx, &[("b", Type::INT64), ("a", Type::INT64)])
            ]),
            "super({a:int64,b:int64})"
        );
    }

    #[test]
    fn refs() {
        // As in Go (`super -c fuse` at e57d93de1, which defuses the fused
        // type), a ref type is a barrier to fusion, like a named type: it
        // isn't fused with its key type or with another ref type.
        let sctx = &Context::new();
        let x = [1; 16];
        let y = [2; 16];
        let rx = sctx.lookup_type_ref(&x, &Type::STRING);
        let ry = sctx.lookup_type_ref(&y, &Type::STRING);
        assert_eq!(
            fused(&[
                rec(sctx, &[("a", rx.clone())]),
                rec(sctx, &[("a", Type::STRING)]),
                rec(sctx, &[("a", ry)]),
            ]),
            "{a:super(ref(01010101-0101-0101-0101-010101010101,string)|\
             ref(02020202-0202-0202-0202-020202020202,string)|string)}"
        );
        // A record fused with a ref whose key is a record is fused with
        // the next record, not with the ref.
        let rb = sctx.lookup_type_ref(&x, &rec(sctx, &[("b", Type::INT64)]));
        assert_eq!(
            fused(&[
                rec(sctx, &[("a", rb)]),
                rec(sctx, &[("a", rec(sctx, &[("c", Type::STRING)]))]),
                rec(sctx, &[("a", rec(sctx, &[("d", Type::INT64)]))]),
            ]),
            "{a:super(ref(01010101-0101-0101-0101-010101010101,{b:int64})|\
             {c:super(string|missing),d:super(int64|missing)})}"
        );
        assert_eq!(
            fused(&[rx.clone(), rx]),
            "ref(01010101-0101-0101-0101-010101010101,string)"
        );
    }

    #[test]
    fn primitives_and_containers() {
        let sctx = Context::new();
        assert_eq!(fused(&[Type::INT64, Type::STRING]), "super(int64|string)");
        assert_eq!(
            fused(&[
                sctx.lookup_type_array(&Type::NONE),
                sctx.lookup_type_array(&Type::INT64)
            ]),
            "super([int64])"
        );
        assert_eq!(fused(&[Type::INT64]), "int64");
    }

    /// Go's rankByMargins, which scores every pair of fields.
    fn go_rank(margins: &[Vec<i32>], fields: Vec<Field>) -> Vec<Field> {
        let n = fields.len();
        let mut copeland = vec![0i64; n];
        let mut net = vec![0i64; n];
        let mut beaten = vec![0i64; n];
        for i in 0..n {
            for (j, &m) in margins[i].iter().enumerate() {
                if j == i {
                    continue;
                }
                if m > 0 {
                    copeland[i] += 1;
                } else if m < 0 {
                    copeland[i] -= 1;
                    beaten[i] += 1;
                }
                net[i] += i64::from(m);
            }
        }
        let mut taken = vec![false; n];
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let mut best: Option<usize> = None;
            let mut best_unbeaten = false;
            for i in 0..n {
                if taken[i] {
                    continue;
                }
                let unbeaten = beaten[i] == 0;
                let better = match best {
                    None => true,
                    Some(b) => {
                        (unbeaten && !best_unbeaten)
                            || (unbeaten == best_unbeaten
                                && (copeland[i] > copeland[b]
                                    || (copeland[i] == copeland[b]
                                        && (net[i] > net[b]
                                            || (net[i] == net[b]
                                                && fields[i].name < fields[b].name)))))
                    }
                };
                if better {
                    best = Some(i);
                    best_unbeaten = unbeaten;
                }
            }
            let b = best.unwrap();
            taken[b] = true;
            out.push(fields[b].clone());
            for (j, &m) in margins[b].iter().enumerate() {
                if taken[j] {
                    continue;
                }
                if m > 0 {
                    beaten[j] -= 1;
                    copeland[j] += 1;
                } else if m < 0 {
                    copeland[j] -= 1;
                }
                net[j] += i64::from(m);
            }
        }
        out
    }

    #[test]
    fn records_of_many_fields() {
        // Records whose field names are data, with a few in common.  The
        // margins of every pair of fields would take 40 GB.
        let sctx = &Context::new();
        let mut f = Fuser::new(sctx);
        for i in 0..4 {
            let own = (0..25_000).map(|k| format!("{i}_{k:05}"));
            let names = own.chain(["x".into(), "y".into()]);
            let fields = names.map(|n| Field::new(n, Type::INT64)).collect();
            f.fuse(&sctx.must_lookup_type_record(fields)).unwrap();
        }
        let Some(Type::Record(fields)) = f.super_type() else {
            panic!("not a record");
        };
        let names: Vec<&str> = fields.iter().map(|f| &f.name[..]).collect();
        assert_eq!(names.len(), 100_002);
        // Those that are first in their records are first.
        assert_eq!(
            names[..5],
            ["0_00000", "1_00000", "2_00000", "3_00000", "0_00001"]
        );
        assert_eq!(names[100_000..], ["x", "y"]);
    }

    #[test]
    fn sole_orders() {
        let sole = |n, orders: &[&[u32]]| {
            let votes = orders.iter().map(|o| (o.to_vec(), 1)).collect();
            sole_order(&votes, n)
        };
        assert_eq!(sole(3, &[&[2, 0, 1]]), Some(vec![2, 0, 1]));
        assert_eq!(sole(3, &[&[0, 1], &[1, 2], &[0, 2]]), Some(vec![0, 1, 2]));
        // Fields 1 and 2 could be in either order.
        assert_eq!(sole(3, &[&[0, 1], &[0, 2]]), None);
        // The orders disagree.
        assert_eq!(sole(3, &[&[0, 1, 2], &[0, 2, 1]]), None);
    }

    #[test]
    fn rank_is_as_in_go() {
        // A small generator (xorshift), so that failures repeat.
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as usize % n
        };
        let mut sole = 0;
        for case in 0..3000 {
            let n = 1 + random(if case % 100 == 0 { 400 } else { 12 });
            // Names in an order other than that of the fields.
            let fields: Vec<Field> = (0..n)
                .map(|i| Field::new(format!("{}", (i * 7919 + case) % 10007), Type::INT64))
                .collect();
            let mut votes: HashMap<Vec<u32>, i64> = HashMap::new();
            let mut margins = vec![vec![0i32; n]; n];
            let (swaps, keep) = (random(n + 1), 1 + random(4));
            for _ in 0..random(12) {
                // Some of the fields, in order but for some swaps.
                let mut order: Vec<u32> = (0..n as u32).filter(|_| random(4) < keep).collect();
                for _ in 0..swaps.min(order.len()) {
                    let (a, b) = (random(order.len()), random(order.len()));
                    order.swap(a, b);
                }
                for (i, &x) in order.iter().enumerate() {
                    for &y in &order[i + 1..] {
                        margins[x as usize][y as usize] += 1;
                        margins[y as usize][x as usize] -= 1;
                    }
                }
                *votes.entry(order).or_default() += 1;
            }
            let want = go_rank(&margins, fields.clone());
            sole += usize::from(sole_order(&votes, n).is_some());
            let by_score = rank_by_score(&votes, fields.clone());
            assert!(by_score == want, "case {case}: {votes:?}");
            assert!(rank(&votes, fields) == want, "case {case}: {votes:?}");
        }
        // Both ways of ranking were tested.
        assert!((100..2900).contains(&sole), "{sole}");
    }
}
