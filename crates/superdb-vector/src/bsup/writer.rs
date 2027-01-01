//! The BSUP writers of vectors (Go's `bsup/writer.go`): [`ColumnWriter`],
//! which encodes vectors into column frames, and [`RowWriter`], which
//! writes their values into row frames.

use std::io::Write;

use superdb::Fuser;
use superdb::bsup::{
    COLUMN_HEADER_SIZE, ColumnHeader, ROW_HEADER_SIZE, RowHeader, SUPER_FOOTER_SIZE,
    SUPER_FOOTER_TRAILER, SuperFooter, ZoneMaps, check_frame_size,
};

use super::encoder::DynamicEncoder;
use crate::types::{Context, Type, TypeDefsEncoder};
use crate::vbuild::DynamicBuilder;
use crate::{Any, Dynamic, pick};

/// Go's `DefaultFrameCap`: the number of values after which a frame ends.
pub const DEFAULT_FRAME_CAP: u64 = 20_000;

/// The most bytes of values, by [`Any::value_size`], in a column frame of more
/// than one value, and about the most in a row frame.  A frame of large values
/// ends at this size rather than at the frame cap, as readers refuse a frame
/// of over 2 GiB.
const FRAME_BYTES: usize = 256 << 20;

/// The most that values copied to be measured may come to, as a vector holds
/// no more than 4 GiB of strings.
const COPY_BYTES: usize = 3 << 30;

/// Go's `WriterOpts`.
#[derive(Clone, Copy, Debug)]
pub struct WriterOpts {
    /// The number of values after which a frame ends, checked after each
    /// vector pushed.
    pub frame_cap: u64,
    /// Writes row frames rather than column frames.
    pub rows: bool,
}

/// Go's `NewWriterWithOpts`: a column writer, or a row writer if
/// `opts.rows`.
pub fn new_writer<W: Write>(w: W, opts: WriterOpts) -> Writer<W> {
    if opts.rows {
        let mut r = RowWriter::new(w);
        r.frame_cap = opts.frame_cap;
        return Writer::Row(Box::new(r));
    }
    let mut c = ColumnWriter::new(w);
    c.frame_cap = opts.frame_cap;
    Writer::Column(Box::new(c))
}

/// A column or row writer (Go's `vio.PushCloser` from
/// `NewWriterWithOpts`).
pub enum Writer<W: Write> {
    /// A column writer.  (Both are boxed: they differ much in size.)
    Column(Box<ColumnWriter<W>>),
    /// A row writer.
    Row(Box<RowWriter<W>>),
}

impl<W: Write> Writer<W> {
    /// Go's `Push`.
    pub fn push(&mut self, vec: &Any) -> superdb::Result<()> {
        match self {
            Writer::Column(c) => c.push(vec),
            Writer::Row(r) => r.push(vec),
        }
    }

    /// Go's `Close`, which returns the underlying writer.
    pub fn close(self) -> superdb::Result<W> {
        match self {
            Writer::Column(c) => c.close(),
            Writer::Row(r) => r.close(),
        }
    }
}

/// Go's `ColumnWriter`: encodes the vectors pushed to it into column
/// frames of about the frame cap values, in one super frame.
pub struct ColumnWriter<W: Write> {
    writer: W,
    dynamic: DynamicBuilder,
    /// No less than the size of the values in `dynamic`.
    nbytes: usize,
    frame_bytes: usize,
    sctx: Context,
    fuser: TypeFuser,
    size: u64,
    /// The number of values after which a frame ends.
    pub frame_cap: u64,
    zone_maps: ZoneMaps,
}

impl<W: Write> ColumnWriter<W> {
    /// Go's `NewColumnWriter`.
    pub fn new(w: W) -> ColumnWriter<W> {
        ColumnWriter::with_cap(w, DEFAULT_FRAME_CAP)
    }

    /// Go's `NewColumnWriterWithCap`.
    pub fn with_cap(w: W, frame_cap: u64) -> ColumnWriter<W> {
        let sctx = Context::new();
        ColumnWriter {
            writer: w,
            dynamic: DynamicBuilder::new(),
            nbytes: 0,
            frame_bytes: FRAME_BYTES,
            fuser: TypeFuser::new(&sctx),
            zone_maps: ZoneMaps::new(&sctx),
            sctx,
            size: 0,
            frame_cap,
        }
    }

    /// Go's `Close`: writes the last frame and the super footer and
    /// returns the underlying writer.
    pub fn close(mut self) -> superdb::Result<W> {
        self.push_frame()?;
        let mut zone_maps = self.encode_zone_map_frame()?;
        let fused = self.fuser.type_bytes()?;
        if fused.is_empty() {
            // Zone maps are read with the fused type, which is too deep.
            zone_maps.clear();
        }
        write_footer(&mut self.writer, self.size, &fused, &zone_maps)?;
        Ok(self.writer)
    }

    /// Go's `WriteSuperFrame`: writes the whole super frame from `vec` in
    /// frames of at most the frame cap values, and returns its size.  It's
    /// called once, without [`push`](ColumnWriter::push).
    pub fn write_super_frame(&mut self, vec: &Any) -> superdb::Result<u64> {
        let n = u64::from(vec.len());
        if self.frame_cap == 0 || n <= self.frame_cap {
            self.push(vec)?;
        } else {
            let mut off = 0;
            while off < n {
                let end = (off + self.frame_cap).min(n);
                let index: Vec<u32> = (off as u32..end as u32).collect();
                self.push(&pick(vec, &index))?;
                // The last of them, if they were too large for one frame.
                self.push_frame()?;
                off = end;
            }
        }
        self.push_frame()?;
        Ok(self.size)
    }

    /// Go's `FusedType`: the fused type of the values written so far, in
    /// the writer's context, or `None` if none were.
    pub fn fused_type(&mut self) -> Option<Type> {
        self.fuser.fused_type()
    }

    /// Go's `Push`: appends the values of `vec` to the current frame, which
    /// is written if that brings it to the frame cap, or before a value that
    /// would make it too large (see [`FRAME_BYTES`]).
    pub fn push(&mut self, vec: &Any) -> superdb::Result<()> {
        if vec.is_empty() {
            return Ok(());
        }
        // Measuring values is slow if they're in no order, as a sort's are,
        // so it's done only if the frame may be large.
        let mut bound = vec.size_bound();
        if self.nbytes.saturating_add(bound) > self.frame_bytes {
            self.nbytes = self.dynamic.size();
            bound = vec.close_size_bound();
        }
        if self.nbytes.saturating_add(bound) <= self.frame_bytes {
            self.nbytes += bound;
            return self.write(vec);
        }
        // The bound may be far too high, as when one of the values is large.
        // Copied, the values are quick to measure.
        if self.nbytes <= self.frame_bytes / 2 && bound <= COPY_BYTES {
            self.dynamic.write(vec);
            self.nbytes = self.dynamic.size();
            if self.nbytes <= self.frame_bytes {
                return self.end_full_frame();
            }
            let vec = self.dynamic.build_dynamic().into();
            self.nbytes = 0;
            return self.push_measured(&vec);
        }
        self.push_measured(vec)
    }

    /// Appends the values of `vec`, ending the frame before a value that
    /// would make it too large.  `nbytes` must be exact.
    fn push_measured(&mut self, vec: &Any) -> superdb::Result<()> {
        for (vec, size) in vec.split_by_size(self.frame_bytes) {
            if self.nbytes + size > self.frame_bytes {
                self.push_frame()?;
            }
            self.nbytes += size;
            self.write(&vec)?;
        }
        Ok(())
    }

    fn write(&mut self, vec: &Any) -> superdb::Result<()> {
        self.dynamic.write(vec);
        self.end_full_frame()
    }

    /// Writes the current frame if it's at the frame cap.
    fn end_full_frame(&mut self) -> superdb::Result<()> {
        if u64::from(self.dynamic.len()) >= self.frame_cap {
            return self.push_frame();
        }
        Ok(())
    }

    /// Go's `pushFrame`: encodes the values pushed so far into a column
    /// frame and writes it.
    fn push_frame(&mut self) -> superdb::Result<()> {
        self.nbytes = 0;
        let vec = self.dynamic.build_dynamic();
        if vec.is_empty() {
            return Ok(());
        }
        self.write_encoded(encode_frame(&vec)?)
    }

    /// Writes a frame [`encode_frame`] encoded, which may have been on
    /// another thread, after the frames written so far, ending the frame
    /// of any values pushed first.  (Go's `pushFrame` after it encodes.)
    pub fn write_encoded(&mut self, frame: EncodedFrame) -> superdb::Result<()> {
        if !self.dynamic.is_empty() {
            self.push_frame()?;
        }
        self.writer.write_all(&frame.bytes)?;
        let zone_maps = &mut self.zone_maps;
        frame
            .encoder
            .stats(&mut |path, min, max| zone_maps.collect(path, min, max));
        self.zone_maps.end_frame(self.size);
        self.size += frame.bytes.len() as u64;
        if let Some(t) = &frame.fused {
            self.fuser.fuse(t)?;
        }
        Ok(())
    }

    /// Go's `encodeZoneMapFrame`: the zone maps section of the super
    /// footer, which is a column frame of the zone map records of the super
    /// frame's column frames, or nothing if there are no column frames.
    fn encode_zone_map_frame(&mut self) -> superdb::Result<Vec<u8>> {
        let zone_maps = std::mem::replace(&mut self.zone_maps, ZoneMaps::new(&self.sctx));
        let Some(vals) = zone_maps.build() else {
            return Ok(Vec::new());
        };
        // Like the vectors of a column frame, the zone maps go through a
        // DynamicBuilder, which puts the vectors of unions in the order of
        // their types as the encoder requires.
        let Some(vec) = crate::from_values(&self.sctx, &vals) else {
            return Ok(Vec::new());
        };
        let mut b = DynamicBuilder::new();
        b.write(&vec);
        let vec = b.build_dynamic();
        let mut out = Vec::new();
        // The frame is a single record vector, whose type is its fused
        // type.
        let fused = vec.values[0].typ();
        write_column_frame(&mut out, &vec, Some(&fused))?;
        Ok(out)
    }
}

/// Encodes the values of `vec` as the column frames that a [`ColumnWriter`]
/// writes for them when they come to the frame cap: one unless they're large
/// (see [`FRAME_BYTES`]).
pub fn encode_frames(vec: &Any) -> superdb::Result<Vec<EncodedFrame>> {
    let encode = |vec: &Any| {
        let mut b = DynamicBuilder::new();
        b.write(vec);
        encode_frame(&b.build_dynamic())
    };
    if vec.size_bound() <= FRAME_BYTES || vec.close_size_bound() <= FRAME_BYTES {
        return Ok(vec![encode(vec)?]);
    }
    let pieces = vec.split_by_size(FRAME_BYTES);
    pieces.iter().map(|(vec, _)| encode(vec)).collect()
}

/// A column frame encoded by [`encode_frame`], for
/// [`ColumnWriter::write_encoded`] to write.
pub struct EncodedFrame {
    bytes: Vec<u8>,
    /// The fused type of the frame's values, in a context of its own.
    fused: Option<Type>,
    encoder: DynamicEncoder,
}

/// Encodes the values of `vec` (as [`crate::vbuild::DynamicBuilder`]
/// builds them) as a column frame, for [`ColumnWriter::write_encoded`].
/// It needs no writer, so frames can be encoded on other threads and
/// written in order.
pub fn encode_frame(vec: &Dynamic) -> superdb::Result<EncodedFrame> {
    // The fused type of just the frame, which the writer fuses into the
    // super frame's.
    let fused = TypeFuser::new(&Context::new()).fuse_vecs_standalone(&vec.values)?;
    let mut bytes = Vec::new();
    let (encoder, _) = write_column_frame(&mut bytes, vec, fused.as_ref())?;
    Ok(EncodedFrame {
        bytes,
        fused,
        encoder,
    })
}

/// Go's `writeColumnFrame`: encodes `vec`, whose fused type is `fused`, as
/// a column frame and writes it to `w`.  It returns `vec`'s encoder and the
/// frame's header.
pub fn write_column_frame(
    w: &mut impl Write,
    vec: &Dynamic,
    fused: Option<&Type>,
) -> superdb::Result<(DynamicEncoder, ColumnHeader)> {
    let mut enc = DynamicEncoder::new(vec)?;
    let fused_id = match fused {
        Some(t) => enc.typedefs.lookup_fused_type(t)?,
        None => 0,
    };
    let (vtypes, locators, data_size) = enc.encode().map_err(|e| {
        superdb::Error::Message(format!("system error: could not encode BSUP vectors: {e}"))
    })?;
    let typedefs = enc.typedefs.bytes();
    let frame_size =
        (COLUMN_HEADER_SIZE + vtypes.len() + locators.len() + typedefs.len()) as u64 + data_size;
    check_frame_size(
        frame_size,
        &[
            vtypes.len() as u64,
            locators.len() as u64,
            typedefs.len() as u64,
        ],
    )?;
    let header = ColumnHeader {
        frame_size,
        fused_type: fused_id,
        vector_typedefs_size: vtypes.len() as u64,
        locators_size: locators.len() as u64,
        typedefs_size: typedefs.len() as u64,
    };
    let mut data = Vec::with_capacity(data_size as usize);
    enc.emit(&mut data);
    if data.len() as u64 != data_size {
        return Err(superdb::Error::Message(format!(
            "system error: BSUP data section is {} bytes but its segments were located in {data_size} bytes",
            data.len()
        )));
    }
    w.write_all(&header.serialize())?;
    w.write_all(&vtypes)?;
    w.write_all(&locators)?;
    w.write_all(&typedefs)?;
    w.write_all(&data)?;
    Ok((enc, header))
}

/// Go's `writeFooter`: writes the super footer of a super frame of `size`
/// bytes, if it has any frames, and returns its size.
fn write_footer(
    w: &mut impl Write,
    size: u64,
    fused: &[u8],
    zone_maps: &[u8],
) -> superdb::Result<u64> {
    if size == 0 {
        return Ok(0);
    }
    let footer_size =
        (SUPER_FOOTER_SIZE + fused.len() + zone_maps.len() + SUPER_FOOTER_TRAILER) as u64;
    let footer = SuperFooter {
        footer_size,
        fused_type_size: fused.len() as u64,
        zone_map_size: zone_maps.len() as u64,
        super_frame_size: size,
    };
    w.write_all(&footer.serialize())?;
    w.write_all(fused)?;
    w.write_all(zone_maps)?;
    w.write_all(&footer_size.to_le_bytes())?;
    Ok(footer_size)
}

/// Go's `RowWriter`: writes the values of the vectors pushed to it into
/// row frames of about the frame cap values, in one super frame.
pub struct RowWriter<W: Write> {
    writer: W,
    typedefs: TypeDefsEncoder,
    fuser: TypeFuser,
    superfuser: TypeFuser,
    size: u64,
    bytes: Vec<u8>,
    len: u64,
    /// The number of values after which a frame ends.
    pub frame_cap: u64,
    scratch: crate::scode::Builder,
}

impl<W: Write> RowWriter<W> {
    /// Go's `NewRowWriter`.
    pub fn new(w: W) -> RowWriter<W> {
        let sctx = Context::new();
        RowWriter {
            writer: w,
            typedefs: TypeDefsEncoder::new(),
            fuser: TypeFuser::new(&sctx),
            superfuser: TypeFuser::new(&sctx),
            size: 0,
            bytes: Vec::new(),
            len: 0,
            frame_cap: DEFAULT_FRAME_CAP,
            scratch: crate::scode::Builder::new(),
        }
    }

    /// Go's `Push`: appends the values of `vec` to the current frame, which
    /// is written if that brings it to the frame cap or if its values are
    /// large (see [`FRAME_BYTES`]).
    pub fn push(&mut self, vec: &Any) -> superdb::Result<()> {
        if vec.size_bound() <= FRAME_BYTES || vec.close_size_bound() <= FRAME_BYTES {
            return self.push_piece(vec);
        }
        for (vec, _) in vec.split_by_size(FRAME_BYTES) {
            self.push_piece(&vec)?;
        }
        Ok(())
    }

    fn push_piece(&mut self, vec: &Any) -> superdb::Result<()> {
        self.fuser.fuse_vec(vec)?;
        self.superfuser.fuse_vec(vec)?;
        // The type of each value, looked up when the first value of each
        // vector of a dynamic is written (as Go looks up each value's), or
        // once for the vector.
        let mut ids: Vec<Option<u32>> = match vec {
            Any::Dynamic(d) => vec![None; d.values.len()],
            _ => vec![None],
        };
        for slot in 0..vec.len() {
            let id = match vec {
                Any::Dynamic(d) => {
                    let tag = d.tags[slot as usize] as usize;
                    match ids[tag] {
                        Some(id) => id,
                        None => *ids[tag].insert(self.typedefs.lookup_type(&d.values[tag].typ())?),
                    }
                }
                _ if crate::type_at_is_dynamic(vec) => {
                    self.typedefs.lookup_type(&crate::type_at(vec, slot))?
                }
                _ => match ids[0] {
                    Some(id) => id,
                    None => *ids[0].insert(self.typedefs.lookup_type(&vec.typ())?),
                },
            };
            self.scratch.truncate();
            vec.serialize(&mut self.scratch, slot);
            let body = crate::scode::body(self.scratch.bytes());
            crate::scode::put_uvarint(&mut self.bytes, u64::from(id));
            crate::scode::put_uvarint(&mut self.bytes, body.len() as u64);
            self.bytes.extend_from_slice(body);
        }
        if superdb::labels_exist() {
            for t in crate::types_in_type_values(vec)? {
                self.typedefs.enter_labels(&t)?;
            }
        }
        self.len += u64::from(vec.len());
        if self.len >= self.frame_cap || self.bytes.len() >= FRAME_BYTES {
            return self.push_frame();
        }
        Ok(())
    }

    /// Go's `pushFrame`.
    fn push_frame(&mut self) -> superdb::Result<()> {
        if self.bytes.is_empty() {
            return Ok(());
        }
        let fused = self
            .fuser
            .fused_type()
            .expect("a frame with values has a fused type");
        let fused_id = self.typedefs.lookup_fused_type(&fused)?;
        let typedefs = self.typedefs.bytes();
        let header = RowHeader {
            frame_size: (ROW_HEADER_SIZE + typedefs.len() + self.bytes.len()) as u64,
            fused_type: fused_id,
            typedefs_size: typedefs.len() as u64,
            control: false,
        };
        check_frame_size(header.frame_size, &[header.typedefs_size])?;
        self.writer.write_all(&header.serialize())?;
        self.writer.write_all(&typedefs)?;
        self.writer.write_all(&self.bytes)?;
        self.size += header.frame_size;
        self.fuser.reset();
        self.bytes.clear();
        self.len = 0;
        self.typedefs.reset();
        Ok(())
    }

    /// Go's `Close`: writes the last frame and the super footer (with no
    /// zone maps) and returns the underlying writer.
    pub fn close(mut self) -> superdb::Result<W> {
        self.end_super_frame()?;
        Ok(self.writer)
    }

    /// Go's `EndSuperFrame`: writes the last frame and the super footer,
    /// and returns the size of the super frame, footer included.
    pub fn end_super_frame(&mut self) -> superdb::Result<u64> {
        self.push_frame()?;
        let n = write_footer(
            &mut self.writer,
            self.size,
            &self.superfuser.type_bytes()?,
            &[],
        )?;
        self.size += n;
        Ok(self.size)
    }
}

/// Go's `fuser`: fuses types into a type in the writer's context.
struct TypeFuser {
    sctx: Context,
    fuser: Fuser,
    /// Whether a type was too deep to fuse (only in a browser), which makes
    /// the fused type `any`.
    any: bool,
}

impl TypeFuser {
    fn new(sctx: &Context) -> TypeFuser {
        TypeFuser {
            sctx: sctx.clone(),
            fuser: Fuser::new(sctx),
            any: false,
        }
    }

    fn fuse(&mut self, typ: &Type) -> superdb::Result<()> {
        let res = self
            .sctx
            .translate_type(typ)
            .and_then(|t| self.fuser.fuse(&t));
        match res {
            Err(e) if superdb::fuse_too_deep(&e) => {
                self.any = true;
                Ok(())
            }
            res => res,
        }
    }

    fn fused_type(&mut self) -> Option<Type> {
        match self.any {
            true => Some(Type::ANY),
            false => self.fuser.fused_type(),
        }
    }

    fn fuse_vec(&mut self, vec: &Any) -> superdb::Result<()> {
        if vec.is_empty() {
            return Ok(());
        }
        match vec {
            Any::Dynamic(d) => {
                for v in &d.values {
                    self.fuse_vec(v)?;
                }
                Ok(())
            }
            _ if crate::type_at_is_dynamic(vec) => {
                // A dynamic under a wrapper: fuse the type of each value.
                for slot in 0..vec.len() {
                    self.fuse(&crate::type_at(vec, slot))?;
                }
                Ok(())
            }
            _ => self.fuse(&vec.typ()),
        }
    }

    /// Go's `fuseVecsStandalone`: the fused type of `vecs` alone.
    fn fuse_vecs_standalone(&self, vecs: &[Any]) -> superdb::Result<Option<Type>> {
        let mut f = Fuser::new(&self.sctx);
        for v in vecs {
            match self.sctx.translate_type(&v.typ()).and_then(|t| f.fuse(&t)) {
                Err(e) if superdb::fuse_too_deep(&e) => return Ok(Some(Type::ANY)),
                res => res?,
            }
        }
        Ok(f.fused_type())
    }

    /// Go's `typeBytes`: the fused type as a type value's body, or nothing.
    fn type_bytes(&mut self) -> superdb::Result<Vec<u8>> {
        match self.fuser.fused_type() {
            Some(t) if !self.any => Ok(superdb::encode_fused_type_value(&t)),
            _ => Ok(Vec::new()),
        }
    }

    fn reset(&mut self) {
        self.fuser = Fuser::new(&self.sctx);
        self.any = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::FrameLoader;
    use crate::projection::Projection;
    use std::sync::Arc;
    use superdb::bsup::{Frame, FrameIter, ReadAt, Seekable};

    /// Strings of `len` bytes, each different.
    fn strings(sctx: &Context, n: usize, len: usize) -> Any {
        let vals: Vec<superdb::Value> = (0..n)
            .map(|i| superdb::sup::parse_value(sctx, &format!("{{s:\"{i:0len$}\"}}")).unwrap())
            .collect();
        crate::from_values(sctx, &vals).unwrap()
    }

    /// The number of frames that a writer of `frame_bytes` writes for
    /// `vecs`, whose values must read back in order.
    fn count_frames(vecs: &[Any], frame_cap: u64, frame_bytes: usize) -> usize {
        let mut w = ColumnWriter::with_cap(Vec::new(), frame_cap);
        w.frame_bytes = frame_bytes;
        for vec in vecs {
            w.push(vec).unwrap();
        }
        let bytes: Arc<dyn ReadAt> = Arc::new(w.close().unwrap());
        let sctx = Context::new();
        let mut frames = Seekable::new(bytes);
        let mut n = 0;
        let mut got: Vec<String> = Vec::new();
        while let Some(f) = frames.next_frame().unwrap() {
            let Frame::Column(f) = f else {
                continue;
            };
            n += 1;
            let vec = FrameLoader::new(&sctx, f)
                .unwrap()
                .load(&Projection::all())
                .unwrap();
            got.extend((crate::to_values(&vec).unwrap().iter()).map(superdb::sup::format_value));
        }
        let want: Vec<String> = vecs
            .iter()
            .flat_map(|v| crate::to_values(v).unwrap())
            .map(|v| superdb::sup::format_value(&v))
            .collect();
        assert!(got == want, "values differ");
        n
    }

    #[test]
    fn large_values_end_frames() {
        let sctx = Context::new();
        let vecs: Vec<Any> = (0..8).map(|_| strings(&sctx, 10, 1000)).collect();
        // 80 values of about 1 KB.
        assert_eq!(count_frames(&vecs, 1000, 1 << 20), 1);
        assert_eq!(count_frames(&vecs, 20, 1 << 20), 4);
        let n = count_frames(&vecs, 1000, 20 << 10);
        assert!((4..=8).contains(&n), "{n} frames");
        // One vector that's too large for a frame is split.
        let n = count_frames(&[strings(&sctx, 80, 1000)], 1000, 20 << 10);
        assert!((4..=8).contains(&n), "{n} frames");
        // A value too large for a frame has one to itself.
        assert_eq!(count_frames(&[strings(&sctx, 3, 1000)], 1000, 100), 3);
    }

    #[test]
    fn repeated_large_values_end_frames() {
        // A constant's value is in memory once but may be written for each
        // slot, as when values that differ follow it.
        let sctx = Context::new();
        let one = strings(&sctx, 1, 1000);
        let vecs = [crate::Const::new(one, 80).into(), strings(&sctx, 10, 1000)];
        let n = count_frames(&vecs, 1000, 20 << 10);
        assert!((5..=8).contains(&n), "{n} frames");
    }

    #[test]
    fn views_of_large_vectors_dont_end_frames() {
        // As a filter that keeps few values gives.
        let sctx = Context::new();
        let vecs: Vec<Any> = (0..50)
            .map(|_| pick(&strings(&sctx, 100, 100), &[7]))
            .collect();
        assert_eq!(count_frames(&vecs, 1000, 20 << 10), 1);
    }

    #[test]
    fn one_large_value_doesnt_end_frames() {
        // The bound on the size of each view is over the limit, but not the
        // size of the values.
        let sctx = Context::new();
        let large = strings(&sctx, 1, 9000);
        let mut b = DynamicBuilder::new();
        b.write(&strings(&sctx, 50, 10));
        b.write(&large);
        let vec = b.build();
        let vecs: Vec<Any> = (0..20).map(|i| pick(&vec, &[i + 9, i, 40])).collect();
        assert_eq!(count_frames(&vecs, 1000, 20 << 10), 1);
        // Small vectors before it are still counted.
        let vecs = [strings(&sctx, 12, 1000), pick(&vec, &[50, 3]), large];
        assert_eq!(count_frames(&vecs, 1000, 20 << 10), 2);
    }

    #[test]
    fn mixed_types_split_in_order() {
        let sctx = Context::new();
        let vals: Vec<superdb::Value> = (0..60)
            .map(|i| match i % 3 {
                0 => format!("{{a:{i}}}"),
                1 => format!("\"{i:0500}\""),
                _ => format!("[{i},null]"),
            })
            .map(|s| superdb::sup::parse_value(&sctx, &s).unwrap())
            .collect();
        let vec = crate::from_values(&sctx, &vals).unwrap();
        assert!(count_frames(&[vec], 1000, 2 << 10) > 1);
    }

    #[test]
    fn frames_too_large_to_read_are_errors() {
        assert!(check_frame_size(1 << 31, &[100 << 20, 0]).is_ok());
        assert!(check_frame_size((1 << 31) + 1, &[]).is_err());
        assert!(check_frame_size(1 << 30, &[0, (100 << 20) + 1]).is_err());
    }
}
