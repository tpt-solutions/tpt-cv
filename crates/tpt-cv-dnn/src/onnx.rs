// SPDX-License-Identifier: MIT OR Apache-2.0

//! A clean-room, dependency-free decoder for the subset of the ONNX protobuf
//! wire format this runtime needs.
//!
//! We do not link against `protobuf` or `onnx` crates. The protobuf wire
//! format is decoded by hand (varint + length-delimited fields) and the
//! relevant `ModelProto`/`GraphProto`/`NodeProto`/`TensorProto`/`AttributeProto`
//! messages are reconstructed into plain structs. Only `raw_data` (little
//! endian) and `float_data` tensor payloads are materialized; weights are
//! almost always stored that way by exporters.

use crate::error::{DnnError, Result};
use crate::tensor::{DataType, Tensor};
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// A protobuf cursor over a byte slice.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    fn eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64> {
        let mut result: u64 = 0;
        let mut shift = 0u32;
        loop {
            let b = *self.buf.get(self.pos).ok_or(DnnError::UnexpectedEof)?;
            self.pos += 1;
            result |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
            if shift >= 64 {
                return Err(DnnError::InvalidModel("varint too long"));
            }
        }
        Ok(result)
    }

    fn read_tag(&mut self) -> Result<(u32, u32)> {
        let tag = self.read_varint()?;
        let field = (tag >> 3) as u32;
        let wire = (tag & 0x7) as u32;
        Ok((field, wire))
    }

    fn read_len_delimited(&mut self) -> Result<&'a [u8]> {
        let len = self.read_varint()? as usize;
        if len > self.buf.len() - self.pos {
            return Err(DnnError::UnexpectedEof);
        }
        let slice = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn read_fixed32(&mut self) -> Result<u32> {
        if self.pos + 4 > self.buf.len() {
            return Err(DnnError::UnexpectedEof);
        }
        let bytes = [
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ];
        self.pos += 4;
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_fixed64(&mut self) -> Result<u64> {
        if self.pos + 8 > self.buf.len() {
            return Err(DnnError::UnexpectedEof);
        }
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&self.buf[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(u64::from_le_bytes(bytes))
    }

    /// Read a field value according to its wire type, returning the raw bytes
    /// for length-delimited, the integer for varint/fixed.
    fn read_value(&mut self, wire: u32) -> Result<FieldValue<'a>> {
        match wire {
            0 => Ok(FieldValue::Varint(self.read_varint()?)),
            1 => Ok(FieldValue::Fixed64(self.read_fixed64()?)),
            2 => Ok(FieldValue::Bytes(self.read_len_delimited()?)),
            5 => Ok(FieldValue::Fixed32(self.read_fixed32()?)),
            _other => Err(DnnError::InvalidModel("unknown wire type")),
        }
    }

    /// Read a whole sub-message as a child reader.
    #[allow(dead_code)]
    fn read_message(&mut self) -> Result<Reader<'a>> {
        let bytes = self.read_len_delimited()?;
        Ok(Reader::new(bytes))
    }
}

enum FieldValue<'a> {
    Varint(u64),
    Fixed32(u32),
    #[allow(dead_code)]
    Fixed64(u64),
    Bytes(&'a [u8]),
}

fn utf8(bytes: &[u8]) -> Result<&str> {
    core::str::from_utf8(bytes).map_err(|_| DnnError::InvalidModel("utf8 string"))
}

/// A tensor dimension: a concrete size or a symbolic (dynamic) parameter.
#[derive(Debug, Clone, PartialEq)]
pub enum Dim {
    /// A statically known size.
    Fixed(usize),
    /// A symbolic/parameterized size (e.g. a batch dimension).
    Symbolic(String),
}

/// A parsed ONNX `AttributeProto`.
#[derive(Debug, Clone)]
pub struct Attribute {
    /// Attribute name.
    pub name: String,
    /// Integer value field.
    pub i: i64,
    /// Float value field.
    pub f: f32,
    /// String value field.
    pub s: String,
    /// Repeated integer values.
    pub ints: Vec<i64>,
    /// Repeated float values.
    pub floats: Vec<f32>,
    /// Nested tensor value, if present.
    pub tensor: Option<TensorProto>,
    /// Nested graph value (`g`/`graphs` attributes), used by control-flow
    /// operators (`If`/`Loop`/`Scan`).
    pub graph: Option<GraphProto>,
}

impl Attribute {
    fn empty(name: String) -> Self {
        Attribute {
            name,
            i: 0,
            f: 0.0,
            s: String::new(),
            ints: Vec::new(),
            floats: Vec::new(),
            tensor: None,
            graph: None,
        }
    }

    /// Read attribute helper `ints` as `usize` (for kernel params).
    pub fn ints_usize(&self) -> Vec<usize> {
        self.ints.iter().map(|v| *v as usize).collect()
    }

    /// Read attribute helper `floats` as an `f32` vec (for kernel params).
    pub fn floats_vec(&self) -> Vec<f32> {
        self.floats.clone()
    }
}

/// A parsed ONNX `TensorProto` (initializer or constant).
#[derive(Debug, Clone)]
pub struct TensorProto {
    /// Tensor name (value identifier).
    pub name: String,
    /// Tensor shape dimensions.
    pub dims: Vec<usize>,
    /// Element data type tag.
    pub data_type: DataType,
    /// Materialized `f32` data (`raw_data`/float_data payload).
    pub raw: Vec<f32>,
}

/// A parsed ONNX `ValueInfoProto` (graph input/output declaration).
#[derive(Debug, Clone)]
pub struct ValueInfo {
    /// Value identifier.
    pub name: String,
    /// Declared dimensions (may be fixed or symbolic).
    pub dims: Vec<Dim>,
}

/// A parsed ONNX `NodeProto`.
#[derive(Debug, Clone)]
pub struct NodeProto {
    /// Input value identifiers.
    pub input: Vec<String>,
    /// Output value identifiers.
    pub output: Vec<String>,
    /// Node name (often empty for exported graphs).
    pub name: String,
    /// Operator type name (e.g. `"Conv"`).
    pub op_type: String,
    /// Operator attributes.
    pub attribute: Vec<Attribute>,
    /// Operator domain (empty for the default ONNX domain).
    pub domain: String,
}

/// A parsed ONNX `GraphProto`.
#[derive(Debug, Clone)]
pub struct GraphProto {
    /// Graph name.
    pub name: String,
    /// Compute nodes in graph declaration order.
    pub nodes: Vec<NodeProto>,
    /// Graph input declarations.
    pub inputs: Vec<ValueInfo>,
    /// Graph output declarations.
    pub outputs: Vec<ValueInfo>,
    /// Constant initializers (weights/biases).
    pub initializers: Vec<TensorProto>,
}

/// A parsed ONNX `ModelProto`.
#[derive(Debug, Clone)]
pub struct ModelProto {
    /// ONNX IR (specification) version.
    pub ir_version: i64,
    /// Producer/tool name that exported the model.
    pub producer_name: String,
    /// The model's graph.
    pub graph: GraphProto,
    /// Imported opsets as `(domain, version)` pairs.
    pub opset_import: Vec<(String, i64)>,
}

fn parse_attribute(mut r: Reader<'_>) -> Result<Attribute> {
    let mut attr = Attribute::empty(String::new());
    while !r.eof() {
        let (field, wire) = r.read_tag()?;
        let value = r.read_value(wire)?;
        match (field, value) {
            (1, FieldValue::Bytes(b)) => attr.name = utf8(b)?.to_string(),
            // Scalar `i`/`f` may appear as either field 2 or field 3 depending
            // on the ONNX revision/exporter (some serialize `int` at field 3).
            (2, FieldValue::Varint(v)) | (3, FieldValue::Varint(v)) => attr.i = v as i64,
            (2, FieldValue::Fixed32(b)) | (3, FieldValue::Fixed32(b)) => attr.f = f32::from_bits(b),
            (4, FieldValue::Bytes(b)) => attr.s = utf8(b)?.to_string(),
            // `ints` is `repeated int64` (field 8): either repeated wire-0
            // varints or a single length-delimited packed blob.
            (8, FieldValue::Varint(v)) => attr.ints.push(v as i64),
            (8, FieldValue::Bytes(b)) => {
                let mut sub = Reader::new(b);
                while !sub.eof() {
                    attr.ints.push(sub.read_varint()? as i64);
                }
            }
            // `floats` is `repeated float` (field 7): either repeated wire-5
            // fixed32 or a single length-delimited packed blob.
            (7, FieldValue::Fixed32(b)) => attr.floats.push(f32::from_bits(b)),
            (7, FieldValue::Bytes(b)) => {
                let mut sub = Reader::new(b);
                while !sub.eof() {
                    attr.floats.push(f32::from_bits(sub.read_fixed32()?));
                }
            }
            (5, FieldValue::Bytes(b)) => {
                attr.tensor = Some(parse_tensor_proto(Reader::new(b))?);
            }
            // `g` (field 6, message) / `graphs` (field 11, repeated message):
            // nested sub-graphs for control-flow operators.
            (6, FieldValue::Bytes(b)) => {
                attr.graph = Some(parse_graph(Reader::new(b))?);
            }
            (11, FieldValue::Bytes(b)) => {
                attr.graph = Some(parse_graph(Reader::new(b))?);
            }
            _ => {}
        }
    }
    Ok(attr)
}

fn parse_tensor_proto(mut r: Reader<'_>) -> Result<TensorProto> {
    let mut name = String::new();
    let mut dims: Vec<usize> = Vec::new();
    let mut data_type = DataType::Float;
    let mut raw: Vec<f32> = Vec::new();
    // `raw_data` bytes are buffered and decoded once after the walk, because
    // the element width depends on `data_type` (field 2), which protobuf does
    // not guarantee comes before `raw_data` (field 9) on the wire.
    let mut raw_bytes: Vec<u8> = Vec::new();

    while !r.eof() {
        let (field, wire) = r.read_tag()?;
        let value = r.read_value(wire)?;
        match (field, value) {
            // `dims` is `repeated int64`; exporters may encode it as either
            // repeated wire-0 varints (non-packed) or a single length-delimited
            // packed blob.
            (1, FieldValue::Varint(v)) => dims.push(v as usize),
            (1, FieldValue::Bytes(b)) => {
                let mut sub = Reader::new(b);
                while !sub.eof() {
                    dims.push(sub.read_varint()? as usize);
                }
            }
            (2, FieldValue::Varint(v)) => data_type = DataType::from_onnx(v as i32)?,
            (7, FieldValue::Bytes(b)) => {
                // `int64_data` — not materialised (wire 0 in real files).
                let _ = b;
            }
            (4, FieldValue::Bytes(b)) => {
                // `float_data` (packed fixed32).
                let mut sub = Reader::new(b);
                while !sub.eof() {
                    let bits = sub.read_fixed32()?;
                    raw.push(f32::from_bits(bits));
                }
            }
            (5, FieldValue::Bytes(b)) => {
                // `int32_data` (packed fixed32).
                let mut sub = Reader::new(b);
                while !sub.eof() {
                    let bits = sub.read_fixed32()?;
                    raw.push(f32::from_bits(bits));
                }
            }
            // ONNX `TensorProto`: `name = 8`, `raw_data = 9`.
            (8, FieldValue::Bytes(b)) => name = utf8(b)?.to_string(),
            (9, FieldValue::Bytes(b)) => raw_bytes.extend_from_slice(b),
            _ => {}
        }
    }
    if !raw_bytes.is_empty() {
        decode_raw(&data_type, &raw_bytes, &mut raw)?;
    }

    Ok(TensorProto {
        name,
        dims,
        data_type,
        raw,
    })
}

/// Decode little-endian `raw_data` bytes into the runtime's `f32`
/// representation, honoring the declared element type. Quantized/integer
/// payloads are widened exactly; `Float16` is converted via manual
/// half-precision bit decoding (no external dependency).
fn decode_raw(dtype: &DataType, bytes: &[u8], out: &mut Vec<f32>) -> Result<()> {
    let le_u16 = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    let le_i32 = |b: &[u8]| i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    match dtype {
        DataType::Float => {
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        DataType::Double => {
            for c in bytes.chunks_exact(8) {
                out.push(
                    f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32,
                );
            }
        }
        DataType::Int8 => out.extend(bytes.iter().map(|&b| i8::from_le_bytes([b]) as f32)),
        DataType::Uint8 | DataType::Bool => {
            out.extend(bytes.iter().map(|&b| f32::from(b)));
        }
        DataType::Int16 => out.extend(
            bytes
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32),
        ),

        DataType::Int32 => out.extend(bytes.chunks_exact(4).map(|c| le_i32(c) as f32)),
        DataType::Int64 => out.extend(bytes.chunks_exact(8).map(|c| {
            let v = i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            v as f32
        })),
        DataType::Float16 => out.extend(bytes.chunks_exact(2).map(|c| half_to_f32(le_u16(c)))),
        // BFloat16 stays unmaterialized: widening loses the upper mantissa
        // bits silently, and no supported model needs it yet.
        DataType::BFloat16 => return Err(DnnError::Unsupported("tensor data type")),
    }
    Ok(())
}

/// IEEE 754 half-precision → single-precision conversion.
fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        // Subnormal half (or zero): renormalize.
        if frac == 0 {
            sign
        } else {
            let mut e = 0u32;
            let mut f = frac;
            while f & 0x0400 == 0 {
                f <<= 1;
                e += 1;
            }
            sign | ((127 - 15 - e + 1) << 23) | ((f & 0x03ff) << 13)
        }
    } else if exp == 0x1f {
        // Inf / NaN.
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn parse_value_info(mut r: Reader<'_>) -> Result<ValueInfo> {
    let mut name = String::new();
    let mut dims: Vec<Dim> = Vec::new();
    // TypeProto is field 2; inside it Tensor is field 1; inside Tensor,
    // elem_type=1, shape=2; inside TensorShapeProto dim=1 and each Dimension
    // is a message (dim_value=1 / dim_param=2).
    while !r.eof() {
        let (field, wire) = r.read_tag()?;
        let value = r.read_value(wire)?;
        match (field, value) {
            (1, FieldValue::Bytes(b)) => name = utf8(b)?.to_string(),
            (2, FieldValue::Bytes(b)) => {
                let mut type_proto = Reader::new(b);
                while !type_proto.eof() {
                    let (tf, tw) = type_proto.read_tag()?;
                    let tv = type_proto.read_value(tw)?;
                    if let (1, FieldValue::Bytes(tb)) = (tf, tv) {
                        // Tensor type message.
                        let mut tensor_type = Reader::new(tb);
                        while !tensor_type.eof() {
                            let (ttf, ttw) = tensor_type.read_tag()?;
                            let ttv = tensor_type.read_value(ttw)?;
                            if let (2, FieldValue::Bytes(sb)) = (ttf, ttv) {
                                // shape message.
                                let mut shape = Reader::new(sb);
                                while !shape.eof() {
                                    let (df, dw) = shape.read_tag()?;
                                    let dv = shape.read_value(dw)?;
                                    if let (1, FieldValue::Bytes(db)) = (df, dv) {
                                        let mut dim = Reader::new(db);
                                        let mut fixed: Option<usize> = None;
                                        let mut symbolic: Option<String> = None;
                                        while !dim.eof() {
                                            let (df2, dw2) = dim.read_tag()?;
                                            let dv2 = dim.read_value(dw2)?;
                                            match (df2, dv2) {
                                                (1, FieldValue::Varint(v)) => {
                                                    fixed = Some(v as usize)
                                                }
                                                (2, FieldValue::Bytes(p)) => {
                                                    symbolic = Some(utf8(p)?.to_string())
                                                }
                                                _ => {}
                                            }
                                        }
                                        match (fixed, symbolic) {
                                            (Some(v), _) => dims.push(Dim::Fixed(v)),
                                            (None, Some(s)) => dims.push(Dim::Symbolic(s)),
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(ValueInfo { name, dims })
}

fn parse_node(mut r: Reader<'_>) -> Result<NodeProto> {
    let mut node = NodeProto {
        input: Vec::new(),
        output: Vec::new(),
        name: String::new(),
        op_type: String::new(),
        attribute: Vec::new(),
        domain: String::new(),
    };
    while !r.eof() {
        let (field, wire) = r.read_tag()?;
        let value = r.read_value(wire)?;
        match (field, value) {
            (1, FieldValue::Bytes(b)) => node.input.push(utf8(b)?.to_string()),
            (2, FieldValue::Bytes(b)) => node.output.push(utf8(b)?.to_string()),
            (3, FieldValue::Bytes(b)) => node.name = utf8(b)?.to_string(),
            (4, FieldValue::Bytes(b)) => node.op_type = utf8(b)?.to_string(),
            (5, FieldValue::Bytes(b)) => node.attribute.push(parse_attribute(Reader::new(b))?),
            (6, FieldValue::Bytes(b)) => node.domain = utf8(b)?.to_string(),
            _ => {}
        }
    }
    Ok(node)
}

fn parse_graph(mut r: Reader<'_>) -> Result<GraphProto> {
    let mut graph = GraphProto {
        name: String::new(),
        nodes: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        initializers: Vec::new(),
    };
    while !r.eof() {
        let (field, wire) = r.read_tag()?;
        let value = r.read_value(wire)?;
        match (field, value) {
            // ONNX `GraphProto`: `node = 1`, `name = 2`.
            (1, FieldValue::Bytes(b)) => graph.nodes.push(parse_node(Reader::new(b))?),
            (2, FieldValue::Bytes(b)) => graph.name = utf8(b)?.to_string(),
            (5, FieldValue::Bytes(b)) => {
                graph.initializers.push(parse_tensor_proto(Reader::new(b))?)
            }
            (11, FieldValue::Bytes(b)) => graph.inputs.push(parse_value_info(Reader::new(b))?),
            (12, FieldValue::Bytes(b)) => graph.outputs.push(parse_value_info(Reader::new(b))?),
            _ => {}
        }
    }
    Ok(graph)
}

/// Decode a full ONNX `ModelProto` from raw bytes (e.g. a `.onnx` file read
/// into memory).
pub fn parse_model(bytes: &[u8]) -> Result<ModelProto> {
    let mut model = ModelProto {
        ir_version: 0,
        producer_name: String::new(),
        graph: GraphProto {
            name: String::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            initializers: Vec::new(),
        },
        opset_import: Vec::new(),
    };
    let mut r = Reader::new(bytes);
    while !r.eof() {
        let (field, wire) = r.read_tag()?;
        let value = r.read_value(wire)?;
        match (field, value) {
            (1, FieldValue::Varint(v)) => model.ir_version = v as i64,
            (2, FieldValue::Bytes(b)) => model.producer_name = utf8(b)?.to_string(),
            (7, FieldValue::Bytes(b)) => model.graph = parse_graph(Reader::new(b))?,
            (8, FieldValue::Bytes(b)) => {
                // OperatorSetIdProto: domain=1, version=2.
                let mut sub = Reader::new(b);
                let mut domain = String::new();
                let mut version = 0i64;
                while !sub.eof() {
                    let (sf, sw) = sub.read_tag()?;
                    let sv = sub.read_value(sw)?;
                    match (sf, sv) {
                        (1, FieldValue::Bytes(db)) => domain = utf8(db)?.to_string(),
                        (2, FieldValue::Varint(vv)) => version = vv as i64,
                        _ => {}
                    }
                }
                model.opset_import.push((domain, version));
            }
            _ => {}
        }
    }
    Ok(model)
}

/// Convert a parsed [`TensorProto`] into a runtime [`Tensor`].
pub fn tensor_from_proto(proto: &TensorProto) -> Result<Tensor> {
    Tensor::from_data(proto.data_type, &proto.dims, proto.raw.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_varint() {
        // 300 as varint: 0xAC 0x02
        let mut r = Reader::new(&[0xAC, 0x02]);
        assert_eq!(r.read_varint().unwrap(), 300);
    }

    #[test]
    fn parse_empty_model_ok() {
        // Minimal ModelProto: ir_version=7 (field 1 varint), graph name field 7.
        // Build a tiny graph message: name="g" (GraphProto.name = field 2) -> bytes: 0x12 0x01 0x67
        let graph = [0x12u8, 0x01, 0x67];
        // Model: field 1 (ir_version)=7 -> 0x08 0x07 ; field 7 (graph) len-delimited
        let mut bytes = alloc::vec![0x08u8, 0x07];
        bytes.push(0x3au8);
        bytes.push(graph.len() as u8);
        bytes.extend_from_slice(&graph);
        let model = parse_model(&bytes).unwrap();
        assert_eq!(model.ir_version, 7);
        assert_eq!(model.graph.name, "g");
    }

    // --- Raw protobuf byte-encoder helpers (test only) ---------------------
    // These build ONNX wire format by hand so the hand-written `Reader` is
    // exercised against bytes it would actually see from a `.onnx` file.

    fn varint(mut v: u64) -> alloc::vec::Vec<u8> {
        let mut out = alloc::vec::Vec::new();
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
        out
    }

    /// Length-delimited field: tag = (field<<3)|2, varint length, payload.
    fn ld(field: u32, payload: &[u8]) -> alloc::vec::Vec<u8> {
        let mut out = alloc::vec::Vec::new();
        out.push(((field << 3) | 2) as u8);
        out.extend_from_slice(&varint(payload.len() as u64));
        out.extend_from_slice(payload);
        out
    }

    /// A `ValueInfoProto` with a float tensor type and fixed dims.
    fn value_info(name: &str, dims: &[i64]) -> alloc::vec::Vec<u8> {
        // ValueInfoProto.type (field 2) = TypeProto
        //   TypeProto.tensor_type (field 1) = TypeProto.Tensor
        //     Tensor.elem_type (field 1, varint) = FLOAT
        //     Tensor.shape (field 2) = TensorShapeProto
        //       shape.dim (field 1) = Dimension { dim_value (field 1) }
        let mut tensor = alloc::vec::Vec::new();
        tensor.push(0x08u8); // Tensor.elem_type (field 1, varint)
        tensor.push(0x01u8); // FLOAT
        let mut shape_bytes = alloc::vec::Vec::new();
        for &d in dims {
            let mut dim = alloc::vec::Vec::new();
            dim.push(0x08u8); // Dimension.dim_value (field 1, varint)
            dim.extend_from_slice(&varint(d as u64));
            shape_bytes.extend_from_slice(&ld(1, &dim));
        }
        tensor.extend_from_slice(&ld(2, &shape_bytes)); // Tensor.shape
        let tensor_type = ld(1, &tensor); // TypeProto.tensor_type
        let mut vi = alloc::vec::Vec::new();
        vi.extend_from_slice(&ld(1, name.as_bytes())); // name
        vi.extend_from_slice(&ld(2, &tensor_type)); // type
        vi
    }

    /// A `TensorProto` initializer carrying `raw_data` floats.
    fn tensor_proto(name: &str, dims: &[i64], data: &[f32]) -> alloc::vec::Vec<u8> {
        let mut t = alloc::vec::Vec::new();
        for &d in dims {
            let mut dim = alloc::vec::Vec::new();
            dim.extend_from_slice(&varint(d as u64));
            t.extend_from_slice(&ld(1, &dim)); // dims (field 1, packed varints)
        }
        t.push(0x10u8); // data_type (field 2, varint) = FLOAT
        t.push(0x01u8);
        let mut raw = alloc::vec::Vec::new();
        for &x in data {
            raw.extend_from_slice(&x.to_le_bytes());
        }
        t.extend_from_slice(&ld(9, &raw)); // raw_data (TensorProto.raw_data = field 9)
        t.extend_from_slice(&ld(8, name.as_bytes())); // name (TensorProto.name = field 8)
        t
    }

    /// A `Conv` `NodeProto` with a `kernel_shape` ints attribute.
    fn conv_node() -> alloc::vec::Vec<u8> {
        let mut n = alloc::vec::Vec::new();
        n.extend_from_slice(&ld(1, b"data")); // input
        n.extend_from_slice(&ld(1, b"weight")); // input
        n.extend_from_slice(&ld(2, b"conv_out")); // output
        n.extend_from_slice(&ld(3, b"conv0")); // name
        n.extend_from_slice(&ld(4, b"Conv")); // op_type
        let mut attr = alloc::vec::Vec::new();
        attr.extend_from_slice(&ld(1, b"kernel_shape")); // attr name
        for &v in &[3i64, 3] {
            attr.push(0x40u8); // Attribute.ints (field 8, repeated varint)
            attr.extend_from_slice(&varint(v as u64));
        }
        n.extend_from_slice(&ld(5, &attr)); // attribute
        n
    }

    #[test]
    fn parse_full_model_from_raw_bytes() {
        let weights: [f32; 9] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];

        // GraphProto
        let mut g = alloc::vec::Vec::new();
        g.extend_from_slice(&ld(2, b"g")); // name (GraphProto.name = field 2)
        g.extend_from_slice(&ld(1, &conv_node())); // node (GraphProto.node = field 1)
        g.extend_from_slice(&ld(5, &tensor_proto("weight", &[1, 1, 3, 3], &weights))); // init
        g.extend_from_slice(&ld(11, &value_info("data", &[1, 3, 224, 224]))); // input
        g.extend_from_slice(&ld(12, &value_info("conv_out", &[1, 1, 222, 222]))); // output

        // ModelProto
        let mut bytes = alloc::vec::Vec::new();
        bytes.push(0x08u8); // ir_version (field 1, varint)
        bytes.push(0x08u8); // = 8
        bytes.extend_from_slice(&ld(2, b"tpt")); // producer_name
        let mut opset = alloc::vec::Vec::new();
        opset.extend_from_slice(&ld(1, b"")); // domain (empty -> "")
        opset.push(0x10u8); // version (field 2, varint)
        opset.push(0x0du8); // = 13
        bytes.extend_from_slice(&ld(8, &opset)); // opset_import
        bytes.extend_from_slice(&ld(7, &g)); // graph

        let model = parse_model(&bytes).unwrap();
        assert_eq!(model.ir_version, 8);
        assert_eq!(model.producer_name, "tpt");
        assert_eq!(model.opset_import, alloc::vec![("".to_string(), 13)]);
        assert_eq!(model.graph.name, "g");

        assert_eq!(model.graph.nodes.len(), 1);
        let node = &model.graph.nodes[0];
        assert_eq!(node.op_type, "Conv");
        assert_eq!(node.name, "conv0");
        assert_eq!(
            node.input,
            alloc::vec!["data".to_string(), "weight".to_string()]
        );
        assert_eq!(node.output, alloc::vec!["conv_out".to_string()]);
        assert_eq!(node.attribute.len(), 1);
        assert_eq!(node.attribute[0].name, "kernel_shape");
        assert_eq!(node.attribute[0].ints, alloc::vec![3, 3]);

        assert_eq!(model.graph.inputs.len(), 1);
        assert_eq!(model.graph.inputs[0].name, "data");
        assert_eq!(
            model.graph.inputs[0].dims,
            alloc::vec![
                Dim::Fixed(1),
                Dim::Fixed(3),
                Dim::Fixed(224),
                Dim::Fixed(224)
            ]
        );

        assert_eq!(model.graph.outputs.len(), 1);
        assert_eq!(model.graph.outputs[0].name, "conv_out");
        assert_eq!(
            model.graph.outputs[0].dims,
            alloc::vec![
                Dim::Fixed(1),
                Dim::Fixed(1),
                Dim::Fixed(222),
                Dim::Fixed(222)
            ]
        );

        assert_eq!(model.graph.initializers.len(), 1);
        let w = &model.graph.initializers[0];
        assert_eq!(w.name, "weight");
        assert_eq!(w.dims, alloc::vec![1, 1, 3, 3]);
        assert_eq!(w.raw, weights.to_vec());

        // Round-trip through the tensor bridge.
        let tensor = tensor_from_proto(w).unwrap();
        assert_eq!(tensor.shape(), &[1, 1, 3, 3]);
        assert_eq!(tensor.data(), &weights.to_vec());
    }

    #[test]
    fn parse_garbage_does_not_panic() {
        // Malformed / adversarial bytes must surface as an Err, never panic or UB.
        for len in 0..64usize {
            let bytes: alloc::vec::Vec<u8> = (0..len).map(|i| (i * 37) as u8).collect();
            let _ = parse_model(&bytes);
        }
        // A truncated length-delimited payload should error, not panic.
        let truncated = alloc::vec![0x3au8, 0xff, 0x00, 0x01];
        let _ = parse_model(&truncated);
    }
}
