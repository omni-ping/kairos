//! Finds external tensor data in serialized ONNX without decoding the model.
//!
//! This walks the protobuf wire format through every message that can hold a tensor.
//! Anything a conforming parser could read differently is rejected as malformed, so a
//! model cannot hide a reference from the scan that ONNX Runtime would then follow.
use super::{PortError, bundle::invalid};
use std::collections::BTreeSet;

/// The nesting limit of the protobuf parser in ONNX Runtime.
const MAX_DEPTH: usize = 100;

/// The ONNX messages on a path from the model to a tensor.
#[derive(Clone, Copy, PartialEq)]
enum Message {
    Model,
    Training,
    Function,
    Graph,
    Node,
    Attribute,
    SparseTensor,
    Tensor,
}
impl Message {
    /// The message type of `field` when it can lead to a tensor. Numbers are from onnx.proto.
    fn child(self, field: u64) -> Option<Self> {
        Some(match (self, field) {
            (Self::Model, 7) | (Self::Training, 1 | 2) | (Self::Attribute, 6 | 11) => Self::Graph,
            (Self::Model, 20) => Self::Training,
            (Self::Model, 25) => Self::Function,
            (Self::Graph, 1) | (Self::Function, 7) => Self::Node,
            (Self::Node, 5) | (Self::Function, 11) => Self::Attribute,
            (Self::Graph, 15) | (Self::Attribute, 22 | 23) => Self::SparseTensor,
            (Self::Graph, 5) | (Self::Attribute, 5 | 10) | (Self::SparseTensor, 1 | 2) => {
                Self::Tensor
            }
            _ => return None,
        })
    }
    /// Where a `Frame` keeps the tensor in `field`, when that field is singular. An
    /// attribute uses the first two slots for its singular sparse tensor.
    fn slot(self, field: u64) -> Option<usize> {
        match (self, field) {
            (Self::SparseTensor, 1) => Some(0),
            (Self::SparseTensor, 2) => Some(1),
            (Self::Attribute, 5) => Some(2),
            _ => None,
        }
    }
}

enum Value<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed,
}

fn take<'a>(rest: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (head, tail) = rest.split_at_checked(n)?;
    *rest = tail;
    Some(head)
}
fn varint(rest: &mut &[u8]) -> Option<u64> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let byte = *take(rest, 1)?.first()?;
        // The tenth byte holds only the top bit of a 64-bit value.
        if shift == 63 && byte > 1 {
            return None;
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return Some(value);
        }
    }
    None
}
fn field<'a>(rest: &mut &'a [u8]) -> Option<(u64, Value<'a>)> {
    // Parsers truncate wider tags to 32 bits, which would alias another field.
    let tag = varint(rest)?;
    if tag > u64::from(u32::MAX) || tag >> 3 == 0 {
        return None;
    }
    let value = match tag & 7 {
        0 => Value::Varint(varint(rest)?),
        1 => take(rest, 8).map(|_| Value::Fixed)?,
        2 => {
            let len = usize::try_from(varint(rest)?).ok()?;
            Value::Bytes(take(rest, len)?)
        }
        5 => take(rest, 4).map(|_| Value::Fixed)?,
        // ONNX has no groups, and 6 and 7 are not wire types.
        _ => return None,
    };
    Some((tag >> 3, value))
}

/// What the tensors of a model say about data stored outside it.
#[derive(Debug, Default, PartialEq)]
pub(super) struct ExternalData<'a> {
    /// Whether any tensor has an external marker, even one without a usable location.
    pub(super) marked: bool,
    /// The files that hold tensors, relative to the model. A tensor that is stored
    /// externally but names no file has an empty location.
    pub(super) locations: BTreeSet<&'a str>,
}

/// The longest accepted external data location. Real ones are short file names.
pub(super) const MAX_LOCATION_BYTES: usize = 1024;

fn malformed() -> PortError {
    invalid("malformed ONNX model")
}

/// What one tensor says about where its data is.
#[derive(Clone, Copy, Default)]
struct TensorState<'a> {
    stored_outside: bool,
    location: Option<&'a str>,
}
impl<'a> TensorState<'a> {
    /// Add what a later occurrence of the same tensor says.
    fn merge(&mut self, later: Self) {
        self.stored_outside |= later.stored_outside;
        self.location = later.location.or(self.location);
    }
    fn finish(self, external: &mut ExternalData<'a>) {
        if self.stored_outside {
            external.locations.insert(self.location.unwrap_or_default());
        }
    }
}

/// An open message and its unread bytes.
struct Frame<'a> {
    message: Message,
    rest: &'a [u8],
    /// Whether this message continues earlier occurrences of the same singular field.
    singular: bool,
    /// The tensors in singular fields, by `Message::slot`. Parsers merge every occurrence
    /// of a singular field, so these are complete only when the message ends.
    tensors: [TensorState<'a>; 3],
}
impl<'a> Frame<'a> {
    fn new(message: Message, rest: &'a [u8], singular: bool) -> Self {
        Self {
            message,
            rest,
            singular,
            tensors: Default::default(),
        }
    }
}

/// Find the external data of `model`. Fails on malformed protobuf, on a model without a
/// graph and on a location over `MAX_LOCATION_BYTES`.
pub(super) fn external_data(model: &[u8]) -> Result<ExternalData<'_>, PortError> {
    let mut graph = false;
    let mut external = ExternalData::default();
    // Memory for open messages is bounded by depth.
    let mut open = vec![Frame::new(Message::Model, model, false)];
    loop {
        let depth = open.len();
        let Some(frame) = open.last_mut() else { break };
        if frame.rest.is_empty() {
            let Some(done) = open.pop() else { break };
            match open.last_mut().filter(|_| done.singular) {
                Some(parent) => {
                    for (tensor, later) in parent.tensors.iter_mut().zip(done.tensors) {
                        tensor.merge(later);
                    }
                }
                None => {
                    for tensor in done.tensors {
                        tensor.finish(&mut external);
                    }
                }
            }
            continue;
        }
        let message = frame.message;
        let (number, value) = field(&mut frame.rest).ok_or_else(malformed)?;
        if let Some(child) = message.child(number) {
            let Value::Bytes(body) = value else {
                return Err(malformed());
            };
            if depth > MAX_DEPTH {
                return Err(malformed());
            }
            graph |= message == Message::Model && child == Message::Graph;
            if child == Message::Tensor {
                let state = tensor(body, &mut external)?;
                match message.slot(number) {
                    Some(slot) => frame.tensors[slot].merge(state),
                    None => state.finish(&mut external),
                }
            } else {
                let singular = (message, number) == (Message::Attribute, 22);
                open.push(Frame::new(child, body, singular));
            }
        }
    }
    if graph {
        Ok(external)
    } else {
        Err(malformed())
    }
}
/// Read one occurrence of a tensor.
fn tensor<'a>(
    mut rest: &'a [u8],
    external: &mut ExternalData<'a>,
) -> Result<TensorState<'a>, PortError> {
    let mut state = TensorState::default();
    while !rest.is_empty() {
        match field(&mut rest).ok_or_else(malformed)? {
            // Each external_data entry describes where the data is.
            (13, Value::Bytes(body)) => {
                external.marked = true;
                if let ("location", location) = entry(body).ok_or_else(malformed)? {
                    // Checked while still borrowed from the model, before any copy.
                    if location.len() > MAX_LOCATION_BYTES {
                        return Err(PortError::InvalidInput(format!(
                            "external weights location exceeds {MAX_LOCATION_BYTES} bytes"
                        )));
                    }
                    state.location = Some(location);
                }
            }
            // data_location 0 is inline.
            (14, Value::Varint(value)) => state.stored_outside |= value != 0,
            (13 | 14, _) => return Err(malformed()),
            _ => {}
        }
    }
    external.marked |= state.stored_outside;
    Ok(state)
}
/// The key and value of a StringStringEntryProto.
fn entry(mut rest: &[u8]) -> Option<(&str, &str)> {
    let (mut key, mut value) = ("", "");
    while !rest.is_empty() {
        match field(&mut rest)? {
            (1, Value::Bytes(s)) => key = std::str::from_utf8(s).ok()?,
            (2, Value::Bytes(s)) => value = std::str::from_utf8(s).ok()?,
            (1 | 2, _) => return None,
            _ => {}
        }
    }
    Some((key, value))
}

/// A minimal protobuf encoder for hand-built models.
#[cfg(test)]
pub(super) mod encode {
    fn varint(mut v: u64) -> Vec<u8> {
        let mut out = vec![];
        while v >= 0x80 {
            out.push(u8::try_from(v & 0x7f).unwrap() | 0x80);
            v >>= 7;
        }
        out.push(u8::try_from(v).unwrap());
        out
    }
    pub fn int(field: u64, v: u64) -> Vec<u8> {
        [varint(field << 3), varint(v)].concat()
    }
    pub fn bytes(field: u64, body: &[u8]) -> Vec<u8> {
        let len = u64::try_from(body.len()).unwrap();
        [varint(field << 3 | 2), varint(len), body.to_vec()].concat()
    }
    /// A model that outputs `y`, a copy of the one-float initializer `w`.
    pub fn identity_model(w: &[u8]) -> Vec<u8> {
        let shape = bytes(1, &int(1, 1));
        let tensor = [int(1, 1), bytes(2, &shape)].concat();
        let output = [bytes(1, b"y"), bytes(2, &bytes(1, &tensor))].concat();
        let node = [bytes(1, b"w"), bytes(2, b"y"), bytes(4, b"Identity")].concat();
        let w = [int(1, 1), int(2, 1), bytes(8, b"w"), w.to_vec()].concat();
        let graph = [
            bytes(1, &node),
            bytes(2, b"g"),
            bytes(5, &w),
            bytes(12, &output),
        ]
        .concat();
        let opset = [bytes(1, b""), int(2, 13)].concat();
        [int(1, 8), bytes(7, &graph), bytes(8, &opset)].concat()
    }
    pub fn inline(value: f32) -> Vec<u8> {
        bytes(9, &value.to_le_bytes())
    }
    pub fn external(location: &str) -> Vec<u8> {
        let entry = [bytes(1, b"location"), bytes(2, location.as_bytes())].concat();
        [bytes(13, &entry), int(14, 1)].concat()
    }
}

#[cfg(test)]
mod tests {
    use super::{encode::*, *};

    fn has_external_data(model: &[u8]) -> Result<bool, PortError> {
        external_data(model).map(|external| external.marked)
    }

    #[test]
    fn locations_name_every_file_that_holds_a_tensor() {
        let pair = |key: &str, value: &str| {
            bytes(
                13,
                &[bytes(1, key.as_bytes()), bytes(2, value.as_bytes())].concat(),
            )
        };
        let locations = |tensors: &[Vec<u8>]| {
            let graph: Vec<u8> = tensors.iter().flat_map(|t| bytes(5, t)).collect();
            let model = bytes(7, &graph);
            let found = external_data(&model).unwrap().locations;
            found.into_iter().map(str::to_owned).collect::<Vec<_>>()
        };
        let offset = [pair("offset", "4"), external("b")].concat();
        assert_eq!(
            locations(&[external("b"), inline(1.), external("a"), offset]),
            ["a", "b"]
        );
        // The data of an inline tensor is in the model, whatever else it says.
        assert!(locations(&[pair("location", "stale")]).is_empty());
        for unnamed in [int(14, 1), [pair("offset", "4"), int(14, 1)].concat()] {
            assert_eq!(locations(&[unnamed]), [""]);
        }
        for bad in [bytes(1, &[0xff]), bytes(2, &[0xff]), int(1, 1), vec![0x0a]] {
            let model = bytes(7, &bytes(5, &bytes(13, &bad)));
            assert!(external_data(&model).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn finds_external_data_wherever_a_tensor_can_be() {
        let nest = |path: &[u64], tensor: &[u8]| {
            let body = path
                .iter()
                .rev()
                .fold(tensor.to_vec(), |b, &f| bytes(f, &b));
            // Every model needs a graph, including one that hides data elsewhere.
            [bytes(7, b""), body].concat()
        };
        let paths: [&[u64]; 14] = [
            &[7, 5],                // graph.initializer
            &[7, 15, 1],            // graph.sparse_initializer.values
            &[7, 15, 2],            // graph.sparse_initializer.indices
            &[7, 1, 5, 5],          // node.attribute.t
            &[7, 1, 5, 10],         // node.attribute.tensors
            &[7, 1, 5, 22, 1],      // node.attribute.sparse_tensor.values
            &[7, 1, 5, 23, 2],      // node.attribute.sparse_tensors.indices
            &[7, 1, 5, 6, 5],       // node.attribute.g.initializer
            &[7, 1, 5, 11, 5],      // node.attribute.graphs.initializer
            &[7, 1, 5, 6, 1, 5, 5], // a node of a subgraph
            &[25, 7, 5, 5],         // functions.node.attribute.t
            &[25, 11, 5],           // functions.attribute_proto.t
            &[20, 1, 5],            // training_info.initialization.initializer
            &[20, 2, 5],            // training_info.algorithm.initializer
        ];
        for path in paths {
            for tensor in [
                external("w.bin"),
                int(14, 1),
                int(14, 2),
                bytes(13, b""),
                // A later inline marker does not undo an earlier external one.
                [int(14, 1), int(14, 0)].concat(),
            ] {
                assert_eq!(
                    has_external_data(&nest(path, &tensor)),
                    Ok(true),
                    "{path:?}"
                );
            }
            let tensor = [inline(1.), int(14, 0)].concat();
            assert_eq!(
                has_external_data(&nest(path, &tensor)),
                Ok(false),
                "{path:?}"
            );
        }
        // Fields 13 and 14 mean something else outside a tensor, as do its raw bytes.
        let decoys = [bytes(7, &bytes(13, b"value_info")), bytes(14, b"metadata")].concat();
        assert_eq!(has_external_data(&decoys), Ok(false));
        let raw = nest(&[7, 5], &bytes(9, &external("w.bin")));
        assert_eq!(has_external_data(&raw), Ok(false));
    }

    #[test]
    fn split_tensors_cannot_hide_a_location() {
        let entry = [bytes(1, b"location"), bytes(2, b"w.bin")].concat();
        let (location, marker) = (bytes(13, &entry), int(14, 1));
        let attribute = |body: &[u8]| bytes(7, &bytes(1, &bytes(5, body)));
        let locations = |model: &[u8]| {
            let external = external_data(model).unwrap();
            assert!(external.marked);
            external.locations.into_iter().collect::<Vec<_>>().join("|")
        };
        for [a, b] in [[&location, &marker], [&marker, &location]] {
            let split = |field| [bytes(field, a), bytes(field, b)].concat();
            // Other fields between the two occurrences do not end the tensor.
            let apart = [bytes(5, a), bytes(1, b"name"), bytes(10, b""), bytes(5, b)].concat();
            let mut merged = vec![attribute(&split(5)), attribute(&apart)];
            for part in [1, 2] {
                // A sparse tensor of a graph, or in either kind of attribute field.
                merged.push(bytes(7, &bytes(15, &split(part))));
                merged.push(attribute(&bytes(22, &split(part))));
                merged.push(attribute(&bytes(23, &split(part))));
                // The attribute's own sparse tensor is singular, so it can be split too.
                let sparse = [a, b].map(|half| bytes(22, &bytes(part, half)));
                merged.push(attribute(&sparse.concat()));
            }
            for model in merged {
                assert_eq!(locations(&model), "w.bin", "{model:?}");
            }

            // Repeated fields and different fields hold different tensors, so the marked
            // one still names no file.
            let sparse = [a, b].map(|half| bytes(23, &bytes(1, half)));
            for model in [
                bytes(7, &split(5)),
                attribute(&split(10)),
                attribute(&sparse.concat()),
                attribute(&bytes(22, &[bytes(1, a), bytes(2, b)].concat())),
                attribute(&[bytes(5, a), bytes(22, &bytes(1, b))].concat()),
                bytes(
                    7,
                    &bytes(1, &[a, b].map(|t| bytes(5, &bytes(5, t))).concat()),
                ),
            ] {
                assert_eq!(locations(&model), "", "{model:?}");
            }
        }
        // The last location wins, as it does within one occurrence.
        let split = [bytes(5, &external("stale")), bytes(5, &location)].concat();
        assert_eq!(locations(&attribute(&split)), "w.bin");
    }

    #[test]
    fn long_locations_are_rejected() {
        let longest = "w".repeat(MAX_LOCATION_BYTES);
        let model = identity_model(&external(&longest));
        let found = external_data(&model).unwrap().locations;
        assert_eq!(found.into_iter().collect::<Vec<_>>(), [longest.as_str()]);
        for len in [MAX_LOCATION_BYTES + 1, 4 * 1024 * 1024] {
            let long = external(&"w".repeat(len));
            // An inline tensor or a later short location does not excuse a long one.
            let inline = [&long[..], &int(14, 0)].concat();
            let replaced = [&long[..], &external("w.bin")].concat();
            for tensor in [&long, &inline, &replaced] {
                assert_eq!(
                    external_data(&identity_model(tensor)),
                    Err(invalid("external weights location exceeds 1024 bytes"))
                );
            }
        }
    }

    #[test]
    fn malformed_models_are_rejected() {
        let model = identity_model(&inline(1.));
        assert_eq!(has_external_data(&model), Ok(false));
        assert_eq!(has_external_data(&identity_model(&external("w"))), Ok(true));
        // Top-level fields end at 2 (ir_version) and before the opset, so any other cut
        // truncates one, and a cut at 2 or earlier has no graph.
        let opset = model.len() - 6;
        assert_eq!(model[opset], 8 << 3 | 2);
        for cut in (0..model.len()).filter(|&cut| cut != opset) {
            assert!(has_external_data(&model[..cut]).is_err(), "cut at {cut}");
        }
        let with = |tail: &[u8]| has_external_data(&[&model, tail].concat());
        for (tail, why) in [
            (&[0x00, 0x00][..], "field number 0"),
            (&[0x0b, 0x0c], "group"),
            (&[0x0e], "reserved wire type"),
            (&[0x3a, 0x05, 0x00], "length past the end"),
            (&[0x38, 0x00], "graph that is not a message"),
            (
                &[0x3a, 0x04, 0x2a, 0x02, 0x72, 0x00],
                "data_location as bytes",
            ),
            (
                &[0x3a, 0x04, 0x2a, 0x02, 0x68, 0x00],
                "external_data as varint",
            ),
            // Truncated to 32 bits, this tag would be a graph.
            (&[0xba, 0x80, 0x80, 0x80, 0x10, 0x00], "tag over 32 bits"),
            (
                &[
                    0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02,
                ],
                "varint over 64 bits",
            ),
            (
                &[
                    0x08, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00,
                ],
                "long varint",
            ),
        ] {
            assert!(with(tail).is_err(), "{why}");
        }
        // Negative int64 values fill all ten bytes, and unknown fixed fields are skipped.
        assert_eq!(with(&int(5, u64::MAX)), Ok(false));
        assert_eq!(
            with(&[0x81, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0x85, 0x02, 0, 0, 0, 0]),
            Ok(false)
        );

        let nested = |levels: usize| {
            let graph = (0..levels).fold(vec![], |g, _| bytes(1, &bytes(5, &bytes(6, &g))));
            has_external_data(&bytes(7, &graph))
        };
        assert_eq!(nested(33), Ok(false));
        assert!(nested(34).is_err());
    }
}
