//! Hermetic EOT bundle builder: a hand-encoded constant ONNX graph and a WordLevel tokenizer.
use std::{fs, path::Path};

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(u8::try_from(v & 0x7f).expect("seven bits") | 0x80);
        v >>= 7;
    }
    out.push(u8::try_from(v).expect("final byte below 0x80"));
}
fn tag(out: &mut Vec<u8>, field: u64, wire: u64) {
    varint(out, field << 3 | wire);
}
fn int(out: &mut Vec<u8>, field: u64, v: u64) {
    tag(out, field, 0);
    varint(out, v);
}
fn bytes(out: &mut Vec<u8>, field: u64, data: &[u8]) {
    tag(out, field, 2);
    varint(out, u64::try_from(data.len()).expect("length fits u64"));
    out.extend_from_slice(data);
}
fn dims(shape: &[Result<u64, &str>]) -> Vec<u8> {
    let mut s = vec![];
    for d in shape {
        let mut dim = vec![];
        match d {
            Ok(v) => int(&mut dim, 1, *v),
            Err(p) => bytes(&mut dim, 2, p.as_bytes()),
        }
        bytes(&mut s, 1, &dim);
    }
    s
}
fn value_info(name: &str, elem_type: u64, shape: &[Result<u64, &str>]) -> Vec<u8> {
    let mut tensor = vec![];
    int(&mut tensor, 1, elem_type);
    bytes(&mut tensor, 2, &dims(shape));
    let mut ty = vec![];
    bytes(&mut ty, 1, &tensor);
    let mut vi = vec![];
    bytes(&mut vi, 1, name.as_bytes());
    bytes(&mut vi, 2, &ty);
    vi
}

/// ONNX model mapping `input_ids` [1, n] to a constant `probabilities` [1, N] output.
pub fn constant_model<const N: usize>(values: [f32; N]) -> Vec<u8> {
    constant_graph(values, &value_info("input_ids", 7, &[Ok(1), Err("n")]))
}
/// The same graph over the `input_features` [1, 80, 800] input of audio bundles.
pub fn constant_audio_model<const N: usize>(values: [f32; N]) -> Vec<u8> {
    let input = value_info("input_features", 1, &[Ok(1), Ok(80), Ok(800)]);
    constant_graph(values, &input)
}
fn constant_graph<const N: usize>(values: [f32; N], input: &[u8]) -> Vec<u8> {
    let width = u64::try_from(N).unwrap();
    let mut tensor = vec![];
    int(&mut tensor, 1, 1);
    int(&mut tensor, 1, width);
    int(&mut tensor, 2, 1); // FLOAT
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes(&mut tensor, 9, &raw);
    let mut attr = vec![];
    bytes(&mut attr, 1, b"value");
    bytes(&mut attr, 5, &tensor);
    int(&mut attr, 20, 4); // TENSOR
    let mut node = vec![];
    bytes(&mut node, 2, b"probabilities");
    bytes(&mut node, 4, b"Constant");
    bytes(&mut node, 5, &attr);
    let output = value_info("probabilities", 1, &[Ok(1), Ok(width)]);
    model(&[&node], None, input, &output)
}
/// A ReduceMean over `axes` of the `input_features` input, dropping those axes.
fn mean_node(axes: &[u64], output: &str) -> Vec<u8> {
    let mut attr = vec![];
    bytes(&mut attr, 1, b"axes");
    for axis in axes {
        int(&mut attr, 8, *axis);
    }
    int(&mut attr, 20, 7); // INTS
    let mut keepdims = vec![];
    bytes(&mut keepdims, 1, b"keepdims");
    int(&mut keepdims, 3, 0);
    int(&mut keepdims, 20, 2); // INT
    let mut node = vec![];
    bytes(&mut node, 1, b"input_features");
    bytes(&mut node, 2, output.as_bytes());
    bytes(&mut node, 4, b"ReduceMean");
    bytes(&mut node, 5, &attr);
    bytes(&mut node, 5, &keepdims);
    node
}
/// A `sigmoid_1` audio model whose logit is the mean of its features, so its output
/// depends on the audio.
pub fn mean_audio_model() -> Vec<u8> {
    let input = value_info("input_features", 1, &[Ok(1), Ok(80), Ok(800)]);
    let output = value_info("logits", 1, &[Ok(1)]);
    model(&[&mean_node(&[1, 2], "logits")], None, &input, &output)
}
/// An audio model that multiplies per-bin means by an [80, 2] float weight matrix kept in
/// an external file. The product depends on the input, so it cannot be constant-folded.
pub fn external_audio_model(location: &str) -> Vec<u8> {
    let mut entry = vec![];
    bytes(&mut entry, 1, b"location");
    bytes(&mut entry, 2, location.as_bytes());
    let mut weights = vec![];
    int(&mut weights, 1, 80);
    int(&mut weights, 1, 2);
    int(&mut weights, 2, 1); // FLOAT
    bytes(&mut weights, 8, b"weights");
    bytes(&mut weights, 13, &entry);
    int(&mut weights, 14, 1); // EXTERNAL
    let mut product = vec![];
    bytes(&mut product, 1, b"means");
    bytes(&mut product, 1, b"weights");
    bytes(&mut product, 2, b"logits");
    bytes(&mut product, 4, b"MatMul");
    let input = value_info("input_features", 1, &[Ok(1), Ok(80), Ok(800)]);
    let output = value_info("logits", 1, &[Ok(1), Ok(2)]);
    let nodes = [&mean_node(&[2], "means")[..], &product];
    model(&nodes, Some(&weights), &input, &output)
}
fn model(nodes: &[&[u8]], initializer: Option<&[u8]>, input: &[u8], output: &[u8]) -> Vec<u8> {
    let mut graph = vec![];
    for node in nodes {
        bytes(&mut graph, 1, node);
    }
    bytes(&mut graph, 2, b"test_graph");
    if let Some(tensor) = initializer {
        bytes(&mut graph, 5, tensor);
    }
    bytes(&mut graph, 11, input);
    bytes(&mut graph, 12, output);
    let mut opset = vec![];
    bytes(&mut opset, 1, b"");
    int(&mut opset, 2, 13);
    let mut model = vec![];
    int(&mut model, 1, 8);
    bytes(&mut model, 7, &graph);
    bytes(&mut model, 8, &opset);
    model
}

pub const TOKENIZER: &str = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "WhitespaceSplit"},
  "post_processor": null,
  "decoder": null,
  "model": {"type": "WordLevel", "vocab": {"[PAD]": 0, "[UNK]": 1, "<|user|>": 2, "speech": 3, "hello": 4}, "unk_token": "[UNK]"}
}"#;

/// Write a TurnSense-style bundle whose model always returns P(respond) = `respond`.
pub fn write_bundle(dir: &Path, respond: f32, threshold: f64) {
    fs::create_dir_all(dir.join("onnx")).unwrap();
    fs::write(
        dir.join("onnx/model.onnx"),
        constant_model([1. - respond, respond]),
    )
    .unwrap();
    fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
    let manifest = serde_json::json!({
        "manifest_version": 1,
        "model_id": "test-eot",
        "model_version": "1",
        "license": "Apache-2.0",
        "onnx_file": "onnx/model.onnx",
        "tokenizer_file": "tokenizer.json",
        "models_ignore": false,
        "format": "probabilities_2",
        "respond_index": 1,
        "wait_index": 0,
        "prompt_template": "turnsense_user",
        "normalize_text": "none",
        "add_special_tokens": false,
        "truncation_side": "left",
        "max_history_turns": 0,
        "max_tokens": 4,
        "pad_to_max_length": true,
        "pad_token_id": 0,
        "threshold": threshold
    });
    fs::write(dir.join("eot_manifest.json"), manifest.to_string()).unwrap();
}

/// Write a factored audio bundle with constant ignore (index 0) and respond (index 1) logits.
pub fn write_audio_bundle(dir: &Path, model_id: &str, logits: [f32; 2]) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("model.onnx"), constant_audio_model(logits)).unwrap();
    let manifest = serde_json::json!({
        "manifest_version": 1,
        "model_id": model_id,
        "model_version": "1",
        "license": "Apache-2.0",
        "onnx_file": "model.onnx",
        "models_ignore": true,
        "format": "factored_2",
        "respond_index": 1,
        "ignore_index": 0,
        "temperature": 1.0,
        "threshold": 0.5,
        "sample_rate_hz": 16000,
        "window_ms": 8000
    });
    fs::write(dir.join("audio_manifest.json"), manifest.to_string()).unwrap();
}

/// Write PCM16 samples as a mono WAV without a WAV dependency.
pub fn write_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
    let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    let len = u32::try_from(data.len()).unwrap();
    let mut out = b"RIFF".to_vec();
    out.extend((36 + len).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(sample_rate.to_le_bytes());
    out.extend((sample_rate * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(len.to_le_bytes());
    out.extend(data);
    fs::write(path, out).unwrap();
}
