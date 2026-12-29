//! Checks, decoding and locking shared by the manifest-driven ONNX bundles.
#[cfg(test)]
use super::scan::encode::{external, identity_model, inline};
use super::*;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Component, PathBuf},
};

pub(super) fn invalid(s: &str) -> PortError {
    PortError::InvalidInput(s.into())
}
// A blocking mutex wait can outlive the pause that requested inference.
pub(super) fn checked_lock<T>(
    cancel: &CancellationToken,
    lock: impl FnOnce() -> Result<T, PortError>,
) -> Result<T, PortError> {
    check(cancel)?;
    let guard = lock()?;
    check(cancel)?;
    Ok(guard)
}
pub(super) fn check_relative(file: &str) -> Result<(), PortError> {
    if file.trim().is_empty()
        || file.contains(['\\', ':'])
        || Path::new(file)
            .components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    {
        return Err(invalid("expected bundle-relative file without traversal"));
    }
    Ok(())
}
pub(super) fn check_sha256(hex: Option<&str>) -> Result<(), PortError> {
    if hex.is_some_and(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit())) {
        return Err(invalid("invalid ONNX SHA-256"));
    }
    Ok(())
}
/// Resolve a bundle file under a canonical `root`, rejecting symlink escapes.
pub(super) fn resolve(root: &Path, name: &str) -> Result<PathBuf, PortError> {
    let path = root.join(name).canonicalize().map_err(backend)?;
    if !path.starts_with(root) || !path.is_file() {
        return Err(invalid("invalid bundle file or symlink escape"));
    }
    Ok(path)
}
/// ONNX is protobuf, which cannot encode a message of 2 GiB or more.
const MAX_MODEL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Far above any real manifest, so only a wrong or hostile file reaches it.
pub(super) const MAX_MANIFEST_BYTES: u64 = 1 << 20;
/// The most memory reserved on the word of a file size alone.
const MAX_RESERVE_BYTES: u64 = 16 * 1024 * 1024;

/// Open a regular file inside a canonical `root`.
pub(super) fn open(root: &Path, name: &str) -> Result<(fs::File, PathBuf), PortError> {
    open_contained(&root.join(name), &[root.to_owned()]).map_err(|e| match e {
        OpenError::Escapes | OpenError::NotRegular => {
            invalid("invalid bundle file or symlink escape")
        }
        OpenError::Io(e) => backend(e),
    })
}
/// Read a regular file inside a canonical `root` through a single open, rejecting one
/// larger than `limit` bytes.
pub(super) fn read(root: &Path, name: &str, limit: u64) -> Result<Vec<u8>, PortError> {
    read_file(open(root, name)?.0, name, limit)
}
fn read_file(file: fs::File, name: &str, limit: u64) -> Result<Vec<u8>, PortError> {
    let len = file.metadata().map_err(backend)?.len();
    read_capped(file, len, name, limit)
}
/// Read at most `limit` bytes. `len` is the expected size, which the reader may exceed
/// because a file can grow after its size is checked.
fn read_capped(reader: impl Read, len: u64, name: &str, limit: u64) -> Result<Vec<u8>, PortError> {
    let too_large = || PortError::InvalidInput(format!("{name} exceeds {limit} bytes"));
    if len > limit {
        return Err(too_large());
    }
    let mut data = Vec::new();
    data.try_reserve(usize::try_from(len.min(MAX_RESERVE_BYTES)).map_err(backend)?)
        .map_err(backend)?;
    let read = reader
        .take(limit.saturating_add(1))
        .read_to_end(&mut data)
        .map_err(backend)?;
    if u64::try_from(read).map_err(backend)? > limit {
        return Err(too_large());
    }
    Ok(data)
}
/// The longest message about one external weights location, which the model chooses.
const MAX_WEIGHTS_ERROR_BYTES: usize = 128;

/// Describe a problem with the external weights at `location`, shortening the location so
/// that the reason still fits.
fn weights_error(location: &str, why: &str) -> PortError {
    const ELLIPSIS: &str = "...";
    let frame = format!("external weights \"{ELLIPSIS}\": {why}").len();
    let room = MAX_WEIGHTS_ERROR_BYTES.saturating_sub(frame);
    let mut shown = String::new();
    for c in location.chars() {
        // Escapes are longer than the characters they stand for.
        let escaped = c.escape_debug();
        if shown.len() + escaped.clone().map(char::len_utf8).sum::<usize>() > room {
            shown.push_str(ELLIPSIS);
            break;
        }
        shown.extend(escaped);
    }
    PortError::InvalidInput(format!("external weights \"{shown}\": {why}"))
}
/// Check that the external weights at `location` exist for a model in the canonical `dir`.
/// ONNX Runtime accepts only relative locations that resolve inside that directory, which
/// is itself inside the bundle.
fn check_weights(dir: &Path, location: &str) -> Result<(), PortError> {
    let fail = |why: &str| weights_error(location, why);
    if Path::new(location).is_absolute() {
        return Err(fail("not a relative path"));
    }
    match open_contained(&dir.join(location), &[dir.to_owned()]) {
        Ok(_) => Ok(()),
        Err(OpenError::Escapes) => Err(fail("outside the model directory")),
        Err(OpenError::NotRegular) => Err(fail("not a regular file")),
        Err(OpenError::Io(e)) => Err(fail(&e.to_string())),
    }
}
/// ONNX bytes that passed the manifest checksum. Sessions are built from these bytes, so
/// replacing the file after verification cannot change the loaded model.
pub(super) struct VerifiedModel {
    data: Vec<u8>,
    /// Where ONNX Runtime looks for external weights. `None` for a checksummed model,
    /// which has none and so needs nothing from the filesystem.
    weights_dir: Option<PathBuf>,
}
impl VerifiedModel {
    pub(super) fn read(root: &Path, name: &str, sha256: Option<&str>) -> Result<Self, PortError> {
        Self::read_within(root, name, sha256, MAX_MODEL_BYTES)
    }
    fn read_within(
        root: &Path,
        name: &str,
        sha256: Option<&str>,
        limit: u64,
    ) -> Result<Self, PortError> {
        let (file, path) = open(root, name)?;
        let data = read_file(file, name, limit)?;
        if let Some(expected) = sha256
            && !format!("{:x}", Sha256::digest(&data)).eq_ignore_ascii_case(expected)
        {
            return Err(invalid("ONNX SHA-256 mismatch"));
        }
        // A checksum covers only the ONNX file, so a model that declares one must be
        // self-contained. Without a checksum, weights load from beside the model.
        let external = scan::external_data(&data)?;
        if external.marked && sha256.is_some() {
            return Err(invalid(
                "ONNX SHA-256 does not cover external weights, so the model must embed them",
            ));
        }
        let weights_dir = match sha256 {
            Some(_) => None,
            None => path.parent().map(Path::to_owned),
        };
        if let Some(dir) = &weights_dir {
            for location in external.locations {
                check_weights(dir, location)?;
            }
        }
        Ok(Self { data, weights_dir })
    }
    pub(super) fn session(&self) -> Result<Session, PortError> {
        let mut builder = session_builder()?;
        if let Some(dir) = &self.weights_dir {
            // Without this entry, an in-memory model reads external weights from the
            // process working directory.
            let dir = dir
                .to_str()
                .ok_or_else(|| invalid("expected a UTF-8 model path"))?;
            builder = builder
                .with_config_entry("session.model_external_initializers_file_folder_path", dir)
                .map_err(backend)?;
        }
        builder.commit_from_memory(&self.data).map_err(backend)
    }
}
/// A bundle model one byte over the size cap. It is sparse, so it takes no disk space.
#[cfg(test)]
pub(super) fn write_oversized_model(path: &Path) {
    let file = fs::File::create(path).unwrap();
    file.set_len(MAX_MODEL_BYTES + 1).unwrap();
}
pub(super) fn sigmoid(z: f64) -> f64 {
    1. / (1. + (-z).exp())
}
/// Combine independently calibrated ignore and respond-given-active logits.
pub(super) fn factored(
    ignore_logit: f64,
    respond_logit: f64,
) -> Result<TurnActionDistribution, PortError> {
    let ignore = sigmoid(ignore_logit);
    let respond = sigmoid(respond_logit);
    TurnActionDistribution::new(
        (1. - ignore) * respond,
        (1. - ignore) * (1. - respond),
        ignore,
    )
    .map_err(backend)
}

#[test]
fn cancellation_during_lock_discards_guard() {
    let c = CancellationToken::new();
    let lock = Mutex::new(());
    let result = checked_lock(&c, || {
        c.cancel();
        lock.lock().map_err(backend)
    });
    assert!(matches!(result, Err(PortError::Cancelled)));
    assert!(lock.try_lock().is_ok());
    assert_eq!(
        checked_lock::<()>(&c, || panic!("already cancelled")),
        Err(PortError::Cancelled)
    );
}

#[test]
fn verified_bytes_survive_a_swapped_file() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let path = root.join("model.onnx");
    let [verified, replaced] = [1., 2.].map(|w| identity_model(&inline(w)));
    let sha = format!("{:x}", Sha256::digest(&verified));
    fs::write(&path, &verified).unwrap();
    let model = VerifiedModel::read(&root, "model.onnx", Some(&sha.to_uppercase())).unwrap();
    // The race: the file is replaced between verification and session creation.
    fs::write(&path, &replaced).unwrap();
    assert_eq!(model.data, verified);
    assert!(matches!(
        VerifiedModel::read(&root, "model.onnx", Some(&sha)),
        Err(PortError::InvalidInput(s)) if s.contains("SHA-256 mismatch")
    ));
    assert_eq!(
        VerifiedModel::read(&root, "model.onnx", None).unwrap().data,
        replaced
    );
}

#[test]
fn a_directory_swapped_in_for_the_model_cannot_supply_weights() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let path = root.join("model.onnx");
    // Verify a model, replace its path with a directory of weights, then load it.
    let race = |model: &[u8], checksum: bool| {
        fs::write(&path, model).unwrap();
        let sha = checksum.then(|| format!("{:x}", Sha256::digest(model)));
        let verified = VerifiedModel::read(&root, "model.onnx", sha.as_deref());
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        fs::write(path.join("w.bin"), 9f32.to_le_bytes()).unwrap();
        let output = verified.and_then(|model| {
            let mut session = model.session()?;
            let outputs = session
                .run([] as [ort::session::SessionInputValue; 0])
                .map_err(backend)?;
            let (_, values) = outputs[0].try_extract_tensor::<f32>().map_err(backend)?;
            Ok(values.to_vec())
        });
        fs::remove_dir_all(&path).unwrap();
        output
    };
    assert_eq!(race(&identity_model(&inline(1.)), true).unwrap(), [1.]);
    let external = identity_model(&external("w.bin"));
    assert!(matches!(
        race(&external, true),
        Err(PortError::InvalidInput(s)) if s.contains("external weights")
    ));
    // Unchecksummed weights must be beside the model, and are never read from the
    // swapped path.
    assert!(race(&external, false).is_err());
    fs::write(root.join("w.bin"), 3f32.to_le_bytes()).unwrap();
    assert_eq!(race(&external, false).unwrap(), [3.]);
}

#[test]
fn malformed_models_fail_verification() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let model = identity_model(&inline(1.));
    for bad in [&model[..model.len() - 1], b"", b"not a model"] {
        fs::write(root.join("model.onnx"), bad).unwrap();
        let sha = format!("{:x}", Sha256::digest(bad));
        for sha in [Some(sha.as_str()), None] {
            assert!(matches!(
                VerifiedModel::read(&root, "model.onnx", sha),
                Err(PortError::InvalidInput(s)) if s.contains("malformed ONNX")
            ));
        }
    }
}

#[test]
fn external_weights_must_be_files_the_model_can_load() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().canonicalize().unwrap();
    let root = base.join("bundle");
    fs::create_dir_all(root.join("onnx/folder")).unwrap();
    for file in [
        "onnx/w.bin",
        "onnx/folder/w.bin",
        "root.bin",
        "../outside.bin",
    ] {
        fs::write(root.join(file), 1f32.to_le_bytes()).unwrap();
    }
    let read = |location: &str| {
        let model = identity_model(&external(location));
        fs::write(root.join("onnx/model.onnx"), model).unwrap();
        VerifiedModel::read(&root, "onnx/model.onnx", None)
    };
    // What verification accepts, ONNX Runtime loads.
    for location in ["w.bin", "folder/w.bin", "../onnx/w.bin"] {
        read(location).unwrap().session().unwrap();
    }
    let absolute = root.join("onnx/w.bin");
    let outside = base.join("outside.bin");
    let mut bad = vec![
        ("", "not a regular file"),
        ("folder", "not a regular file"),
        ("missing.bin", ""),
        ("../root.bin", "outside the model directory"),
        ("../../outside.bin", "outside the model directory"),
        (absolute.to_str().unwrap(), "not a relative path"),
    ];
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, root.join("onnx/link.bin")).unwrap();
        bad.push(("link.bin", "outside the model directory"));
    }
    for (location, why) in bad {
        assert!(
            matches!(read(location).map(drop), Err(PortError::InvalidInput(s))
                if s.contains("external weights") && s.contains(why)),
            "{location}"
        );
    }
}

#[test]
fn hostile_weight_locations_get_short_errors() {
    use super::scan::{MAX_LOCATION_BYTES, encode::*};
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let read = |model: &[u8], checksum: bool| {
        fs::write(root.join("model.onnx"), model).unwrap();
        let sha = checksum.then(|| format!("{:x}", Sha256::digest(model)));
        match VerifiedModel::read(&root, "model.onnx", sha.as_deref()).map(drop) {
            Err(PortError::InvalidInput(s)) => s,
            other => panic!("{other:?}"),
        }
    };
    let huge = identity_model(&external(&"w".repeat(4 * 1024 * 1024)));
    for checksum in [true, false] {
        assert_eq!(
            read(&huge, checksum),
            "external weights location exceeds 1024 bytes"
        );
    }
    // Within the cap, errors stay short however the location is escaped or encoded.
    for c in ["w", "w/", "\u{1}", "\"", "\u{e9}", "\u{1f980}", "/"] {
        let location = c.repeat(MAX_LOCATION_BYTES / c.len());
        let error = read(&identity_model(&external(&location)), false);
        assert!(error.len() <= MAX_WEIGHTS_ERROR_BYTES, "{error}");
        assert!(
            error.starts_with("external weights \"") && error.contains("...\": "),
            "{error}"
        );
    }

    // The two halves of a split attribute tensor name a missing file together.
    let entry = [bytes(1, b"location"), bytes(2, b"gone.bin")].concat();
    let halves = [bytes(5, &bytes(13, &entry)), bytes(5, &int(14, 1))].concat();
    let node = bytes(7, &bytes(1, &bytes(5, &halves)));
    let split = [identity_model(&inline(1.)), node].concat();
    assert!(read(&split, false).starts_with("external weights \"gone.bin\": "));
    assert!(read(&split, true).contains("does not cover external weights"));
}

#[test]
fn model_size_is_capped() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let model = identity_model(&inline(1.));
    let len = u64::try_from(model.len()).unwrap();
    fs::write(root.join("model.onnx"), &model).unwrap();
    let read = |limit| VerifiedModel::read_within(&root, "model.onnx", None, limit);
    let exceeds = |result: Result<(), PortError>, limit: u64| {
        matches!(result, Err(PortError::InvalidInput(s))
            if s == format!("model.onnx exceeds {limit} bytes"))
    };
    assert_eq!(read(len).unwrap().data, model);
    assert!(exceeds(read(len - 1).map(drop), len - 1));

    write_oversized_model(&root.join("model.onnx"));
    let result = VerifiedModel::read(&root, "model.onnx", None).map(drop);
    assert!(exceeds(result, MAX_MODEL_BYTES));

    // A file that outgrows its reported size stops at the cap.
    let grown = read_capped(std::io::repeat(0), 4, "model.onnx", 1000);
    assert!(exceeds(grown.map(drop), 1000));
    // A false size neither reserves its full length nor changes what is read.
    let short = read_capped(&b"four"[..], MAX_MODEL_BYTES, "model.onnx", MAX_MODEL_BYTES).unwrap();
    assert_eq!(short, b"four");
    assert!(short.capacity() < 2 * usize::try_from(MAX_RESERVE_BYTES).unwrap());
}

#[test]
fn reads_are_capped_and_contained() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("bundle");
    fs::create_dir_all(root.join("folder")).unwrap();
    let root = root.canonicalize().unwrap();
    fs::write(root.join("a"), b"four").unwrap();
    assert_eq!(read(&root, "a", 4).unwrap(), b"four");
    assert!(matches!(
        read(&root, "a", 3),
        Err(PortError::InvalidInput(s)) if s.contains("exceeds 3 bytes")
    ));
    assert!(read(&root, "folder", 4).is_err());
    assert!(read(&root, "missing", 4).is_err());
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        fs::write(dir.path().join("outside"), b"four").unwrap();
        symlink(dir.path().join("outside"), root.join("escape")).unwrap();
        symlink(root.join("a"), root.join("inside")).unwrap();
        assert!(matches!(
            read(&root, "escape", 4),
            Err(PortError::InvalidInput(s)) if s.contains("symlink escape")
        ));
        assert_eq!(read(&root, "inside", 4).unwrap(), b"four");
    }
}
