//! Opens files that must be regular, and may have to stay inside permitted directories.
use std::{
    fs::{File, OpenOptions},
    io,
    path::{Path, PathBuf},
};

#[derive(Debug)]
pub enum OpenError {
    /// The path leads outside every permitted directory.
    Escapes,
    /// The path is a directory, FIFO, device or socket.
    NotRegular,
    Io(io::Error),
}
impl From<io::Error> for OpenError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Open the regular file at `path`, which must resolve inside one of the canonical
/// `roots`, and return it with its canonical path. The checks hold for the returned
/// handle, so read from it rather than reopening the path.
pub fn open_contained(path: &Path, roots: &[PathBuf]) -> Result<(File, PathBuf), OpenError> {
    let target = resolve(path, roots)?;
    let file = open_target(&target)?;
    confirm(&file, &target, roots)?;
    Ok((file, target))
}
/// Open the regular file that `path` leads to, wherever that is. A FIFO is rejected
/// rather than waited on.
pub fn open_regular(path: &Path) -> Result<File, OpenError> {
    let file = open_target(&path.canonicalize()?)?;
    check_regular(&file)?;
    Ok(file)
}
/// Open a canonical path once, without waiting for a FIFO's writer and without following
/// a link that replaced the file after it was resolved.
fn open_target(target: &Path) -> Result<File, OpenError> {
    // Windows cannot open a directory as a file, so its type has to be checked first.
    #[cfg(not(unix))]
    if !target.metadata()?.is_file() {
        return Err(OpenError::NotRegular);
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    Ok(options.open(target)?)
}
fn check_regular(file: &File) -> Result<(), OpenError> {
    if !file.metadata()?.is_file() {
        return Err(OpenError::NotRegular);
    }
    Ok(())
}
/// Whether `path` names the open `file`. Unix compares identities without opening `path`,
/// which could block.
#[cfg(unix)]
fn names(path: &Path, file: &File) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let (named, opened) = (path.symlink_metadata()?, file.metadata()?);
    Ok((named.dev(), named.ino()) == (opened.dev(), opened.ino()))
}
#[cfg(not(unix))]
fn names(path: &Path, file: &File) -> io::Result<bool> {
    use same_file::Handle;
    Ok(Handle::from_path(path)? == Handle::from_file(file.try_clone()?)?)
}
fn resolve(path: &Path, roots: &[PathBuf]) -> Result<PathBuf, OpenError> {
    let target = path.canonicalize()?;
    if !roots.iter().any(|root| target.starts_with(root)) {
        return Err(OpenError::Escapes);
    }
    Ok(target)
}
/// Check the open `file` itself, because `target` may have been replaced after it was
/// resolved: the handle must be the regular file that a permitted path names now.
fn confirm(file: &File, target: &Path, roots: &[PathBuf]) -> Result<(), OpenError> {
    check_regular(file)?;
    if !names(&resolve(target, roots)?, file)? {
        return Err(io::Error::other("file was replaced while it was being opened").into());
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::{fs, io::Read, os::unix::fs::symlink};

    #[test]
    fn checks_bind_to_the_open_handle() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let roots = [base.join("root")];
        fs::create_dir(&roots[0]).unwrap();
        let (inside, outside) = (roots[0].join("a"), base.join("a"));
        fs::write(&inside, "inside").unwrap();
        fs::write(&outside, "outside").unwrap();

        // Later swaps do not reach a handle that was already opened.
        let (mut file, target) = open_contained(&inside, &roots).unwrap();
        assert_eq!(target, inside);
        fs::remove_file(&inside).unwrap();
        symlink(&outside, &inside).unwrap();
        let mut text = String::new();
        file.read_to_string(&mut text).unwrap();
        assert_eq!(text, "inside");
        assert!(matches!(
            open_contained(&inside, &roots),
            Err(OpenError::Escapes)
        ));

        // The race: the path was swapped after it resolved, so the open followed the link.
        let followed = File::open(&inside).unwrap();
        assert!(matches!(
            confirm(&followed, &inside, &roots),
            Err(OpenError::Escapes)
        ));
        // Swapping a permitted file back in does not launder the outside handle.
        fs::remove_file(&inside).unwrap();
        fs::write(&inside, "inside").unwrap();
        assert!(matches!(
            confirm(&followed, &inside, &roots),
            Err(OpenError::Io(e)) if e.to_string().contains("replaced")
        ));
        confirm(&File::open(&inside).unwrap(), &inside, &roots).unwrap();
        let folder = File::open(&roots[0]).unwrap();
        for result in [
            confirm(&folder, &roots[0], &roots),
            open_contained(&roots[0], &roots).map(drop),
        ] {
            assert!(matches!(result, Err(OpenError::NotRegular)));
        }
    }

    #[test]
    fn fifos_are_rejected_without_blocking() {
        use std::{process::Command, sync::mpsc, thread, time::Duration};
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let (fifo, regular) = (root.join("fifo"), root.join("regular"));
        fs::write(&regular, "").unwrap();
        let regular_file = File::open(&regular).unwrap();
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        // A blocking open would wait for a writer forever, so it runs on its own thread.
        let (send, receive) = mpsc::channel();
        thread::spawn(move || {
            let roots = [root];
            send.send(open_contained(&fifo, &roots).map(drop)).unwrap();
            // Nor does the check when a FIFO takes the place of the opened file.
            send.send(confirm(&regular_file, &fifo, &roots)).unwrap();
            // The open itself does not block, even if a FIFO appears after the path resolves.
            send.send(open_target(&fifo).map(drop)).unwrap();
            send.send(open_regular(&fifo).map(drop)).unwrap();
        });
        let next = || receive.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(matches!(next(), Err(OpenError::NotRegular)));
        assert!(matches!(
            next(),
            Err(OpenError::Io(e)) if e.to_string().contains("replaced")
        ));
        next().unwrap();
        assert!(matches!(next(), Err(OpenError::NotRegular)));
    }

    #[test]
    fn only_links_that_resolved_are_followed() {
        let dir = tempfile::tempdir().unwrap();
        let (file, link) = (dir.path().join("file"), dir.path().join("link"));
        fs::write(&file, "text").unwrap();
        symlink(&file, &link).unwrap();
        let mut text = String::new();
        open_regular(&link)
            .unwrap()
            .read_to_string(&mut text)
            .unwrap();
        assert_eq!(text, "text");
        // A link that takes the place of a resolved file is refused.
        assert!(matches!(
            open_target(&link),
            Err(OpenError::Io(e)) if e.raw_os_error() == Some(libc::ELOOP)
        ));
    }
}
