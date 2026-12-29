//! Fetch a real pack and render all standard recipes in a new directory.
use turn_eval::{
    fetcher::{Pack, fetch},
    mixer::{mix, standard},
};
fn main() -> anyhow::Result<()> {
    let root = std::path::PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or_else(|| anyhow::anyhow!("supply output directory"))?,
    );
    let client = reqwest::blocking::Client::new();
    let mut clips = vec![];
    for (pack, n) in [
        (Pack::LiveKit, 8),
        (Pack::SmartTurn, 2),
        (Pack::Disfluency, 1),
        (Pack::Esc50, 7),
    ] {
        let batch = fetch(&client, &root, pack, n)?;
        eprintln!("{pack:?} {}", batch.len());
        clips.extend(batch)
    }
    for recipe in standard(&clips)? {
        eprintln!("{}", mix(&root.join("mixed"), &clips, &recipe)?.case.id)
    }
    Ok(())
}
