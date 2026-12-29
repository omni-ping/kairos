# turn-eval

Run from the workspace root. The offline suite uses ffmpeg on PATH, a short
attributed LiveKit recording in `tests/data/yes`, and deterministic adapters.

```sh
cargo test --offline -p turn-eval
cargo run -p turn-eval --example real_pack -- /tmp/turn-pack
cargo run -p turn-eval --example replay -- /tmp/turn-pack /tmp/turn-report
```

Only the real_pack example downloads data. Use a fresh output directory.
It samples 18 clean clips and renders seven standard recipes. Check the
source licenses before redistributing audio. The replay example compares
two fixed-silence policies and writes `report.json` plus a terminal table.

## Fixture pipeline

- `fetcher::fetch` accepts a blocking `Download` port, implemented by
  `reqwest::blocking::Client`. Call outside the async runtime. Smart Turn uses
  the test repository's train split and requires English and an explicit
  Boolean false synthetic flag. For Smart Turn and DisfluencySpeech the
  trailing checkpoint begins at the original file boundary and includes
  1500 ms of added silence. This is a proxy for speech end. LiveKit supplies
  explicit pause times. Its raw messages and spans live under `metadata`,
  and word alignments live under `words`.
- `Fixture::discover` recursively loads canonical case directories.
  `mixer::standard` returns the built-in recipes. For a custom recipe,
  deserialize `mixer::MixRecipe` with serde_json and call `mixer::mix`.
  Stitches take an ordered sequence of source_case_id and gap_after_ms pairs.
  Only the initial history seeds replay. Later history evolves through the
  runtime, so future turn text cannot leak into an earlier decision.
- The mixer uses RMS after filtering, looping and trimming, before delay.
  Positive SNR means a quieter overlay. Negative competing-chat values
  specify attenuation, so -12 means 12 dB below the reference. Without a
  primary, the first overlay supplies the reference level. Peak protection
  scales all tracks together. Mid-pause bursts end by the labeled hold end.

## Experiment matrix

`runner::Matrix::load` reads an experiments.toml like this one.

```toml
workflows = ["w1-sequential", "w2-parallel-audio", "w3-cascade", "w4-multimodal", "shadow"]
models = ["candidate", "baseline"]
policies = ["ladder", "cost"]
thresholds = [0.45, 0.6, 0.75, 0.9]
```

The driving adapter supplies a `Cell -> Result<Pipeline>` factory to
`runner::run` for each fixture and matrix cell. Resolve the identifiers to
compatible runtime workflows, policies and adapters there, rejecting unknown
or incompatible combinations. Give each replay fresh VAD state. For shadow
evaluation supply a primary workflow and additional workflows in `shadows`.
All see the same read-only prefix. Shadow results enter the log and calibration
only. W0 uses FixedSilenceWorkflow and FixedSilencePolicy and produces no
model predictions.

## Reading results

- Pause boundaries are inclusive. PIR counts interrupted holds and premature
  turn commits outside holds over holds plus premature turn commits. MIR
  counts response windows without a commit. A turn can have both an early
  interruption and a later in-window response.
- FTR counts commits per IGNORE clip or stitched IGNORE span, so it can exceed
  one. Standalone clips include commits drained after EOF. The hourly rate
  uses only labeled ambient duration. Empty populations have zero rates and
  missing latency is null. Latencies use nearest-rank percentiles.
- Calibration groups labeled predictions by model, version and modality.
  Top-label ECE uses ten bins, Brier sums squared errors across all classes,
  and natural log loss floors the target probability at 1e-15.
- Deserialize report.json as `Vec<runner::Report>` and call `runner::sweep`
  on a report's cases with new thresholds. It uses the first qualifying
  primary prediction per turn and marks the PIR versus p90 frontier. It
  cannot infer predictions beyond the observed run's stopping point.
