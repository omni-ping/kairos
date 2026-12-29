use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, fs, path::Path, sync::Arc};
use turn_adapters::{
    CalibratedDecisionAdapter, CalibrationProfile, LocalOnnxAudioDecision, LocalOnnxEotDecision,
    LocalOnnxTurnNetDecision,
};
use turn_eval::{calibration::fit_from_reports, runner::Report};
use turn_ports::TurnDecisionPort;

pub fn fit(report: &Path, out: &Path) -> Result<()> {
    let reports: Vec<Report> = serde_json::from_slice(&fs::read(report)?)
        .with_context(|| format!("reading report {}", report.display()))?;
    let fits = fit_from_reports(&reports)?;
    ensure!(!fits.is_empty(), "no labeled predictions to calibrate");
    fs::write(out, serde_json::to_vec_pretty(&fits)?)?;
    for (model, fit) in fits {
        println!(
            "{model}: before ECE {:.6} log-loss {:.6}, after ECE {:.6} log-loss {:.6}",
            fit.before.ece, fit.before.log_loss, fit.after.ece, fit.after.log_loss
        );
    }
    Ok(())
}

pub enum Profiles {
    Disabled,
    Single(CalibrationProfile),
    Map(BTreeMap<String, CalibrationProfile>),
}

impl Profiles {
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let Some(path) = path else {
            return Ok(Self::Disabled);
        };
        let data =
            fs::read(path).with_context(|| format!("reading calibration {}", path.display()))?;
        if let Ok(profile) = serde_json::from_slice(&data) {
            return Ok(Self::Single(profile));
        }
        let profiles: BTreeMap<String, CalibrationProfile> = serde_json::from_slice(&data)
            .with_context(|| {
                format!(
                    "expected a calibration profile or map in {}",
                    path.display()
                )
            })?;
        ensure!(!profiles.is_empty(), "empty calibration map");
        Ok(Self::Map(profiles))
    }

    pub fn wrap<T: TurnDecisionPort + 'static>(
        &self,
        adapter: T,
    ) -> Result<Arc<dyn TurnDecisionPort>> {
        self.wrap_owned(adapter, None)
    }

    /// A bundle with a non-unit temperature or a non-0.5 threshold owns its calibration.
    /// It may run without a profile, but applying one on top is rejected before inference.
    pub fn wrap_eot(&self, adapter: LocalOnnxEotDecision) -> Result<Arc<dyn TurnDecisionPort>> {
        let m = adapter.manifest();
        let owned = (m.temperature != 1. || m.threshold != 0.5).then(|| {
            format!(
                "EOT bundle {} is already calibrated (temperature {}, threshold {})",
                m.model_id, m.temperature, m.threshold
            )
        });
        self.wrap_owned(adapter, owned)
    }

    /// Same ownership rule as [`Self::wrap_eot`], over every audio calibration field.
    pub fn wrap_audio(&self, adapter: LocalOnnxAudioDecision) -> Result<Arc<dyn TurnDecisionPort>> {
        let m = adapter.manifest();
        let owned = m.calibrated().then(|| {
            let fields: Vec<_> = m
                .calibration()
                .iter()
                .map(|(name, value)| format!("{name} {value}"))
                .collect();
            format!(
                "audio bundle {} is already calibrated ({})",
                m.model_id,
                fields.join(", ")
            )
        });
        self.wrap_owned(adapter, owned)
    }

    /// Same ownership rule as [`Self::wrap_audio`], over every TurnNet calibration field.
    pub fn wrap_turnnet(
        &self,
        adapter: LocalOnnxTurnNetDecision,
    ) -> Result<Arc<dyn TurnDecisionPort>> {
        let m = adapter.manifest();
        let owned = m.calibrated().then(|| {
            let fields: Vec<_> = m
                .calibration()
                .iter()
                .map(|(name, value)| format!("{name} {value}"))
                .collect();
            format!(
                "TurnNet bundle {} is already calibrated ({})",
                m.model_id,
                fields.join(", ")
            )
        });
        self.wrap_owned(adapter, owned)
    }

    fn wrap_owned<T: TurnDecisionPort + 'static>(
        &self,
        adapter: T,
        owned: Option<String>,
    ) -> Result<Arc<dyn TurnDecisionPort>> {
        let profile = match self {
            Self::Disabled => return Ok(Arc::new(adapter)),
            Self::Single(profile) => profile,
            Self::Map(map) => {
                let spec = adapter.spec();
                // Match turn_eval's labeled_rows grouping across modalities.
                let key = format!(
                    "{}@{}:{:?}",
                    spec.model_id, spec.model_version, spec.required_evidence
                );
                match (map.get(&key).or_else(|| map.get(&spec.model_id)), &owned) {
                    (Some(profile), _) => profile,
                    (None, Some(reason)) => {
                        tracing::info!("{reason}; using bundle calibration");
                        return Ok(Arc::new(adapter));
                    }
                    (None, None) => anyhow::bail!("no calibration profile for {key}"),
                }
            }
        };
        if let Some(reason) = owned
            && *profile != CalibrationProfile::default()
        {
            anyhow::bail!(
                "{reason}; applying a --calibration profile would double-calibrate it. Remove its profile or use a keyed calibration map without it"
            );
        }
        ensure!(
            profile.temperature > 0.,
            "calibration temperature must be positive"
        );
        Ok(Arc::new(CalibratedDecisionAdapter::new(adapter, *profile)))
    }
}
