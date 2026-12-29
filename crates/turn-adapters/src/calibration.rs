use super::*;
use serde::{Deserialize, Serialize};

/// Bias order is respond/wait/ignore or interrupt/backchannel/noise.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationProfile {
    pub temperature: f64,
    pub class_bias: [f64; 3],
}

impl Default for CalibrationProfile {
    fn default() -> Self {
        Self {
            temperature: 1.,
            class_bias: [0.; 3],
        }
    }
}

impl CalibrationProfile {
    fn weights(&self, probabilities: [f64; 3]) -> [f64; 3] {
        let logits = std::array::from_fn::<_, 3, _>(|k| probabilities[k].ln() + self.class_bias[k]);
        // Center before scaling to avoid overflow. Domain constructors normalize
        // the weights, including exact zeros from log(0) = -infinity.
        let max = logits.into_iter().fold(f64::NEG_INFINITY, f64::max);
        logits.map(|x| ((x - max) / self.temperature).exp())
    }
}

pub struct CalibratedDecisionAdapter<T> {
    inner: T,
    profile: CalibrationProfile,
}

impl<T> CalibratedDecisionAdapter<T> {
    pub fn new(inner: T, profile: CalibrationProfile) -> Self {
        Self { inner, profile }
    }
}

#[async_trait]
impl<T: TurnDecisionPort> TurnDecisionPort for CalibratedDecisionAdapter<T> {
    fn models_ignore(&self) -> bool {
        self.inner.models_ignore()
    }
    fn spec(&self) -> &DecisionModelSpec {
        self.inner.spec()
    }

    async fn evaluate(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        check(cancel)?;
        #[cfg(feature = "onnx")]
        if onnx::bundle_calibrated(&self.spec().question_version)
            && self.profile != CalibrationProfile::default()
        {
            return Err(PortError::InvalidInput(
                "bundle already calibrated, cannot apply another profile".into(),
            ));
        }
        validate_evidence(self.spec(), &input.evidence)?;
        if !self.profile.temperature.is_finite()
            || self.profile.temperature <= 0.
            || !self.profile.class_bias.iter().all(|v| v.is_finite())
        {
            return Err(PortError::InvalidInput(
                "calibration requires positive finite temperature and finite class biases".into(),
            ));
        }
        let mut record = self.inner.evaluate(input, store, cancel).await?;
        record.distribution = match record.distribution {
            DecisionDistribution::TurnAction(p) => {
                let [a, b, c] = self.profile.weights([p.respond, p.wait, p.ignore]);
                DecisionDistribution::TurnAction(
                    TurnActionDistribution::new(a, b, c).map_err(backend)?,
                )
            }
            DecisionDistribution::BargeInAction(p) => {
                let [a, b, c] = self.profile.weights([p.interrupt, p.backchannel, p.noise]);
                DecisionDistribution::BargeInAction(
                    BargeInDistribution::new(a, b, c).map_err(backend)?,
                )
            }
        };
        Ok(record)
    }
}
