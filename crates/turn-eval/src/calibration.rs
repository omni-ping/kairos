use super::*;
use crate::runner::{CaseReport, Report};
use std::collections::BTreeMap;
use turn_domain::DecisionDistribution;
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Calibration {
    pub count: usize,
    pub ece: f64,
    pub brier: f64,
    pub log_loss: f64,
}
/// Top-label ECE in ten equal-width bins. Probabilities are ordered R, W, I.
pub fn calibrate(rows: &[(Action, [f64; 3])]) -> Result<Calibration> {
    ensure!(!rows.is_empty(), "no labeled predictions");
    let mut bins = [0.; 10];
    let mut brier = 0.;
    let mut log_loss = 0.;
    for &(action, p) in rows {
        ensure!(
            p.iter().all(|x| (0. ..=1.).contains(x)) && (p.iter().sum::<f64>() - 1.).abs() < 1e-8,
            "invalid distribution"
        );
        let target = match action {
            Action::Respond => 0,
            Action::Wait => 1,
            Action::Ignore => 2,
        };
        let top = (1..3).fold(0, |a, b| if p[b] > p[a] { b } else { a });
        let bin = (1..10).filter(|&i| p[top] >= f64::from(i) / 10.).count();
        bins[bin] += p[top] - f64::from(top == target);
        for (i, x) in p.iter().enumerate() {
            brier += (x - f64::from(i == target)).powi(2)
        }
        log_loss -= p[target].max(1e-15).ln();
    }
    let n = f64::from(u32::try_from(rows.len())?);
    Ok(Calibration {
        count: rows.len(),
        ece: bins.iter().map(|x| x.abs()).sum::<f64>() / n,
        brier: brier / n,
        log_loss: log_loss / n,
    })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FittedCalibration {
    pub temperature: f64,
    pub class_bias: [f64; 3],
    pub before: Calibration,
    pub after: Calibration,
}

/// Fit only the scalar temperature. Bias remains neutral. Include identity
/// and both endpoints, refining around the best NLL at each resolution.
pub fn fit_temperature(rows: &[(Action, [f64; 3])]) -> Result<FittedCalibration> {
    let before = calibrate(rows)?;
    let mut fit = FittedCalibration {
        temperature: 1.,
        class_bias: [0.; 3],
        before,
        after: before,
    };
    let mut scaled = rows.to_vec();
    let mut center = 2.55;
    let mut radius = 2.45;
    for _ in 0..8 {
        let step = radius / 10.;
        for i in -10..=10 {
            let t = (center + f64::from(i) * step).clamp(0.1, 5.);
            for ((_, out), (_, p)) in scaled.iter_mut().zip(rows) {
                let weights = p.map(|x| x.powf(1. / t));
                let sum = weights.iter().sum::<f64>();
                *out = weights.map(|w| w / sum);
            }
            let after = calibrate(&scaled)?;
            if after.log_loss < fit.after.log_loss {
                fit.temperature = t;
                fit.after = after;
            }
        }
        center = fit.temperature;
        radius = step;
    }
    Ok(fit)
}

pub(crate) fn labeled_rows<'a>(
    cases: impl IntoIterator<Item = &'a CaseReport>,
) -> BTreeMap<String, Vec<(Action, [f64; 3])>> {
    let mut groups = BTreeMap::<String, Vec<_>>::new();
    for f in cases {
        for (t, _, pred) in &f.log.predictions {
            if let DecisionDistribution::TurnAction(d) = &pred.distribution
                && let Some(p) = f.case.checkpoints.iter().find(|p| p.contains(*t))
            {
                groups
                    .entry(format!(
                        "{}@{}:{:?}",
                        pred.model_id, pred.model_version, pred.modality
                    ))
                    .or_default()
                    .push((p.expected_action, [d.respond, d.wait, d.ignore]));
            }
        }
    }
    groups
}

pub fn fit_from_reports(reports: &[Report]) -> Result<BTreeMap<String, FittedCalibration>> {
    labeled_rows(reports.iter().flat_map(|r| &r.cases))
        .into_iter()
        .map(|(key, rows)| Ok((key, fit_temperature(&rows)?)))
        .collect()
}
