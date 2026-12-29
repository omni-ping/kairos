use crate::{
    AssistantState, BargeInAction, BargeInDistribution, CommitReason, DiscardReason, DomainError,
    TurnActionDistribution,
};
use PolicyOutcome::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyOutcome {
    Commit(CommitReason),
    /// Absolute silence since the last speech end.
    Wait {
        next_rung_ms: u64,
    },
    Ignore(DiscardReason),
}

/// Within-turn context available to a policy beyond the current distribution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PolicyContext {
    pub pause_count: u32,
    pub max_prior_pause_ms: u64,
    pub last_prior_pause_ms: u64,
    /// The most recent conversation turn was spoken by the assistant.
    pub has_assistant_prompt: bool,
}

pub trait TurnPolicy {
    /// Remaining revocable delay after a commit decision.
    fn prepare_window_ms(
        &self,
        default_window_ms: u64,
        _elapsed_silence_ms: u64,
        _p: Option<TurnActionDistribution>,
        _ctx: PolicyContext,
    ) -> u64 {
        default_window_ms
    }
    fn next_rung_ms(&self, rung: usize) -> u64;
    fn max_silence_ms(&self) -> u64;
    /// None requests model evidence.
    fn on_deadline(&self, _silence_ms: u64) -> Option<PolicyOutcome> {
        None
    }
    fn decide(&self, rung: usize, silence_ms: u64, p: TurnActionDistribution) -> PolicyOutcome;
    /// Context-aware decision; defaults to the context-free [`TurnPolicy::decide`].
    fn decide_with_context(
        &self,
        rung: usize,
        silence_ms: u64,
        p: TurnActionDistribution,
        _ctx: PolicyContext,
    ) -> PolicyOutcome {
        self.decide(rung, silence_ms, p)
    }
    fn decide_barge_in(
        &self,
        assistant: AssistantState,
        rung: usize,
        silence_ms: u64,
        p: BargeInDistribution,
        has_text: bool,
    ) -> PolicyOutcome {
        if !matches!(assistant, AssistantState::Responding { ducked: true, .. }) {
            return self.on_inference_failure(rung, silence_ms, has_text);
        }
        match p.argmax() {
            BargeInAction::Interrupt => Commit(CommitReason::Interrupt),
            BargeInAction::Backchannel => Ignore(DiscardReason::Backchannel),
            BargeInAction::Noise => Ignore(DiscardReason::Noise),
        }
    }
    fn on_inference_failure(
        &self,
        rung: usize,
        silence_ms: u64,
        has_transcript: bool,
    ) -> PolicyOutcome {
        if silence_ms < self.max_silence_ms() {
            Wait {
                next_rung_ms: self.next_rung_ms(rung + 1),
            }
        } else if has_transcript {
            Commit(CommitReason::DegradedFallback)
        } else {
            Ignore(DiscardReason::InferenceFailure)
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FixedSilencePolicy {
    pub commit_silence_ms: u64,
}
impl TurnPolicy for FixedSilencePolicy {
    fn next_rung_ms(&self, _: usize) -> u64 {
        self.commit_silence_ms
    }
    fn max_silence_ms(&self) -> u64 {
        self.commit_silence_ms
    }
    fn on_deadline(&self, silence_ms: u64) -> Option<PolicyOutcome> {
        Some(if silence_ms >= self.commit_silence_ms {
            Commit(CommitReason::FixedSilence)
        } else {
            Wait {
                next_rung_ms: self.commit_silence_ms,
            }
        })
    }
    fn decide(&self, _: usize, silence_ms: u64, _: TurnActionDistribution) -> PolicyOutcome {
        self.on_deadline(silence_ms)
            .expect("fixed silence always resolves without evidence")
    }
}

const RUNGS: [u64; 4] = [200, 450, 800, 1400];
fn deadline(rungs: &[u64], index: usize, max: u64) -> u64 {
    rungs.get(index).copied().unwrap_or(max).min(max)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum UnresolvedCeilingBehavior {
    CompareRespondAndIgnore,
    Commit,
    Ignore,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HazardLadderPolicy {
    pub rungs_ms: Vec<u64>,
    pub respond_thresholds: Vec<f64>,
    pub ignore_threshold: f64,
    pub max_silence_ms: u64,
    pub ceiling_behavior: UnresolvedCeilingBehavior,
}
fn validate_ladder(rungs: &[u64], ceiling: u64) -> Result<(), DomainError> {
    let mut previous = 0;
    for &rung in rungs {
        if rung <= previous {
            return Err(DomainError::InvalidPolicy(
                "rungs must be positive and strictly increasing",
            ));
        }
        previous = rung;
    }
    if rungs.is_empty() || ceiling <= previous {
        return Err(DomainError::InvalidPolicy(
            "expected at least one rung and a ceiling above the last rung",
        ));
    }
    Ok(())
}

impl HazardLadderPolicy {
    pub fn validate(&self) -> Result<(), DomainError> {
        validate_ladder(&self.rungs_ms, self.max_silence_ms)?;
        if self.respond_thresholds.is_empty()
            || !self
                .respond_thresholds
                .iter()
                .chain([&self.ignore_threshold])
                .all(|x| (0.0..=1.0).contains(x))
        {
            return Err(DomainError::InvalidPolicy(
                "respond thresholds are required and all thresholds must be in [0, 1]",
            ));
        }
        Ok(())
    }
}
impl Default for HazardLadderPolicy {
    fn default() -> Self {
        Self {
            rungs_ms: RUNGS.to_vec(),
            respond_thresholds: vec![0.85, 0.72, 0.58, 0.45],
            ignore_threshold: 0.8,
            max_silence_ms: 3000,
            ceiling_behavior: UnresolvedCeilingBehavior::CompareRespondAndIgnore,
        }
    }
}
impl TurnPolicy for HazardLadderPolicy {
    fn next_rung_ms(&self, rung: usize) -> u64 {
        deadline(&self.rungs_ms, rung, self.max_silence_ms)
    }
    fn max_silence_ms(&self) -> u64 {
        self.max_silence_ms
    }
    fn decide(&self, rung: usize, silence_ms: u64, p: TurnActionDistribution) -> PolicyOutcome {
        if silence_ms >= self.max_silence_ms {
            let commit = match self.ceiling_behavior {
                UnresolvedCeilingBehavior::CompareRespondAndIgnore => p.respond >= p.ignore,
                UnresolvedCeilingBehavior::Commit => true,
                UnresolvedCeilingBehavior::Ignore => false,
            };
            return if commit {
                Commit(CommitReason::MaxSilenceCeiling)
            } else {
                Ignore(DiscardReason::MaxSilenceCeiling)
            };
        }
        let threshold = self
            .respond_thresholds
            .get(rung)
            .or(self.respond_thresholds.last())
            .expect("at least one respond threshold");
        if p.respond >= *threshold {
            Commit(CommitReason::RespondThreshold)
        } else if p.ignore >= self.ignore_threshold {
            Ignore(DiscardReason::IgnoreThreshold)
        } else {
            Wait {
                next_rung_ms: self.next_rung_ms(rung + 1),
            }
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ExpectedCostPolicy {
    #[serde(default)]
    pub prepare_window_min_ms: u64,
    /// Zero preserves the session's fixed prepare window.
    #[serde(default)]
    pub prepare_window_max_ms: u64,
    #[serde(default)]
    pub prepare_window_fallback_ms: Option<u64>,
    #[serde(default = "default_prepare_confident_respond")]
    pub prepare_confident_respond: f64,
    #[serde(default = "default_prepare_uncertain_respond")]
    pub prepare_uncertain_respond: f64,
    /// Rows are actual states, columns are actions, both in Respond, Wait, Ignore order.
    /// The wait column is an offset added to the time-dependent wait cost.
    pub cost: [[f64; 3]; 3],
    pub base_wait: f64,
    pub slope: f64,
    /// Additional wait cost per second remaining until the next deadline.
    #[serde(default)]
    pub step_wait_cost_slope: f64,
    pub max_silence_ms: u64,
    pub rungs_ms: Vec<u64>,
    /// Protect a pause for `scale * max_prior_pause_ms` before an expected-cost
    /// commit; `0.0` disables adaptive pause protection.
    #[serde(default)]
    pub pause_history_scale: f64,
    /// Upper bound on the protected pause duration.
    #[serde(default)]
    pub pause_history_cap_ms: u64,
    /// Completed pauses required before protection applies; `0` acts as `1`.
    #[serde(default = "default_pause_history_min_pauses")]
    pub pause_history_min_pauses: u32,
    /// Respond probability that bypasses pause protection.
    #[serde(default = "default_pause_history_override_respond")]
    pub pause_history_override_respond: f64,
    /// Defer `Ignore` while `P(ignore)` is below this; `0.0` disables.
    #[serde(default)]
    pub uncertain_ignore_max: f64,
    /// Minimum `P(respond)` for an `Ignore` to count as uncertain.
    #[serde(default = "default_uncertain_ignore_min_respond")]
    pub uncertain_ignore_min_respond: f64,
    /// Optional higher uncertain-ignore threshold when answering an assistant prompt.
    #[serde(default)]
    pub uncertain_ignore_max_with_prompt: Option<f64>,
    /// When true, block pre-ceiling ExpectedCost commits while `P(respond) < P(wait)`.
    #[serde(default)]
    pub require_respond_ge_wait: bool,
    /// Optional extended silence ceiling for strong HOLD predictions (`P(respond) < P(wait)`)
    /// once silence reaches `hold_gate_from_ms`.
    #[serde(default)]
    pub hold_max_silence_ms: Option<u64>,
    /// Elapsed silence (ms) at which the `P(respond) < P(wait)` hold gate activates.
    #[serde(default)]
    pub hold_gate_from_ms: u64,
}
fn default_prepare_confident_respond() -> f64 {
    0.90
}
fn default_prepare_uncertain_respond() -> f64 {
    0.55
}
fn default_pause_history_min_pauses() -> u32 {
    1
}
fn default_pause_history_override_respond() -> f64 {
    0.95
}
fn default_uncertain_ignore_min_respond() -> f64 {
    0.25
}
impl ExpectedCostPolicy {
    fn hard_max_silence_ms(&self) -> u64 {
        self.hold_max_silence_ms
            .unwrap_or(self.max_silence_ms)
            .max(self.max_silence_ms)
    }

    fn effective_ceiling_ms(&self, p: TurnActionDistribution) -> u64 {
        match self.hold_max_silence_ms {
            Some(hold_max) if hold_max > self.max_silence_ms && p.respond < p.wait => hold_max,
            _ => self.max_silence_ms,
        }
    }

    pub fn validate(&self) -> Result<(), DomainError> {
        if let Some(hold_max) = self.hold_max_silence_ms {
            if hold_max <= self.max_silence_ms {
                return Err(DomainError::InvalidPolicy(
                    "hold_max_silence_ms must exceed max_silence_ms",
                ));
            }
            if self.hold_gate_from_ms > self.max_silence_ms {
                return Err(DomainError::InvalidPolicy(
                    "hold_gate_from_ms must not exceed max_silence_ms",
                ));
            }
        }
        validate_ladder(&self.rungs_ms, self.hard_max_silence_ms())?;
        if self.prepare_window_min_ms > self.prepare_window_max_ms {
            return Err(DomainError::InvalidPolicy(
                "prepare minimum exceeds maximum",
            ));
        }
        if !(0.0..self.prepare_confident_respond).contains(&self.prepare_uncertain_respond)
            || self.prepare_confident_respond > 1.0
        {
            return Err(DomainError::InvalidPolicy(
                "prepare thresholds require 0 <= uncertain < confident <= 1",
            ));
        }
        if !self.pause_history_scale.is_finite() || self.pause_history_scale < 0. {
            return Err(DomainError::InvalidPolicy(
                "pause history scale must be finite and nonnegative",
            ));
        }
        if self.pause_history_scale > 0. && self.pause_history_cap_ms == 0 {
            return Err(DomainError::InvalidPolicy(
                "pause history protection requires a positive cap",
            ));
        }
        if ![
            self.pause_history_override_respond,
            self.uncertain_ignore_max,
            self.uncertain_ignore_min_respond,
        ]
        .iter()
        .all(|x| (0.0..=1.0).contains(x))
            || self
                .uncertain_ignore_max_with_prompt
                .is_some_and(|x| !(0.0..=1.0).contains(&x))
        {
            return Err(DomainError::InvalidPolicy(
                "pause history override and uncertain ignore bounds must be in [0, 1]",
            ));
        }
        if self
            .cost
            .iter()
            .flatten()
            .copied()
            .chain([self.base_wait, self.slope, self.step_wait_cost_slope])
            .any(|x| !x.is_finite() || x < 0.)
        {
            return Err(DomainError::InvalidPolicy(
                "costs and slopes must be finite and nonnegative",
            ));
        }
        Ok(())
    }
}
impl Default for ExpectedCostPolicy {
    fn default() -> Self {
        Self {
            prepare_window_min_ms: 0,
            prepare_window_max_ms: 0,
            prepare_window_fallback_ms: None,
            prepare_confident_respond: default_prepare_confident_respond(),
            prepare_uncertain_respond: default_prepare_uncertain_respond(),
            // Responding costs 12 * (1 - P(respond)). Waiting costs 3.175 at
            // 450 ms and 4.4 at 800 ms, above 12 * 0.22 and 12 * 0.35 respectively.
            cost: [[0., 0., 8.], [12., 0., 8.], [12., 0., 0.]],
            base_wait: 1.6,
            slope: 3.5,
            step_wait_cost_slope: 0.,
            max_silence_ms: 3000,
            rungs_ms: RUNGS.to_vec(),
            pause_history_scale: 0.,
            pause_history_cap_ms: 0,
            pause_history_min_pauses: default_pause_history_min_pauses(),
            pause_history_override_respond: default_pause_history_override_respond(),
            uncertain_ignore_max: 0.,
            uncertain_ignore_min_respond: default_uncertain_ignore_min_respond(),
            uncertain_ignore_max_with_prompt: None,
            require_respond_ge_wait: false,
            hold_max_silence_ms: None,
            hold_gate_from_ms: 0,
        }
    }
}
impl TurnPolicy for ExpectedCostPolicy {
    fn prepare_window_ms(
        &self,
        default_window_ms: u64,
        elapsed_silence_ms: u64,
        p: Option<TurnActionDistribution>,
        ctx: PolicyContext,
    ) -> u64 {
        let min = self.prepare_window_min_ms;
        let max = self.prepare_window_max_ms;
        if max == 0 {
            return default_window_ms;
        }
        let window = if let Some(dist) = p {
            let active = dist.respond / (dist.respond + dist.wait).max(1e-9);
            let fraction = ((self.prepare_confident_respond - active)
                / (self.prepare_confident_respond - self.prepare_uncertain_respond))
                .clamp(0., 1.);
            let extra = ((max - min) as f64 * fraction).round() as u64;
            let bump = if ctx.pause_count > 0 {
                (ctx.max_prior_pause_ms / 4).min(max)
            } else {
                0
            };
            min.saturating_add(extra).saturating_add(bump)
        } else {
            self.prepare_window_fallback_ms.unwrap_or(default_window_ms)
        };
        let ceiling = p.map_or(self.max_silence_ms, |dist| self.effective_ceiling_ms(dist));
        window
            .clamp(min, max)
            .min(ceiling.saturating_sub(elapsed_silence_ms))
    }

    fn next_rung_ms(&self, rung: usize) -> u64 {
        deadline(&self.rungs_ms, rung, self.hard_max_silence_ms())
    }
    fn max_silence_ms(&self) -> u64 {
        self.hard_max_silence_ms()
    }
    fn on_inference_failure(
        &self,
        rung: usize,
        silence_ms: u64,
        has_transcript: bool,
    ) -> PolicyOutcome {
        if silence_ms < self.max_silence_ms {
            Wait {
                next_rung_ms: self.next_rung_ms(rung + 1).min(self.max_silence_ms),
            }
        } else if has_transcript {
            Commit(CommitReason::DegradedFallback)
        } else {
            Ignore(DiscardReason::InferenceFailure)
        }
    }
    fn decide(&self, rung: usize, silence_ms: u64, p: TurnActionDistribution) -> PolicyOutcome {
        let expected = |a: usize| {
            p.respond * self.cost[0][a] + p.wait * self.cost[1][a] + p.ignore * self.cost[2][a]
        };
        let respond = expected(0);
        let ignore = expected(2);
        let effective_ceiling = self.effective_ceiling_ms(p);
        let next_rung_ms = self.next_rung_ms(rung + 1).min(effective_ceiling);
        if let Some(hold_max) = self.hold_max_silence_ms {
            if silence_ms >= self.hold_gate_from_ms
                && silence_ms < hold_max
                && p.respond < p.wait
                && respond <= ignore
            {
                let next = next_rung_ms.max(silence_ms + 1).min(hold_max);
                return Wait { next_rung_ms: next };
            }
        }
        let mut wait = expected(1)
            + self.base_wait
            + self.slope * std::time::Duration::from_millis(silence_ms).as_secs_f64();
        if self.step_wait_cost_slope > 0. {
            let remaining = next_rung_ms.saturating_sub(silence_ms);
            wait += self.step_wait_cost_slope
                * std::time::Duration::from_millis(remaining).as_secs_f64();
        }
        let ceiling = silence_ms >= effective_ceiling;
        if !ceiling && wait < respond.min(ignore) {
            Wait { next_rung_ms }
        } else if respond <= ignore {
            if !ceiling && self.require_respond_ge_wait && p.respond < p.wait {
                Wait { next_rung_ms }
            } else {
                Commit(if ceiling {
                    CommitReason::MaxSilenceCeiling
                } else {
                    CommitReason::ExpectedCost
                })
            }
        } else {
            Ignore(if ceiling {
                DiscardReason::MaxSilenceCeiling
            } else {
                DiscardReason::ExpectedCost
            })
        }
    }
    fn decide_with_context(
        &self,
        rung: usize,
        silence_ms: u64,
        p: TurnActionDistribution,
        ctx: PolicyContext,
    ) -> PolicyOutcome {
        let outcome = self.decide(rung, silence_ms, p);
        let effective_ceiling = self.effective_ceiling_ms(p);
        let ceiling = silence_ms >= effective_ceiling;
        // Speakers who already paused this long mid-turn may do so again.
        if outcome == Commit(CommitReason::ExpectedCost)
            && !ceiling
            && self.pause_history_scale > 0.
            && ctx.pause_count >= self.pause_history_min_pauses.max(1)
            && p.respond < self.pause_history_override_respond
        {
            let scaled = (ctx.max_prior_pause_ms as f64 * self.pause_history_scale).round();
            // Saturating float-to-int conversion; the cap bounds the result anyway.
            let protected_until = (scaled as u64)
                .min(self.pause_history_cap_ms)
                .min(effective_ceiling);
            if silence_ms < protected_until {
                return Wait {
                    next_rung_ms: self
                        .next_rung_ms(rung + 1)
                        .min(protected_until)
                        .max(silence_ms + 1),
                };
            }
        }
        // Low-confidence Ignore of plausible speech is deferred, then recovered
        // at the ceiling when it answers an assistant prompt.
        let ign_max = if ctx.has_assistant_prompt {
            self.uncertain_ignore_max_with_prompt
                .unwrap_or(self.uncertain_ignore_max)
        } else {
            self.uncertain_ignore_max
        };
        if ign_max > 0.
            && matches!(outcome, Ignore(_))
            && p.ignore < ign_max
            && p.respond >= self.uncertain_ignore_min_respond
        {
            if !ceiling {
                return Wait {
                    next_rung_ms: self.next_rung_ms(rung + 1).min(effective_ceiling),
                };
            }
            if ctx.has_assistant_prompt && p.respond >= p.wait {
                return Commit(CommitReason::MaxSilenceCeiling);
            }
        }
        outcome
    }
}

#[cfg(test)]
mod config_tests {
    use super::*;

    #[test]
    fn both_policies_require_positive_increasing_rungs_below_ceiling() {
        for rungs in [
            vec![],
            vec![0],
            vec![1, 1],
            vec![2, 1],
            vec![3000],
            vec![3001],
        ] {
            assert!(
                ExpectedCostPolicy {
                    rungs_ms: rungs.clone(),
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
            assert!(
                HazardLadderPolicy {
                    rungs_ms: rungs,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
        ExpectedCostPolicy::default().validate().unwrap();
        HazardLadderPolicy::default().validate().unwrap();
    }

    #[test]
    fn rejects_invalid_costs_and_thresholds() {
        for x in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut p = ExpectedCostPolicy::default();
            p.cost[2][1] = x;
            assert!(p.validate().is_err());
            assert!(
                ExpectedCostPolicy {
                    base_wait: x,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
            assert!(
                ExpectedCostPolicy {
                    slope: x,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
            assert!(
                ExpectedCostPolicy {
                    step_wait_cost_slope: x,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
            assert!(
                HazardLadderPolicy {
                    ignore_threshold: x,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
            assert!(
                HazardLadderPolicy {
                    respond_thresholds: vec![0.5, x],
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
        assert!(
            HazardLadderPolicy {
                respond_thresholds: vec![],
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn policy_json_preserves_defaults_without_step_cost() {
        let mut json = serde_json::to_value(ExpectedCostPolicy::default()).unwrap();
        assert_eq!(
            json.as_object_mut().unwrap().remove("step_wait_cost_slope"),
            Some(serde_json::json!(0.0))
        );
        let cost: ExpectedCostPolicy = serde_json::from_value(json).unwrap();
        assert_eq!(cost.step_wait_cost_slope, 0.);
        assert_eq!(cost.rungs_ms, [200, 450, 800, 1400]);
        assert_eq!(cost.max_silence_ms, 3000);
        cost.validate().unwrap();
        let json = serde_json::to_value(HazardLadderPolicy::default()).unwrap();
        let hazard: HazardLadderPolicy = serde_json::from_value(json.clone()).unwrap();
        hazard.validate().unwrap();
        assert_eq!(serde_json::to_value(hazard).unwrap(), json);
    }

    #[test]
    fn step_cost_uses_remaining_seconds() {
        let mut policy = ExpectedCostPolicy::default();
        let p = TurnActionDistribution::new(0.75, 0.25, 0.).unwrap();
        assert!(matches!(policy.decide(0, 200, p), Wait { .. }));
        policy.step_wait_cost_slope = 2.;
        assert!(matches!(policy.decide(0, 200, p), Wait { .. }));
        policy.step_wait_cost_slope = 3.;
        assert_eq!(policy.decide(0, 200, p), Commit(CommitReason::ExpectedCost));
    }

    #[test]
    fn require_respond_ge_wait_defers_premature_commit_until_ceiling() {
        let mut pol = ExpectedCostPolicy {
            cost: [[0., 0., 8.], [12., 0., 8.], [12., 0., 0.]],
            base_wait: 1.5,
            slope: 4.2,
            step_wait_cost_slope: 3.0,
            max_silence_ms: 2200,
            rungs_ms: vec![150, 300, 500, 900, 1500],
            require_respond_ge_wait: true,
            ..ExpectedCostPolicy::default()
        };
        let p = TurnActionDistribution::new(0.45, 0.55, 0.0).unwrap();
        // Before ceiling, even when expected cost prefers commit, R < W defers.
        assert!(matches!(pol.decide(3, 900, p), PolicyOutcome::Wait { .. }));
        // At ceiling, commit is allowed.
        assert_eq!(
            pol.decide(5, 2200, p),
            PolicyOutcome::Commit(CommitReason::MaxSilenceCeiling)
        );
        // When disabled, pre-ceiling expected cost commits directly.
        pol.require_respond_ge_wait = false;
        assert_eq!(
            pol.decide(3, 900, p),
            PolicyOutcome::Commit(CommitReason::ExpectedCost)
        );
    }

    #[test]
    fn hold_gate_protects_late_strong_holds_without_touching_early_rungs() {
        let pol = ExpectedCostPolicy {
            cost: [[0., 0., 20.], [12., 0., 20.], [12., 0., 0.]],
            base_wait: 1.5,
            slope: 4.2,
            step_wait_cost_slope: 3.0,
            max_silence_ms: 2200,
            rungs_ms: vec![150, 300, 500, 700, 900, 1200, 1500, 2200],
            require_respond_ge_wait: false,
            hold_max_silence_ms: Some(3000),
            hold_gate_from_ms: 1500,
            ..ExpectedCostPolicy::default()
        };
        pol.validate().unwrap();
        assert_eq!(pol.max_silence_ms(), 3000);

        let strong_hold = TurnActionDistribution::new(0.25, 0.75, 0.0).unwrap();
        let borderline_1200 = TurnActionDistribution::new(0.45, 0.55, 0.0).unwrap();
        let ready = TurnActionDistribution::new(0.55, 0.45, 0.0).unwrap();

        // At 1200 ms (before hold_gate_from_ms=1500), ExpectedCost commits borderline_1200 normally.
        assert_eq!(
            pol.decide(5, 1200, borderline_1200),
            PolicyOutcome::Commit(CommitReason::ExpectedCost)
        );
        // At 1500 ms (rung 6), strong_hold (R < W) is gated to 2200 ms, then 3000 ms, then commits.
        assert_eq!(
            pol.decide(6, 1500, strong_hold),
            PolicyOutcome::Wait { next_rung_ms: 2200 }
        );
        assert_eq!(
            pol.decide(7, 2200, strong_hold),
            PolicyOutcome::Wait { next_rung_ms: 3000 }
        );
        assert_eq!(
            pol.decide(8, 3000, strong_hold),
            PolicyOutcome::Commit(CommitReason::MaxSilenceCeiling)
        );
        // Ready turn (R >= W) commits at ordinary max_silence_ms=2200.
        assert_eq!(
            pol.decide(7, 2200, ready),
            PolicyOutcome::Commit(CommitReason::MaxSilenceCeiling)
        );
        // Inference failure still falls back at ordinary max_silence_ms=2200.
        assert_eq!(
            pol.on_inference_failure(7, 2200, true),
            PolicyOutcome::Commit(CommitReason::DegradedFallback)
        );

        // Validation rejects hold_max_silence_ms <= max_silence_ms or gate > max_silence_ms.
        let mut bad = pol.clone();
        bad.hold_max_silence_ms = Some(2200);
        assert!(bad.validate().is_err());
        let mut bad_gate = pol.clone();
        bad_gate.hold_gate_from_ms = 2300;
        assert!(bad_gate.validate().is_err());
    }
}
