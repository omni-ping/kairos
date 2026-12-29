//! Single-owner sample-clocked runtime loop, ring buffer, and composable workflows.
#![forbid(unsafe_code)]

mod audio;
mod clock;
mod decorators;
mod session;
mod workflow;

pub use audio::*;
pub use clock::*;
pub use decorators::*;
pub use session::*;
pub use workflow::*;

fn invalid(message: &str) -> turn_ports::PortError {
    turn_ports::PortError::InvalidInput(message.into())
}
