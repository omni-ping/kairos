#![forbid(unsafe_code)]

mod models;
#[cfg(test)]
mod tests;
mod ws;

use crate::{args::Serve, listen, pipeline::*};
use anyhow::{Result, ensure};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use turn_domain::*;
use turn_ports::*;

struct Engine {
    policy: Box<dyn TurnPolicy>,
    workflow: Strategy,
    vad: VadFactory,
    eager: bool,
    window: u64,
}

pub async fn run(args: Serve) -> Result<()> {
    ensure!(
        args.listen.ip().is_loopback() || args.allow_lan,
        "non-loopback --listen requires --allow-lan"
    );
    let models = listen::load(&args.live, Arc::new(models::ModelTrace))?;
    let cancel = CancellationToken::new();
    let _guard = cancel.clone().drop_guard();
    let serve = async {
        let engine =
            std::rc::Rc::new(models::initialize(models, args.prepare_window_ms, &cancel).await?);
        let listener = TcpListener::bind(args.listen).await?;
        eprintln!("Serving voice sessions on ws://{}", listener.local_addr()?);
        let slots = Arc::new(tokio::sync::Semaphore::new(32));
        let mut serial = 0u64;
        loop {
            let (stream, _) = listener.accept().await?;
            let Ok(slot) = slots.clone().try_acquire_owned() else {
                continue;
            };
            serial = serial.checked_add(1).expect("session IDs exhausted");
            let engine = engine.clone();
            tokio::task::spawn_local(async move {
                let _slot = slot;
                if let Err(e) = ws::connection(stream, engine, serial).await {
                    tracing::debug!("session {serial}: {e}");
                }
            });
        }
    };
    let tasks = tokio::task::LocalSet::new();
    tokio::select! {
        signal = tokio::signal::ctrl_c() => Ok(signal?),
        result = tasks.run_until(serve) => result,
    }
}
