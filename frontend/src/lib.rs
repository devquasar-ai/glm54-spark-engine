//! The front end of the GLM-5.4 engine: tokeniser, chat encoding, OpenAI-compatible server and the rank-0 protocol.

pub mod encoding;
pub mod engine;
pub mod gate;
pub mod guard;
pub mod metrics;
pub mod mock;
pub mod plain;
pub mod protocol;
pub mod pyjson;
pub mod server;
pub mod session;
pub mod tokenizer;
pub mod vision;
