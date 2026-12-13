#![forbid(unsafe_code)]

//! Read-only MCP stdio server skeleton (S-12, D-21).
//!
//! The transport is newline-delimited JSON-RPC 2.0 over stdin/stdout: stdout
//! carries protocol frames only and every diagnostic goes to stderr. This
//! module owns the lifecycle and framing; [`tools::ReposearchTools`] supplies
//! the four S-13 tools by implementing [`ToolDispatcher`]. [`NoTools`] remains
//! as an empty dispatcher for framing-only tests.

pub mod protocol;
pub mod tools;

use std::io::{self, BufRead, Write};

use serde_json::Value;
use thiserror::Error;

use protocol::{handle_message, read_frame, FrameRead};
pub use protocol::{
    CallToolResult, ContentBlock, ErrorObject, JsonRpcResponse, ToolDefinition, ToolDispatchError,
    LATEST_PROTOCOL_VERSION, MAX_FRAME_BYTES,
};

/// The hook S-13's tool modules implement.
///
/// `list_tools` is called for every `tools/list` request; `call_tool` receives
/// the raw MCP `arguments` object (or `None` when omitted) and either returns a
/// result or a structured dispatch error. Keeping this trait independent of the
/// database lets S-12 test framing without opening the index.
pub trait ToolDispatcher {
    /// Tools advertised by `tools/list`.
    fn list_tools(&self) -> Vec<ToolDefinition>;

    /// Execute the named tool.
    fn call_tool(
        &self,
        name: &str,
        arguments: Option<&Value>,
    ) -> Result<CallToolResult, ToolDispatchError>;
}

/// Empty dispatcher retained for transport-only tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoTools;

impl ToolDispatcher for NoTools {
    fn list_tools(&self) -> Vec<ToolDefinition> {
        Vec::new()
    }

    fn call_tool(
        &self,
        name: &str,
        _arguments: Option<&Value>,
    ) -> Result<CallToolResult, ToolDispatchError> {
        Err(ToolDispatchError::UnknownTool {
            name: name.to_owned(),
        })
    }
}

/// Failure modes for the stdio transport itself.
#[derive(Debug, Error)]
pub enum McpError {
    #[error("MCP stdio I/O error: {0}")]
    Io(#[from] io::Error),

    #[error("could not encode JSON-RPC response: {0}")]
    Encode(#[from] serde_json::Error),
}

/// Serve MCP over the process's stdin/stdout.
///
/// Returns when stdin reaches EOF. Protocol-level failures never escape as
/// process errors; only a broken stdin/stdout stream does.
pub fn run_stdio<D: ToolDispatcher + ?Sized>(dispatcher: &D) -> Result<(), McpError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    serve(&mut reader, &mut writer, dispatcher)
}

/// Serve a scripted session from any buffered reader/writer pair.
///
/// This is the testable core of [`run_stdio`]. It reads frames until EOF,
/// writes exactly one JSON-RPC line per response, and ignores blank lines.
pub fn serve<R, W, D>(reader: &mut R, writer: &mut W, dispatcher: &D) -> Result<(), McpError>
where
    R: BufRead + ?Sized,
    W: Write + ?Sized,
    D: ToolDispatcher + ?Sized,
{
    loop {
        match read_frame(reader, MAX_FRAME_BYTES)? {
            FrameRead::Eof => return Ok(()),
            FrameRead::Oversized { bytes } => {
                let error = ErrorObject::invalid_request(format!(
                    "request frame exceeds the {MAX_FRAME_BYTES}-byte limit"
                ))
                .with_data(serde_json::json!({
                    "max_frame_bytes": MAX_FRAME_BYTES,
                    "received_bytes": bytes,
                }));
                write_response(writer, &JsonRpcResponse::error(Value::Null, error))?;
            }
            FrameRead::Line(frame) => {
                let frame = frame.trim_ascii();
                if frame.is_empty() {
                    continue;
                }
                if let Some(response) = handle_message(frame, dispatcher) {
                    write_response(writer, &response)?;
                }
            }
        }
    }
}

fn write_response<W: Write + ?Sized>(
    writer: &mut W,
    response: &JsonRpcResponse,
) -> Result<(), McpError> {
    serde_json::to_writer(&mut *writer, response)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}
