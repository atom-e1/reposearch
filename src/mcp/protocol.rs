#![forbid(unsafe_code)]

//! Newline-delimited JSON-RPC 2.0 protocol for the MCP stdio server (D-21).
//!
//! Exactly one JSON object occupies each stdin line and exactly one response
//! occupies each stdout line. The reader enforces [`MAX_FRAME_BYTES`] without
//! ever allocating an unbounded line: bytes past the cap are counted and
//! discarded up to the next newline, then the server emits a structured error
//! and keeps serving. Malformed JSON, invalid envelopes, and unknown methods
//! are likewise reported as JSON-RPC errors rather than terminating the loop.

use std::io::{self, BufRead};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;

use super::ToolDispatcher;

/// Maximum accepted inbound frame size (D-21, D-22): 1 MiB, excluding the
/// trailing newline.
pub const MAX_FRAME_BYTES: usize = 1024 * 1024;

/// The only JSON-RPC version implemented by this transport.
pub const JSONRPC_VERSION: &str = "2.0";

/// Latest MCP revision advertised when the client does not request a supported
/// one.
pub const LATEST_PROTOCOL_VERSION: &str = "2025-06-18";

/// MCP revisions this skeleton understands. Any requested version outside this
/// list is answered with [`LATEST_PROTOCOL_VERSION`], per the MCP lifecycle.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] =
    &["2024-11-05", "2025-03-26", LATEST_PROTOCOL_VERSION];

/// JSON-RPC error codes used by the server.
pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;
pub const INTERNAL_ERROR: i64 = -32603;

/// One decoded input frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameRead {
    /// The stream ended before another frame was read.
    Eof,
    /// A complete frame, with the trailing newline removed.
    Line(Vec<u8>),
    /// A frame exceeded the configured cap. Its remaining bytes were drained
    /// through the next newline; `bytes` is the full frame length in bytes.
    Oversized { bytes: usize },
}

/// Read one newline-delimited frame from `reader` without buffering more than
/// `max_bytes` of it.
///
/// An oversized frame is drained rather than parsed so the following frame is
/// still framed correctly. A final frame at EOF without a trailing newline is
/// returned normally.
pub fn read_frame<R: BufRead + ?Sized>(reader: &mut R, max_bytes: usize) -> io::Result<FrameRead> {
    let mut frame = Vec::new();
    let mut oversized = false;
    let mut total_bytes = 0_usize;

    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if frame.is_empty() && total_bytes == 0 && !oversized {
                return Ok(FrameRead::Eof);
            }
            break;
        }

        let newline = available.iter().position(|byte| *byte == b'\n');
        let content_len = newline.unwrap_or(available.len());
        total_bytes = total_bytes.saturating_add(content_len);

        if !oversized {
            if frame.len().saturating_add(content_len) > max_bytes {
                oversized = true;
                frame.clear();
            } else {
                frame.extend_from_slice(&available[..content_len]);
            }
        }

        let consumed = content_len + usize::from(newline.is_some());
        reader.consume(consumed);

        if newline.is_some() {
            break;
        }
    }

    if oversized {
        Ok(FrameRead::Oversized { bytes: total_bytes })
    } else {
        Ok(FrameRead::Line(frame))
    }
}

/// A JSON-RPC 2.0 response. Exactly one of `result` and `error` is present.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorObject>,
}

impl JsonRpcResponse {
    /// Build a success response.
    pub fn success(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: Some(result),
            error: None,
        }
    }

    /// Build an error response.
    pub fn error(id: Value, error: ErrorObject) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: None,
            error: Some(error),
        }
    }
}

/// A JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[error("{message} (code {code})")]
pub struct ErrorObject {
    pub code: i64,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl ErrorObject {
    /// Build an error with a custom code and message.
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    /// Attach structured diagnostic data.
    #[must_use]
    pub fn with_data(mut self, data: Value) -> Self {
        self.data = Some(data);
        self
    }

    /// `-32700`: the line was not valid JSON.
    pub fn parse_error(detail: impl Into<String>) -> Self {
        let detail = detail.into();
        Self::new(PARSE_ERROR, format!("Parse error: {detail}"))
            .with_data(json!({ "detail": detail }))
    }

    /// `-32600`: the JSON value was not a valid JSON-RPC request envelope.
    pub fn invalid_request(detail: impl Into<String>) -> Self {
        let detail = detail.into();
        Self::new(INVALID_REQUEST, format!("Invalid request: {detail}"))
            .with_data(json!({ "detail": detail }))
    }

    /// `-32601`: the method is not implemented.
    pub fn method_not_found(method: &str) -> Self {
        Self::new(METHOD_NOT_FOUND, format!("Method not found: {method}"))
            .with_data(json!({ "method": method }))
    }

    /// `-32602`: the request parameters failed validation.
    pub fn invalid_params(detail: impl Into<String>) -> Self {
        let detail = detail.into();
        Self::new(INVALID_PARAMS, format!("Invalid params: {detail}"))
            .with_data(json!({ "detail": detail }))
    }

    /// `-32603`: an internal failure prevented a normal response.
    pub fn internal_error(detail: impl Into<String>) -> Self {
        let detail = detail.into();
        Self::new(INTERNAL_ERROR, format!("Internal error: {detail}"))
            .with_data(json!({ "detail": detail }))
    }
}

/// MCP tool descriptor returned by `tools/list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}

/// One block of content in a `tools/call` result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ContentBlock {
    /// A plain-text block.
    Text { text: String },
}

/// MCP `tools/call` result envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallToolResult {
    pub content: Vec<ContentBlock>,
    #[serde(rename = "isError", default, skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
}

impl CallToolResult {
    /// A successful result carrying one text block.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            content: vec![ContentBlock::Text { text: text.into() }],
            is_error: None,
        }
    }

    /// A tool-level failure (`isError: true`) carrying one text block.
    pub fn error(text: impl Into<String>) -> Self {
        Self {
            content: vec![ContentBlock::Text { text: text.into() }],
            is_error: Some(true),
        }
    }
}

/// Failure modes a [`ToolDispatcher`] can report through `tools/call`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ToolDispatchError {
    /// The requested tool is not registered.
    #[error("unknown tool: {name}")]
    UnknownTool { name: String },

    /// The tool exists but its arguments did not validate.
    #[error("invalid arguments: {message}")]
    InvalidArguments { message: String },

    /// The tool failed internally.
    #[error("tool execution failed: {message}")]
    Internal { message: String },
}

impl ToolDispatchError {
    /// Convert this dispatcher failure into the JSON-RPC error the client sees.
    pub fn to_rpc_error(&self) -> ErrorObject {
        match self {
            Self::UnknownTool { name } => {
                ErrorObject::invalid_params(format!("unknown tool: {name}"))
                    .with_data(json!({ "tool": name }))
            }
            Self::InvalidArguments { message } => ErrorObject::invalid_params(message.clone()),
            Self::Internal { message } => ErrorObject::internal_error(message.clone()),
        }
    }
}

/// Handle one decoded input frame.
///
/// Returns `None` for JSON-RPC notifications (including
/// `notifications/initialized`, which must never receive a response).
pub fn handle_message<D: ToolDispatcher + ?Sized>(
    frame: &[u8],
    dispatcher: &D,
) -> Option<JsonRpcResponse> {
    let message: Value = match serde_json::from_slice(frame) {
        Ok(message) => message,
        Err(error) => {
            return Some(JsonRpcResponse::error(
                Value::Null,
                ErrorObject::parse_error(error.to_string()),
            ));
        }
    };

    let object = match message.as_object() {
        Some(object) => object,
        None => {
            return Some(JsonRpcResponse::error(
                Value::Null,
                ErrorObject::invalid_request("a JSON-RPC message must be an object"),
            ));
        }
    };

    let id_present = object.contains_key("id");
    let id = match object.get("id") {
        None => Value::Null,
        Some(id @ Value::String(_)) | Some(id @ Value::Number(_)) | Some(id @ Value::Null) => {
            id.clone()
        }
        Some(_) => {
            return Some(JsonRpcResponse::error(
                Value::Null,
                ErrorObject::invalid_request("request id must be a string, a number, or null"),
            ));
        }
    };

    if object.get("jsonrpc").and_then(Value::as_str) != Some(JSONRPC_VERSION) {
        return Some(JsonRpcResponse::error(
            id,
            ErrorObject::invalid_request(
                "missing or unsupported jsonrpc version; expected \"2.0\"",
            ),
        ));
    }

    let method = match object.get("method") {
        Some(Value::String(method)) if !method.is_empty() => method.as_str(),
        Some(_) => {
            return Some(JsonRpcResponse::error(
                id,
                ErrorObject::invalid_request("method must be a non-empty string"),
            ));
        }
        None => {
            return Some(JsonRpcResponse::error(
                id,
                ErrorObject::invalid_request("method is required"),
            ));
        }
    };

    // Notifications never receive a response. `notifications/initialized` is
    // the lifecycle marker MCP clients send after `initialize` (D-21) and is
    // deliberately silent even if a client mistakenly attaches an id.
    if !id_present || method.starts_with("notifications/") {
        return None;
    }

    let params = object.get("params").cloned().unwrap_or(Value::Null);
    if !params.is_null() && !params.is_object() && !params.is_array() {
        return Some(JsonRpcResponse::error(
            id,
            ErrorObject::invalid_params("params must be an object, an array, or null"),
        ));
    }

    let response = match method {
        "initialize" => initialize(id, &params),
        "ping" => JsonRpcResponse::success(id, json!({})),
        "tools/list" => list_tools(id, dispatcher),
        "tools/call" => call_tool(id, &params, dispatcher),
        _ => JsonRpcResponse::error(id, ErrorObject::method_not_found(method)),
    };
    Some(response)
}

fn initialize(id: Value, params: &Value) -> JsonRpcResponse {
    let requested = match params {
        Value::Null => None,
        Value::Object(params) => match params.get("protocolVersion") {
            None => None,
            Some(Value::String(version)) => Some(version.as_str()),
            Some(_) => {
                return JsonRpcResponse::error(
                    id,
                    ErrorObject::invalid_params("protocolVersion must be a string"),
                );
            }
        },
        _ => {
            return JsonRpcResponse::error(
                id,
                ErrorObject::invalid_params("initialize params must be an object"),
            );
        }
    };

    let protocol_version = requested
        .filter(|version| SUPPORTED_PROTOCOL_VERSIONS.contains(version))
        .unwrap_or(LATEST_PROTOCOL_VERSION);

    JsonRpcResponse::success(
        id,
        json!({
            "protocolVersion": protocol_version,
            "capabilities": {
                "tools": { "listChanged": false }
            },
            "serverInfo": {
                "name": "reposearch",
                "version": env!("CARGO_PKG_VERSION")
            }
        }),
    )
}

fn list_tools<D: ToolDispatcher + ?Sized>(id: Value, dispatcher: &D) -> JsonRpcResponse {
    match serde_json::to_value(dispatcher.list_tools()) {
        Ok(tools) => JsonRpcResponse::success(id, json!({ "tools": tools })),
        Err(error) => JsonRpcResponse::error(
            id,
            ErrorObject::internal_error(format!("could not encode tools: {error}")),
        ),
    }
}

fn call_tool<D: ToolDispatcher + ?Sized>(
    id: Value,
    params: &Value,
    dispatcher: &D,
) -> JsonRpcResponse {
    let params = match params.as_object() {
        Some(params) => params,
        None => {
            return JsonRpcResponse::error(
                id,
                ErrorObject::invalid_params("tools/call params must be an object"),
            );
        }
    };

    let name = match params.get("name") {
        Some(Value::String(name)) if !name.is_empty() => name.as_str(),
        Some(_) => {
            return JsonRpcResponse::error(
                id,
                ErrorObject::invalid_params("tools/call params.name must be a non-empty string"),
            );
        }
        None => {
            return JsonRpcResponse::error(
                id,
                ErrorObject::invalid_params("tools/call params.name is required"),
            );
        }
    };

    let arguments = match params.get("arguments") {
        None | Some(Value::Null) => None,
        Some(arguments @ Value::Object(_)) => Some(arguments),
        Some(_) => {
            return JsonRpcResponse::error(
                id,
                ErrorObject::invalid_params("tools/call params.arguments must be an object"),
            );
        }
    };

    match dispatcher.call_tool(name, arguments) {
        Ok(result) => match serde_json::to_value(result) {
            Ok(result) => JsonRpcResponse::success(id, result),
            Err(error) => JsonRpcResponse::error(
                id,
                ErrorObject::internal_error(format!("could not encode tool result: {error}")),
            ),
        },
        Err(error) => JsonRpcResponse::error(id, error.to_rpc_error()),
    }
}

#[cfg(test)]
mod tests {
    #![forbid(unsafe_code)]

    use std::io::Cursor;

    use super::*;
    use crate::mcp::{serve, NoTools};

    #[derive(Debug, Default)]
    struct FixtureDispatcher;

    impl ToolDispatcher for FixtureDispatcher {
        fn list_tools(&self) -> Vec<ToolDefinition> {
            vec![ToolDefinition {
                name: "echo".to_owned(),
                description: "Echo the supplied arguments".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": { "value": {} }
                }),
            }]
        }

        fn call_tool(
            &self,
            name: &str,
            arguments: Option<&Value>,
        ) -> Result<CallToolResult, ToolDispatchError> {
            match name {
                "echo" => Ok(CallToolResult::text(
                    arguments.map_or_else(|| "null".to_owned(), Value::to_string),
                )),
                "explode" => Err(ToolDispatchError::Internal {
                    message: "boom".to_owned(),
                }),
                other => Err(ToolDispatchError::UnknownTool {
                    name: other.to_owned(),
                }),
            }
        }
    }

    fn run_session(input: &str) -> Vec<Value> {
        run_session_with(input, &FixtureDispatcher)
    }

    fn run_session_with<D: ToolDispatcher + ?Sized>(input: &str, dispatcher: &D) -> Vec<Value> {
        let mut reader = Cursor::new(input.as_bytes().to_vec());
        let mut output = Vec::new();
        serve(&mut reader, &mut output, dispatcher).expect("serve session");

        let text = String::from_utf8(output).expect("stdout must be UTF-8");
        if text.is_empty() {
            return Vec::new();
        }
        assert!(
            text.ends_with('\n'),
            "every response line must be newline terminated"
        );

        text.lines()
            .map(|line| {
                let message: Value = serde_json::from_str(line)
                    .unwrap_or_else(|error| panic!("invalid JSON line {line:?}: {error}"));
                assert_eq!(message["jsonrpc"], JSONRPC_VERSION);
                assert!(message.get("id").is_some(), "response must carry an id");
                let has_result = message.get("result").is_some();
                let has_error = message.get("error").is_some();
                assert!(
                    has_result ^ has_error,
                    "response must carry exactly one of result/error: {line}"
                );
                message
            })
            .collect()
    }

    fn request(id: u64, method: &str, params: Value) -> String {
        let message = json!({
            "jsonrpc": JSONRPC_VERSION,
            "id": id,
            "method": method,
            "params": params,
        });
        format!("{message}\n")
    }

    #[test]
    fn handshake_sequence_emits_only_valid_jsonrpc_lines() {
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{},\"clientInfo\":{\"name\":\"test\",\"version\":\"0\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n",
        );

        let responses = run_session(input);
        assert_eq!(
            responses.len(),
            3,
            "notifications/initialized must not produce a response"
        );

        let initialize = &responses[0];
        assert_eq!(initialize["id"], 1);
        assert_eq!(initialize["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(
            initialize["result"]["capabilities"]["tools"]["listChanged"],
            false
        );
        assert_eq!(initialize["result"]["serverInfo"]["name"], "reposearch");
        assert_eq!(
            initialize["result"]["serverInfo"]["version"],
            env!("CARGO_PKG_VERSION")
        );

        let ping = &responses[1];
        assert_eq!(ping["id"], 2);
        assert_eq!(ping["result"], json!({}));

        let tools = &responses[2];
        assert_eq!(tools["id"], 3);
        assert_eq!(tools["result"]["tools"][0]["name"], "echo");
        assert_eq!(tools["result"]["tools"][0]["inputSchema"]["type"], "object");
    }

    #[test]
    fn notifications_never_receive_a_response() {
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"unknown/notification\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"notifications/initialized\"}\n",
        );
        assert!(run_session(input).is_empty());
    }

    #[test]
    fn initialize_negotiates_supported_versions_and_falls_back() {
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2024-11-05\"}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"1999-01-01\"}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"initialize\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"initialize\",\"params\":{\"protocolVersion\":7}}\n",
        );

        let responses = run_session(input);
        assert_eq!(
            responses[0]["result"]["protocolVersion"], "2024-11-05",
            "supported client versions must be echoed"
        );
        assert_eq!(
            responses[1]["result"]["protocolVersion"], LATEST_PROTOCOL_VERSION,
            "unknown client versions must fall back to the latest supported revision"
        );
        assert_eq!(
            responses[2]["result"]["protocolVersion"],
            LATEST_PROTOCOL_VERSION
        );
        assert_eq!(responses[3]["error"]["code"], INVALID_PARAMS);
    }

    #[test]
    fn tools_call_dispatches_to_the_hook() {
        let input = request(
            7,
            "tools/call",
            json!({ "name": "echo", "arguments": { "value": 42 } }),
        );
        let responses = run_session(&input);
        assert_eq!(responses.len(), 1);
        assert_eq!(responses[0]["id"], 7);
        assert_eq!(
            responses[0]["result"]["content"][0]["type"], "text",
            "tool results must use MCP content blocks"
        );
        assert!(
            responses[0]["result"]["content"][0]["text"]
                .as_str()
                .expect("text content")
                .contains("42"),
            "the dispatcher must receive the arguments"
        );
        assert!(responses[0]["result"].get("isError").is_none());
    }

    #[test]
    fn unknown_tool_is_a_structured_error_and_the_server_continues() {
        let input = format!(
            "{}{}",
            request(1, "tools/call", json!({ "name": "does_not_exist" })),
            request(2, "ping", Value::Null),
        );
        let responses = run_session(&input);
        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0]["id"], 1);
        assert_eq!(responses[0]["error"]["code"], INVALID_PARAMS);
        assert!(responses[0]["error"]["message"]
            .as_str()
            .expect("error message")
            .contains("unknown tool"));
        assert_eq!(responses[1]["id"], 2);
        assert_eq!(responses[1]["result"], json!({}));
    }

    #[test]
    fn tool_execution_failure_maps_to_internal_error() {
        let input = request(1, "tools/call", json!({ "name": "explode" }));
        let responses = run_session(&input);
        assert_eq!(responses[0]["error"]["code"], INTERNAL_ERROR);
        assert!(responses[0]["error"]["message"]
            .as_str()
            .expect("error message")
            .contains("boom"));
    }

    #[test]
    fn invalid_tool_arguments_are_rejected_without_calling_the_dispatcher() {
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":null}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":7}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"echo\",\"arguments\":[]}}\n",
        );
        let responses = run_session(input);
        assert_eq!(responses.len(), 4);
        for response in &responses {
            assert_eq!(response["error"]["code"], INVALID_PARAMS);
        }
    }

    #[test]
    fn malformed_json_returns_parse_error_and_the_server_continues() {
        let input = format!("this is not json\n{}", request(2, "ping", Value::Null));
        let responses = run_session(&input);
        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0]["id"], Value::Null);
        assert_eq!(responses[0]["error"]["code"], PARSE_ERROR);
        assert_eq!(responses[1]["id"], 2);
        assert_eq!(responses[1]["result"], json!({}));
    }

    #[test]
    fn unknown_method_returns_method_not_found() {
        let input = request(11, "does/not/exist", Value::Null);
        let responses = run_session(&input);
        assert_eq!(responses[0]["id"], 11);
        assert_eq!(responses[0]["error"]["code"], METHOD_NOT_FOUND);
        assert_eq!(responses[0]["error"]["data"]["method"], "does/not/exist");
    }

    #[test]
    fn invalid_envelopes_return_invalid_request() {
        let input = concat!(
            "[]\n",
            "{\"jsonrpc\":\"2.0\",\"id\":1}\n",
            "{\"jsonrpc\":\"1.0\",\"id\":2,\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":{\"bad\":true},\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"ping\",\"params\":7}\n",
        );
        let responses = run_session(input);
        assert_eq!(responses.len(), 6);

        for (index, response) in responses.iter().take(5).enumerate() {
            assert_eq!(
                response["error"]["code"], INVALID_REQUEST,
                "envelope {index} should be an invalid request: {response}"
            );
        }
        assert_eq!(responses[0]["id"], Value::Null);
        assert_eq!(responses[1]["id"], 1);
        assert_eq!(responses[2]["id"], 2);
        assert_eq!(responses[3]["id"], 3);
        assert_eq!(responses[4]["id"], Value::Null);

        assert_eq!(responses[5]["id"], 4);
        assert_eq!(responses[5]["error"]["code"], INVALID_PARAMS);
    }

    #[test]
    fn oversized_frame_is_rejected_and_the_server_continues() {
        let mut input = String::with_capacity(MAX_FRAME_BYTES + 128);
        input.push_str(&"x".repeat(MAX_FRAME_BYTES + 1));
        input.push('\n');
        input.push_str(&request(99, "ping", Value::Null));

        let responses = run_session(&input);
        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0]["id"], Value::Null);
        assert_eq!(responses[0]["error"]["code"], INVALID_REQUEST);
        assert_eq!(
            responses[0]["error"]["data"]["max_frame_bytes"],
            MAX_FRAME_BYTES
        );
        assert_eq!(
            responses[0]["error"]["data"]["received_bytes"],
            MAX_FRAME_BYTES + 1
        );
        assert_eq!(responses[1]["id"], 99);
        assert_eq!(responses[1]["result"], json!({}));
    }

    #[test]
    fn blank_lines_and_crlf_are_tolerated() {
        let input = format!("\n\r\n  \n{}\r\n", request(5, "ping", Value::Null));
        let responses = run_session(&input);
        assert_eq!(responses.len(), 1);
        assert_eq!(responses[0]["id"], 5);
    }

    #[test]
    fn frame_reader_accepts_exactly_the_limit() {
        let mut input = Cursor::new(format!("{}\n", "a".repeat(MAX_FRAME_BYTES)).into_bytes());
        match read_frame(&mut input, MAX_FRAME_BYTES).expect("read frame") {
            FrameRead::Line(line) => assert_eq!(line.len(), MAX_FRAME_BYTES),
            other => panic!("expected an accepted frame, got {other:?}"),
        }
        assert_eq!(
            read_frame(&mut input, MAX_FRAME_BYTES).expect("read eof"),
            FrameRead::Eof
        );
    }

    #[test]
    fn frame_reader_drains_oversized_lines_without_losing_the_next_frame() {
        let mut input = Cursor::new(format!("{}\nok\n", "a".repeat(6)).into_bytes());
        assert_eq!(
            read_frame(&mut input, 5).expect("read oversized"),
            FrameRead::Oversized { bytes: 6 }
        );
        assert_eq!(
            read_frame(&mut input, 5).expect("read next frame"),
            FrameRead::Line(b"ok".to_vec())
        );
    }

    #[test]
    fn frame_reader_returns_a_final_frame_without_a_newline() {
        let mut input = Cursor::new(b"last".to_vec());
        assert_eq!(
            read_frame(&mut input, 5).expect("read final frame"),
            FrameRead::Line(b"last".to_vec())
        );
        assert_eq!(read_frame(&mut input, 5).expect("read eof"), FrameRead::Eof);
    }

    #[test]
    fn no_tools_skeleton_advertises_an_empty_list() {
        let input = format!(
            "{}{}",
            request(1, "tools/list", Value::Null),
            request(2, "tools/call", json!({ "name": "search_code" })),
        );
        let responses = run_session_with(&input, &NoTools);
        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0]["result"]["tools"], json!([]));
        assert_eq!(responses[1]["error"]["code"], INVALID_PARAMS);
    }
}
