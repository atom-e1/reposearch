#![forbid(unsafe_code)]

//! End-to-end check that `reposearch mcp` keeps stdout protocol-only (S-12).

use std::{
    io::Write,
    process::{Command, Stdio},
};

fn run_scripted_session(input: &str) -> std::process::Output {
    let data_dir =
        std::env::temp_dir().join(format!("reposearch-mcp-stdio-test-{}", std::process::id()));
    let mut child = Command::new(env!("CARGO_BIN_EXE_reposearch"))
        .arg("--data-dir")
        .arg(&data_dir)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn reposearch mcp");

    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(input.as_bytes())
        .expect("write MCP session");

    child.wait_with_output().expect("wait for reposearch mcp")
}

#[test]
fn scripted_handshake_emits_only_jsonrpc_on_stdout() {
    let input = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{},\"clientInfo\":{\"name\":\"integration\",\"version\":\"0\"}}}\n",
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n",
    );

    let output = run_scripted_session(input);
    assert!(
        output.status.success(),
        "mcp exited with {}; stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("stdout must be UTF-8");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines.len(),
        3,
        "expected initialize/ping/tools.list responses only, got: {stdout:?}"
    );

    for (index, line) in lines.iter().enumerate() {
        let message: serde_json::Value = serde_json::from_str(line)
            .unwrap_or_else(|error| panic!("stdout line {index} is not JSON: {error}: {line:?}"));
        assert_eq!(message["jsonrpc"], "2.0");
        assert_eq!(message["id"], index as u64 + 1);
        assert!(message.get("result").is_some() ^ message.get("error").is_some());
    }
}

#[test]
fn malformed_and_oversized_frames_do_not_kill_the_server() {
    let oversized = "x".repeat(1024 * 1024 + 1);
    let input =
        format!("{oversized}\nnot json\n{{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"ping\"}}\n");

    let output = run_scripted_session(&input);
    assert!(
        output.status.success(),
        "mcp exited with {}; stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("stdout must be UTF-8");
    let messages: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("stdout line must be JSON"))
        .collect();
    assert_eq!(messages.len(), 3, "stdout: {stdout:?}");
    assert_eq!(messages[0]["error"]["code"], -32600);
    assert_eq!(messages[1]["error"]["code"], -32700);
    assert_eq!(messages[2]["id"], 4);
    assert_eq!(messages[2]["result"], serde_json::json!({}));
}
