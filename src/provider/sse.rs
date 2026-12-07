//! Shared SSE line-framing for streaming providers.
//!
//! Each provider that streams responses (OpenAI, Anthropic, Gemini) uses
//! the same line-oriented framing over an HTTP byte stream: buffer raw
//! bytes, split on newlines, decode each complete line as UTF-8, and guard
//! against unbounded buffer growth. The provider-specific event extraction
//! (`next_data` / `next_event`) lives in each provider file as an
//! `impl super::sse::SseReader` block.

use std::collections::VecDeque;

use futures::StreamExt;

use crate::api::error::ApiError;
use crate::transport::{BodyStream, TransportResponse};

/// Upper bound on the internal line buffer (`1 MiB`).
///
/// A single line that exceeds this, its newline present or not, is treated
/// as a protocol error, preventing unbounded memory growth from a malformed
/// or hostile stream. The bound is on the line in progress, never on a
/// chunk: a chunk of short lines is consumed whatever its size.
const SSE_MAX_BUFFER: usize = 1024 * 1024;

/// Minimal SSE line reader over an HTTP byte stream.
///
/// Buffers **raw bytes** from the response (not pre-decoded strings —
/// HTTP/TCP chunk boundaries are not UTF-8 aligned, so per-chunk decoding
/// corrupts multi-byte sequences split across chunks). Splits on `\n` in
/// the byte buffer, then decodes only complete lines.
pub(super) struct SseReader {
    /// The response body as the transport yields it: raw chunks.
    ///
    /// Pinned because it is polled as an async stream.
    pub(super) bytes: BodyStream,

    /// Byte accumulator for the line in progress: the data that has not
    /// yet formed a complete line, plus its ending once it has.
    ///
    /// [`next_chunk`](Self::next_chunk) moves bytes here from the chunk in
    /// hand one line at a time, so the buffer never holds more than one
    /// line; complete `\n`-terminated lines are drained by
    /// [`take_line`](Self::take_line) and decoded as UTF-8.
    pub(super) buf: Vec<u8>,

    /// The chunk in hand, not yet moved into the buffer.
    ///
    /// A chunk can carry any number of lines — a cassette hands a whole
    /// recording over as one chunk — so it is kept here and moved into
    /// [`buf`](Self::buf) one line at a time, which is what keeps the
    /// buffer bound on the line in progress rather than on the chunk.
    pub(super) pending: VecDeque<u8>,

    /// Whether an OpenAI-style `data: [DONE]` sentinel has been read.
    ///
    /// Set by the OpenAI data reader when it consumes the sentinel; read
    /// by the stream loop to tell a provider-signalled end apart from a
    /// bare EOF (a cut connection), so the emitter only completes a
    /// stream the provider actually terminated. Only OpenAI-wire
    /// providers have the sentinel, hence the gate.
    #[cfg(feature = "openai")]
    pub(super) done_marker_seen: bool,

    /// The raw bytes of the frame in progress — the `event:` and `data:`
    /// lines as received, newlines included — for a host's wire tap.
    ///
    /// Blank lines end a frame and are never part of one: the frame's
    /// lines stay in place until the next frame's first line arrives, so
    /// what [`take_frame`](Self::take_frame) hands back is exactly one
    /// frame's lines even when the consumer asks after the blank line.
    /// Only a line with nothing but its ending counts as blank — a line of
    /// bare whitespace is a field line to the capture, as it is on the
    /// wire — and a frame stops growing at [`SSE_MAX_BUFFER`], so a
    /// provider that never sends a blank line cannot grow it without
    /// bound; once a line would cross the bound, the rest of that frame is
    /// refused with it, so the host never sees a frame's head joined to a
    /// later line's bytes.
    /// Lines are accumulated only under the `wire-tap` feature; otherwise
    /// every frame is empty.
    pub(super) frame: Vec<u8>,

    /// Whether the last line read was the blank line that completed a
    /// frame, so the next non-blank line starts a fresh frame.
    ///
    /// A blank line does not erase the frame it completed: the consumer
    /// may still ask for that frame after the blank line, so the frame's
    /// lines stay in place until the next frame's first line arrives, and
    /// this flag is what tells that line to clear the accumulator first.
    /// Reading a frame does not clear the flag; only a non-blank line does.
    #[cfg_attr(not(feature = "wire-tap"), allow(dead_code))]
    pub(super) frame_done: bool,

    /// Whether a line of the frame in progress was refused by the bound,
    /// so the rest of that frame is refused with it.
    ///
    /// Set when the next line would cross [`SSE_MAX_BUFFER`] and cleared
    /// when a new frame's first line arrives, so what
    /// [`take_frame`](Self::take_frame) hands back is the prefix that fit,
    /// whole lines only — never a frame's head joined to a later line.
    #[cfg_attr(not(feature = "wire-tap"), allow(dead_code))]
    pub(super) frame_truncated: bool,
}

impl SseReader {
    /// Wrap a transport response's body into an SSE reader.
    ///
    /// The body stream yields raw bytes; decoding happens per-line in
    /// [`take_line`](Self::take_line), after splitting on `\n`, so
    /// multi-byte UTF-8 sequences split across chunks are reassembled
    /// correctly. The status and headers are the caller's to read first —
    /// the forensics capture happens before the body is handed over here.
    pub(super) fn new(response: TransportResponse) -> Self {
        Self {
            bytes: response.body,
            buf: Vec::new(),
            pending: VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        }
    }

    /// The raw bytes of the frame just consumed, for the wire tap.
    ///
    /// Drains the accumulator, so a frame is handed back once; with the
    /// feature off every frame is empty and nothing was accumulated.
    pub(super) fn take_frame(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.frame)
    }

    /// Pop the first `\n`-terminated line from the byte buffer and decode it.
    ///
    /// Returns the trimmed line as a `String` if a newline is present,
    /// removing it (plus the newline) from the buffer. Returns `None` if
    /// the buffer does not yet contain a complete line.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if the complete line contains invalid UTF-8.
    /// Split multi-byte sequences are reassembled by this point (buffering is
    /// byte-oriented), so an error indicates genuinely malformed data from
    /// the provider — not a chunk-boundary artifact.
    pub(super) fn take_line(&mut self) -> Result<Option<String>, ApiError> {
        let Some(pos) = self.buf.iter().position(|&b| b == b'\n') else {
            return Ok(None);
        };
        let rest_start = pos.saturating_add(1);
        let line_bytes: Vec<u8> = self.buf.drain(..rest_start).collect();
        let line = String::from_utf8(line_bytes)
            .map_err(|e| ApiError::http(format!("SSE line is not valid UTF-8: {e}")))?;
        #[cfg(feature = "wire-tap")]
        {
            let bare = line.strip_suffix('\n').unwrap_or(&line);
            let bare = bare.strip_suffix('\r').unwrap_or(bare);
            if bare.is_empty() {
                self.frame_done = true;
            } else {
                if self.frame_done {
                    self.frame.clear();
                    self.frame_done = false;
                    self.frame_truncated = false;
                }
                if self.frame_truncated {
                    // A line the bound refused: the rest of this frame is
                    // refused with it, so the host never sees nonadjacent
                    // bytes joined as one frame.
                } else if self.frame.len().saturating_add(line.len()) <= SSE_MAX_BUFFER {
                    self.frame.extend_from_slice(line.as_bytes());
                } else {
                    self.frame_truncated = true;
                }
            }
        }
        Ok(Some(line.trim().to_string()))
    }

    /// Whether the OpenAI-style `[DONE]` sentinel has been read.
    ///
    /// Pure read over [`done_marker_seen`](Self::done_marker_seen); see
    /// that field for why the distinction matters.
    #[cfg(feature = "openai")]
    pub(super) fn done_marker_seen(&self) -> bool {
        self.done_marker_seen
    }

    /// Record that the OpenAI-style `[DONE]` sentinel has been read.
    ///
    /// The OpenAI data reader calls this when it consumes the sentinel;
    /// the flag then serves both the sentinel's `Ok(None)` return and
    /// later [`done_marker_seen`](Self::done_marker_seen) polls.
    #[cfg(feature = "openai")]
    pub(super) fn mark_done_marker_seen(&mut self) {
        self.done_marker_seen = true;
    }

    /// Move the next line of the chunk in hand into the buffer, fetching a
    /// chunk from the HTTP stream when none is in hand.
    ///
    /// A chunk is held aside rather than appended whole, so the bound on
    /// [`buf`](Self::buf) lands on the line in progress: a cassette that
    /// hands a whole recording over as one chunk of short lines is consumed
    /// line by line, while a line that would cross the bound is still
    /// refused. Returns `Ok(Some(()))` when the buffer grew or the chunk
    /// arrived empty, `Ok(None)` at end-of-stream.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if the transport failed or the line in progress
    /// exceeded [`SSE_MAX_BUFFER`].
    pub(super) async fn next_chunk(&mut self) -> Result<Option<()>, ApiError> {
        if self.pending.is_empty() {
            match self.bytes.next().await {
                Some(Ok(chunk)) => self.pending.extend(chunk),
                Some(Err(e)) => return Err(e),
                None => return Ok(None),
            }
        }
        let line_end = self
            .pending
            .iter()
            .position(|&b| b == b'\n')
            .map_or(self.pending.len(), |pos| pos.saturating_add(1));
        self.buf.extend(self.pending.drain(..line_end));
        if self.buf.len() > SSE_MAX_BUFFER {
            return Err(ApiError::http(format!(
                "SSE buffer exceeded {SSE_MAX_BUFFER} bytes"
            )));
        }
        Ok(Some(()))
    }
}

#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_line_invalid_utf8_returns_error() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: vec![0xFF, 0xFE, 0xFD, b'\n'],
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let result = reader.take_line();
        assert!(result.is_err(), "invalid UTF-8 must surface as an error");
    }

    #[tokio::test]
    async fn buffer_overflow_errors_instead_of_growing_unbounded() {
        let big = vec![b'a'; super::SSE_MAX_BUFFER + 1];
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::iter(vec![Ok(big)])),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let err = reader
            .next_chunk()
            .await
            .expect_err("a newline-less oversize chunk must error, not buffer");
        assert!(
            err.to_string().contains("exceeded"),
            "the error names the guard: {err}"
        );
    }

    #[tokio::test]
    async fn a_large_chunk_of_short_lines_is_consumed_one_line_at_a_time() {
        let record = |n: usize| {
            format!(
                "data: {{\"id\":\"chatcmpl-1\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"token {n}\"}}}}]}}\n\n"
            )
        };
        let records = 20_000;
        let mut body = Vec::new();
        for n in 0..records {
            body.extend_from_slice(record(n).as_bytes());
        }
        body.extend_from_slice(b"data: [DONE]\n\n");
        assert!(
            body.len() > SSE_MAX_BUFFER,
            "the recording outsizes the bound: {} bytes",
            body.len()
        );
        let mut reader = SseReader::new(TransportResponse::from_bytes(200, Vec::new(), body));

        let longest = record(records.saturating_sub(1)).len();
        let mut records_read = 0_usize;
        loop {
            while let Some(text) = reader.take_line().expect("every line is UTF-8") {
                if text.is_empty() {
                    continue;
                }
                if records_read < records {
                    assert_eq!(text, record(records_read).trim(), "record {records_read}");
                } else {
                    assert_eq!(text, "data: [DONE]", "the sentinel ends the recording");
                }
                records_read = records_read.saturating_add(1);
            }
            if reader
                .next_chunk()
                .await
                .expect("no line crosses the bound")
                .is_none()
            {
                break;
            }
            assert!(
                reader.buf.len() <= longest,
                "one line at a time, never the chunk: {} bytes buffered",
                reader.buf.len()
            );
        }
        assert_eq!(
            records_read,
            records.saturating_add(1),
            "every record and the sentinel were consumed"
        );
        assert!(reader.buf.is_empty(), "nothing is left buffered");
    }

    #[tokio::test]
    async fn a_complete_line_past_the_bound_is_still_refused() {
        let mut body = vec![b'x'; SSE_MAX_BUFFER + 1];
        body.push(b'\n');
        body.extend_from_slice(b"data: after\n");
        let mut reader = SseReader::new(TransportResponse::from_bytes(200, Vec::new(), body));
        let err = reader
            .next_chunk()
            .await
            .expect_err("a line past the bound is refused, newline notwithstanding");
        assert!(
            err.to_string().contains("exceeded"),
            "the error names the guard: {err}"
        );
    }

    #[tokio::test]
    async fn an_incomplete_line_past_the_bound_is_refused_across_chunks() {
        let stream = futures::stream::iter(vec![Ok(vec![b'x'; SSE_MAX_BUFFER]), Ok(vec![b'x'; 2])]);
        let mut reader = SseReader::new(TransportResponse::from_bytes(200, Vec::new(), Vec::new()));
        reader.bytes = Box::pin(stream);
        assert_eq!(reader.next_chunk().await.unwrap(), Some(()));
        assert!(
            reader.take_line().unwrap().is_none(),
            "a line of exactly the bound is not yet a line"
        );
        let err = reader
            .next_chunk()
            .await
            .expect_err("the same line, two bytes on, is past the bound");
        assert!(
            err.to_string().contains("exceeded"),
            "the error names the guard: {err}"
        );
    }

    #[test]
    fn take_line_valid_utf8_returns_ok() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: b"data: hello\n".to_vec(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        let line = reader.take_line().unwrap().unwrap();
        assert_eq!(line, "data: hello");
    }

    #[tokio::test]
    async fn test_sse_reader_reassembles_utf8_split_across_chunks() {
        let emoji = "😀".as_bytes();
        let mut split: Vec<u8> = b"data: ".to_vec();
        split.extend_from_slice(&emoji[..2]);
        let mut rest: Vec<u8> = emoji[2..].to_vec();
        rest.push(b'\n');
        let mut reader = SseReader::new(TransportResponse::from_bytes(200, Vec::new(), Vec::new()));
        reader.bytes = Box::pin(futures::stream::iter(vec![Ok(split), Ok(rest)]));

        assert_eq!(reader.next_chunk().await.unwrap(), Some(()));
        assert!(
            reader.buf.windows(2).any(|pair| pair == &emoji[..2]),
            "the first half is buffered, not decoded"
        );
        assert!(reader.take_line().unwrap().is_none(), "no line yet");
        assert_eq!(reader.next_chunk().await.unwrap(), Some(()));
        assert_eq!(reader.take_line().unwrap().unwrap(), "data: 😀");
        assert_eq!(
            reader.next_chunk().await.unwrap(),
            None,
            "the body is drained"
        );
    }

    #[cfg(feature = "wire-tap")]
    #[test]
    fn take_frame_hands_back_one_frames_raw_lines_without_the_blank_line() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: b"event: x\ndata: 1\r\n\ndata: 2\n\n".to_vec(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        assert_eq!(reader.take_line().unwrap().unwrap(), "event: x");
        assert_eq!(reader.take_line().unwrap().unwrap(), "data: 1");
        assert_eq!(reader.take_frame(), b"event: x\ndata: 1\r\n".to_vec());
        assert_eq!(reader.take_frame(), Vec::<u8>::new());
        assert_eq!(reader.take_line().unwrap().unwrap(), "");
        assert_eq!(
            reader.take_frame(),
            Vec::<u8>::new(),
            "a taken frame stays taken past its blank line"
        );
        assert_eq!(reader.take_line().unwrap().unwrap(), "data: 2");
        assert_eq!(reader.take_line().unwrap().unwrap(), "");
        assert_eq!(
            reader.take_frame(),
            b"data: 2\n".to_vec(),
            "a frame asked for after its blank line is still whole"
        );
        assert!(
            reader.take_line().unwrap().is_none(),
            "the fixture is drained"
        );
    }

    #[cfg(feature = "wire-tap")]
    #[test]
    fn a_whitespace_only_line_stays_in_the_captured_frame() {
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf: b"data: x\n   \n\n".to_vec(),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        assert_eq!(reader.take_line().unwrap().unwrap(), "data: x");
        assert_eq!(
            reader.take_line().unwrap().unwrap(),
            "",
            "the parser still reads a whitespace-only line as blank"
        );
        assert!(
            !reader.frame_done,
            "but the capture does not end the frame on it"
        );
        assert_eq!(reader.take_line().unwrap().unwrap(), "");
        assert!(reader.frame_done, "the empty line does");
        assert_eq!(
            reader.take_frame(),
            b"data: x\n   \n".to_vec(),
            "the whitespace line is part of the frame the host sees"
        );
    }

    #[cfg(feature = "wire-tap")]
    #[test]
    fn a_frame_stops_growing_at_the_buffer_bound() {
        // Twelve lines of 100 001 bytes — 1 200 012 in all, past the bound —
        // then a small line the bound would admit on its own, the blank line
        // that ends the frame, and a fresh frame after it.
        let line = format!("{}\n", "x".repeat(100_000));
        let buf: Vec<u8> = line
            .repeat(12)
            .into_bytes()
            .into_iter()
            .chain(b"data: {}\n\ndata: next\n\n".iter().copied())
            .collect();
        let mut reader = SseReader {
            bytes: Box::pin(futures::stream::empty()),
            buf,
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "openai")]
            done_marker_seen: false,
            frame: Vec::new(),
            frame_done: false,
            frame_truncated: false,
        };
        for _ in 0..12 {
            assert!(reader.take_line().unwrap().is_some());
        }
        assert!(
            reader.frame.len() <= SSE_MAX_BUFFER,
            "the capture stays inside the bound: {}",
            reader.frame.len()
        );
        assert_eq!(
            reader.frame.len(),
            10 * line.len(),
            "the ten lines that fit whole are kept; the two that would cross the bound are not"
        );
        assert!(reader.frame_truncated, "and the frame knows it was cut");
        assert_eq!(reader.take_line().unwrap().unwrap(), "data: {}");
        assert_eq!(
            reader.frame.len(),
            10 * line.len(),
            "a small line after a refused one is refused too: the host never sees the frame's head joined to a later line's bytes"
        );
        assert_eq!(reader.take_line().unwrap().unwrap(), "");
        let prefix = reader.frame.clone();
        assert_eq!(
            prefix.len(),
            10 * line.len(),
            "the prefix that fit, whole lines only"
        );
        assert_eq!(
            reader.take_frame(),
            prefix,
            "the frame handed over is that prefix"
        );
        assert_eq!(reader.take_line().unwrap().unwrap(), "data: next");
        assert!(!reader.frame_truncated, "the next frame starts clean");
        assert_eq!(reader.take_line().unwrap().unwrap(), "");
        assert_eq!(reader.take_frame(), b"data: next\n".to_vec());
        assert!(reader.buf.is_empty(), "every line was still parsed");
    }
}
