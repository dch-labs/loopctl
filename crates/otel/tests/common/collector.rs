//! A collector on an ephemeral port: reads each OTLP/HTTP export whole,
//! answers it, and reports what arrived — the path, the headers, and the
//! body.
//!
//! Building is not delivering, so the wire-level pins in this crate assert
//! against a listener rather than a mock transport. The listener serves
//! until the process exits: a batch processor may post more than once per
//! signal, and a test takes as many deliveries as it needs, by path.
#![allow(
    dead_code,
    clippy::arithmetic_side_effects,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::missing_panics_doc,
    clippy::panic,
    clippy::unwrap_used
)]

use std::collections::BTreeMap;
use std::io::Read as _;
use std::io::Write as _;
use std::net::TcpListener;
use std::net::TcpStream;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

/// What a collector answers a well-formed export with: an empty
/// `Export*ServiceResponse` is a valid protobuf body.
pub const OK: &[u8] = b"HTTP/1.1 200 OK\r\ncontent-type: application/x-protobuf\r\n\
                    content-length: 0\r\nconnection: close\r\n\r\n";

/// A stalled connection must end a test with an assertion, not a hang.
pub const READ_TIMEOUT: Duration = Duration::from_secs(15);

/// One export the collector received.
#[derive(Clone, Debug)]
pub struct Delivery {
    /// The request target, which is where the signal was delivered.
    pub path: String,
    /// The request headers by lowercased name — the way a server reads them
    /// — with their values verbatim.
    pub headers: BTreeMap<String, String>,
    /// The request body, which is the encoded payload as it went on the wire.
    pub body: Vec<u8>,
}

/// Answer export requests on an ephemeral port, reporting each delivered
/// request; the base URL it returns carries no signal path.
pub fn spawn_collector() -> (String, mpsc::Receiver<Delivery>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port binds");
    // The exporter rejects a schemeless endpoint, so the base is a URL: a
    // listener address and the `http` scheme OTLP/HTTP speaks.
    let addr = listener.local_addr().expect("a bound address");
    let base = format!("http://{addr}");
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else { return };
            if serve(stream, &sender).is_none() {
                return;
            }
        }
    });
    (base, receiver)
}

/// The next delivery posted to `path`, holding every other delivery in
/// `unclaimed` for the pin that waits on it.
///
/// Panics when nothing for `path` arrives within [`READ_TIMEOUT`], naming
/// what did arrive, so a missing signal reads as a missing signal.
pub fn take_path(
    receiver: &mpsc::Receiver<Delivery>,
    unclaimed: &mut Vec<Delivery>,
    path: &str,
) -> Delivery {
    if let Some(at) = unclaimed.iter().position(|delivery| delivery.path == path) {
        return unclaimed.remove(at);
    }
    loop {
        match receiver.recv_timeout(READ_TIMEOUT) {
            Ok(delivery) if delivery.path == path => return delivery,
            Ok(delivery) => unclaimed.push(delivery),
            Err(err) => panic!(
                "no {path} delivery reached the collector within {READ_TIMEOUT:?} of read \
                 timeout ({err}); arrived instead: {:?}",
                unclaimed
                    .iter()
                    .map(|delivery| delivery.path.as_str())
                    .collect::<Vec<_>>()
            ),
        }
    }
}

/// Read one request, answer it, and hand back what it delivered.
///
/// The declared body is drained before the reply goes out: answering while a
/// request body is still in flight makes the client see a reset connection
/// and report a send failure where there was a delivery.
fn serve(mut stream: TcpStream, sender: &mpsc::Sender<Delivery>) -> Option<Delivery> {
    stream
        .set_read_timeout(Some(READ_TIMEOUT))
        .expect("a read timeout is settable");
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0_u8; 8192];
    let mut needed = usize::MAX;
    while buf.len() < needed {
        let Ok(read) = stream.read(&mut chunk) else {
            return None;
        };
        if read == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..read]);
        if needed == usize::MAX
            && let Some(head) = head_end(&buf)
        {
            needed = head + 4 + declared_body(&buf[..head]);
        }
    }
    let head_end = head_end(&buf)?;
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.lines();
    let request_line = lines.next()?.to_string();
    let path = request_line.split_whitespace().nth(1)?.to_string();
    let headers = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_string()))
        .collect();
    // Whatever followed the head is the encoded payload. OTLP/HTTP ships it
    // uncompressed by default, so a resource attribute reads out of it raw.
    let body = buf
        .get(head_end + 4..)
        .map_or_else(Vec::new, <[u8]>::to_vec);
    if stream.write_all(OK).is_err() || stream.flush().is_err() {
        return None;
    }
    let delivery = Delivery {
        path,
        headers,
        body,
    };
    if sender.send(delivery.clone()).is_err() {
        return None;
    }
    Some(delivery)
}

/// Where the request head ends, as the byte offset of its terminator.
fn head_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|window| window == b"\r\n\r\n")
}

/// The `content-length` a head declares; zero when it declares none.
fn declared_body(head: &[u8]) -> usize {
    let text = String::from_utf8_lossy(head).into_owned();
    for line in text.lines().skip(1) {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            return value.trim().parse().unwrap_or(0);
        }
    }
    0
}
