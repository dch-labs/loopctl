//! Compaction-immune attachments: data the agent pins so it survives any
//! compactor with zero loss.
//!
//! An attachment never enters the machine-owned conversation at all. It
//! renders into one consolidated [`User`](crate::message::Role::User)
//! message that rides every outbound request as per-turn transient
//! context — the same path context contributors and memory transients
//! ride — so no compactor (truncating, summarizing, or chained) can
//! even see it, let alone drop or distort it. Zero loss holds by
//! construction, not by a preservation pass running everywhere.
//!
//! Because the rendered parts re-ride each request fresh from the
//! [`AttachmentStore`], an attachment updated between turns reflects its
//! latest state on the next request, and a deterministic
//! [`render`](Attachment::render) keeps the request prefix byte-stable
//! across turns — the property provider-side prompt caching depends on.
//! The token cost of pinned content is counted in the per-turn payload
//! estimate like any transient: an attachment that pushes the payload
//! over the line defers the turn to compaction exactly like a
//! contributor. One larger than the provider will serve at all is
//! beyond any compactor's help — attachments never enter the history a
//! pass shrinks — so the outcome is provider-dependent: a permissive
//! provider keeps serving the deferred turns, while a rejecting
//! provider drives the turn through the salvage retry into the run's
//! [`ContextExceeded`](crate::error::LoopError::ContextExceeded) death,
//! the same death any oversized payload dies. `FileAttachment`'s
//! 8 `KiB` ceiling is the default guard against pinning the whole
//! window (for a small-model host, pinning the todo list is the
//! cheap alternative to re-reading history — reason about the budget
//! with the render forms below).

use std::sync::{Arc, OnceLock};

use crate::error::LoopError;
use crate::message::{DocumentMediaType, DocumentSource, Message, MessagePart, Role};

/// The ceiling on a [`FileAttachment`]'s inline contents in its rendered
/// form, in bytes.
///
/// Bounds the window cost of a pinned file: contents past the ceiling
/// render truncated with a byte-count footer, so a host that pins a huge
/// file cannot silently pin the whole window. The ceiling is the default
/// — `truncate = false` renders verbatim at the caller's risk.
pub const FILE_CONTENTS_LIMIT_BYTES: usize = 8 * 1024;

/// The ceiling on a [`DocumentAttachment`]'s bytes, in bytes.
///
/// The largest PDF a host may pin into context through
/// [`DocumentAttachment::new`] without naming a larger cap of its own —
/// the order of the largest document the providers that read documents
/// accept, so a file past it is refused by name on its length alone,
/// before its bytes are copied into every request turn after turn.
pub const MAX_DOCUMENT_BYTES: usize = 20 * 1024 * 1024;

/// What kind of attachment this is.
///
/// Drives the within-message ordering of
/// [`AttachmentStore::render_all`] (the most durable context leads and
/// the most volatile trails) and lets telemetry describe the pinned set
/// without inspecting content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AttachmentKind {
    /// A file's contents or path pinned by the user or agent.
    ///
    /// The most volatile of the durable kinds: the agent or host
    /// re-pins it as the session's file focus moves.
    File,

    /// A fact pulled from memory that must stay visible.
    ///
    /// Leads the consolidated message — the most durable context
    /// reads first.
    Memory,

    /// A document's bytes, pinned for a model that reads documents.
    ///
    /// Durable the way a host's pinned file is durable, and steadier
    /// than the agent's file focus: it rides after the memories and
    /// ahead of the files, so the heavier part follows the facts it
    /// elaborates and the volatile paths still trail it. The OpenAI,
    /// Anthropic and Gemini clients carry the part to the wire and Bedrock
    /// refuses it by name; `loopctl::loaders` is the path that reaches a
    /// model as text.
    Document,

    /// The live task list.
    ///
    /// Trails the consolidated message — the most volatile kind
    /// reads last.
    Todo,
}

/// The re-injection precedence of a kind: memories lead, documents
/// follow, then files, and the live todo list trails.
///
/// [`render_all`](AttachmentStore::render_all) sorts by this rank with
/// a stable sort, so pins made earlier keep their lead within a kind.
fn kind_precedence(kind: AttachmentKind) -> u8 {
    match kind {
        AttachmentKind::Memory => 0,
        AttachmentKind::Document => 1,
        AttachmentKind::File => 2,
        AttachmentKind::Todo => 3,
    }
}

/// A value that renders into a [`MessagePart`] and is immune to
/// compaction.
///
/// Implementations must be cheap to clone (they live in an
/// [`AttachmentStore`] the engine reads at every request build) and
/// deterministic in their rendered form. The trait is object-safe for
/// use as `Arc<dyn Attachment>`.
///
/// # Contract
///
/// - [`render`](Attachment::render) must produce a stable part for a
///   given attachment state (same state ⇒ same part) — this is what
///   keeps the request prefix byte-stable and provider-side prompt
///   caching hitting.
/// - [`id`](Attachment::id) must be unique within a store; pinning an
///   attachment whose `id` matches one already stored replaces it in
///   place, which is the update path for a mutable attachment such as
///   the todo list.
/// - [`render`](Attachment::render) must return a
///   [`Text`](crate::message::MessagePart::Text) part — or, for a
///   [`DocumentAttachment`], a
///   [`Document`](crate::message::MessagePart::Document) part. The
///   consolidated ride packs every part into one user message ahead of
///   the prompt; a text-only ride is the exact shape the request
///   builder's adjacent-user-text coalescing folds for providers that
///   document alternating roles, while a ride carrying a document is no
///   longer all-text and stays its own message beside the prompt — the
///   request builder does not coalesce it.
/// - [`render`](Attachment::render) must return the same part for the
///   same state and change nothing an outside reader can see; it takes
///   `&self`, so the only state it may touch is interior — a
///   `OnceLock` memoizing a pure encoding, say — never the fields.
pub trait Attachment: Send + Sync {
    /// Stable unique identifier for deduplication in the store.
    ///
    /// Two attachments with equal `id`s are the same attachment; the
    /// store keeps the newest. Convention: `"{kind}:{slug}"` — e.g.
    /// `"file:src/main.rs"`, `"memory:auth-design"`, `"todo:session"`.
    fn id(&self) -> String;

    /// Which kind of attachment this is.
    ///
    /// Drives the within-message ordering of the consolidated render
    /// and lets hosts describe the pinned set without its content.
    fn kind(&self) -> AttachmentKind;

    /// Render into the [`MessagePart`] that represents this attachment
    /// on every request. Called fresh each turn, so it must be
    /// deterministic.
    fn render(&self) -> MessagePart;
}

/// A file pinned to the context so its contents or path survive
/// compaction.
///
/// Renders as a text part with a header naming the path, so the model
/// always knows which file this is:
///
/// ```text
/// [Attached file: src/main.rs]
/// <file contents, or a note that only the path is pinned>
/// ```
#[derive(Debug, Clone)]
pub struct FileAttachment {
    /// Path as given by the caller; need not exist on disk for a
    /// path-only pin.
    pub path: String,

    /// Optional inline contents. `None` pins the path only — the agent
    /// knows the file matters and can re-read it; the *path* is what
    /// must survive.
    pub contents: Option<String>,

    /// Whether to truncate contents past
    /// [`FILE_CONTENTS_LIMIT_BYTES`] in the rendered form. Default
    /// `true`; `false` renders verbatim at the caller's risk.
    pub truncate: bool,
}

impl FileAttachment {
    /// Pin a file's path without inlining its contents.
    ///
    /// The rendered form carries the header and a path-only note; the
    /// agent re-reads the file when it needs the contents.
    pub fn path_only(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            contents: None,
            truncate: true,
        }
    }

    /// Pin a file's path with its contents inlined.
    ///
    /// The rendered form carries the header and the contents, truncated
    /// past [`FILE_CONTENTS_LIMIT_BYTES`] with a byte-count footer
    /// unless `truncate` is turned off after construction.
    pub fn inline(path: impl Into<String>, contents: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            contents: Some(contents.into()),
            truncate: true,
        }
    }
}

impl Attachment for FileAttachment {
    fn id(&self) -> String {
        format!("file:{}", self.path)
    }

    fn kind(&self) -> AttachmentKind {
        AttachmentKind::File
    }

    fn render(&self) -> MessagePart {
        let mut text = format!("[Attached file: {}]", self.path);
        match &self.contents {
            None => {
                text.push_str(
                    "\n\n(path pinned; contents not inlined — \
                               read the file when its contents matter)",
                );
            }
            Some(contents) => {
                text.push_str("\n\n");
                if self.truncate && contents.len() > FILE_CONTENTS_LIMIT_BYTES {
                    text.push_str(&truncated_contents(contents));
                } else {
                    text.push_str(contents);
                }
            }
        }
        MessagePart::text(text)
    }
}

/// Render the inlined-contents body of a file over the truncation
/// ceiling.
///
/// Takes the largest `char`-boundary prefix at or under
/// [`FILE_CONTENTS_LIMIT_BYTES`] — a cut mid-codepoint would corrupt
/// the rendered text — and appends the footer naming the full byte
/// count, so the model knows what it is not seeing.
fn truncated_contents(contents: &str) -> String {
    format!(
        "{}\n\n… (truncated, {} bytes total)",
        &contents[..contents.floor_char_boundary(FILE_CONTENTS_LIMIT_BYTES)],
        contents.len()
    )
}

/// A document's bytes pinned into context as a
/// [`Document`](MessagePart::Document) part, for a model that reads
/// documents.
///
/// The bytes ride every request as standard base64 under the document's
/// title, for a model that reads documents rather than a text rendering
/// of them. The OpenAI, Anthropic and Gemini clients carry the part to
/// the wire — a `file` part, a `document` block, an `inlineData` — and
/// Bedrock refuses it with a configuration error naming the wire, before
/// any bytes leave; a model without the modality reads the text path,
/// `loopctl::loaders`, instead. Pinned through
/// [`new`](Self::new), which enforces a byte cap so a host cannot pin a
/// file the wire would reject turn after turn, or through
/// [`from_bytes`](Self::from_bytes) under the `pdf` feature, which also
/// checks that the bytes are a readable, unlocked PDF first. The
/// rendered form is computed once and reused, so the ride stays
/// byte-stable for provider-side prompt caching.
///
/// # Example
///
/// ```
/// use loopctl::attachment::{Attachment, AttachmentKind, DocumentAttachment, MAX_DOCUMENT_BYTES};
///
/// let document = DocumentAttachment::new("docs/report.pdf", b"%PDF-1.5".to_vec(), MAX_DOCUMENT_BYTES)
///     .expect("within the cap");
/// assert_eq!(document.kind(), AttachmentKind::Document);
/// assert_eq!(document.title, "report.pdf");
/// ```
#[derive(Debug, Clone)]
pub struct DocumentAttachment {
    /// The path the host named the bytes by; need not exist on disk.
    ///
    /// Names the attachment's [`id`](Attachment::id) and, in an error
    /// from the constructors, the file that was refused.
    pub path: String,

    /// The document's bytes, verbatim, behind [`bytes`](Self::bytes).
    ///
    /// Private because the rendered base64 is cached on first render: a
    /// host able to swap the bytes afterwards would keep rendering the
    /// old ones. To pin different bytes, construct a new attachment — the
    /// store replaces it in place under the same
    /// [`id`](Attachment::id). Shared rather than copied on clone.
    bytes: Arc<[u8]>,

    /// The title the rendered part carries: the path's file name.
    ///
    /// What a document-reading model is told the document is called:
    /// the part after the last `/` or `\`, read the same way on every
    /// platform since a host may name a document by a path written
    /// elsewhere; the whole path when it has no separator.
    pub title: String,

    /// The rendered base64 of [`bytes`](Self::bytes), encoded on first
    /// render.
    ///
    /// Held beside the raw bytes so the ride is encoded once rather than
    /// at every turn; the encoding is a pure function of the bytes, so
    /// the cached value never disagrees with them.
    data: OnceLock<String>,
}

impl DocumentAttachment {
    /// Pin `bytes` as a document named by `path`, under a byte cap.
    ///
    /// The cap is the host's: [`MAX_DOCUMENT_BYTES`] unless it names a
    /// tighter or looser one. A document at or under the cap is pinned
    /// whether or not it is a readable PDF — this constructor is
    /// feature-less; [`from_bytes`](Self::from_bytes) under the `pdf`
    /// feature is the one that reads the bytes first.
    ///
    /// # Errors
    ///
    /// [`LoopError::InvalidInput`] naming the path, the byte count, and
    /// the cap when `bytes` is over `max_bytes`.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::attachment::{DocumentAttachment, MAX_DOCUMENT_BYTES};
    ///
    /// let document = DocumentAttachment::new("spec.pdf", b"%PDF-1.5".to_vec(), MAX_DOCUMENT_BYTES)
    ///     .expect("within the cap");
    /// assert_eq!(document.title, "spec.pdf");
    /// assert!(DocumentAttachment::new("big.pdf", vec![0; 9], 8).is_err(), "over the cap");
    /// ```
    pub fn new(
        path: impl Into<String>,
        bytes: Vec<u8>,
        max_bytes: usize,
    ) -> Result<Self, LoopError> {
        let path = path.into();
        require_within_cap(&path, bytes.len(), max_bytes)?;
        let title = path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(path.as_str())
            .to_string();
        Ok(Self {
            path,
            bytes: Arc::from(bytes),
            title,
            data: OnceLock::new(),
        })
    }

    /// Pin `bytes` as a document after reading them as a PDF.
    ///
    /// The same cap as [`new`](Self::new), checked first, and then the
    /// bytes go through `PdfLoader`: a file that is not a readable,
    /// unlocked PDF with at most a hundred pages is refused by name, so
    /// a pinned document is one a document-reading model can open.
    ///
    /// # Errors
    ///
    /// [`LoopError::InvalidInput`] naming the path and the fault: over
    /// the cap, not a readable PDF, locked behind a password, or
    /// without a page.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::attachment::{DocumentAttachment, MAX_DOCUMENT_BYTES};
    ///
    /// let error = DocumentAttachment::from_bytes("notes.pdf", b"not a pdf".to_vec(), MAX_DOCUMENT_BYTES)
    ///     .expect_err("read first, pin second");
    /// assert!(error.to_string().contains("not a readable PDF"));
    /// ```
    #[cfg(feature = "pdf")]
    pub fn from_bytes(
        path: impl Into<String>,
        bytes: Vec<u8>,
        max_bytes: usize,
    ) -> Result<Self, LoopError> {
        let path = path.into();
        require_within_cap(&path, bytes.len(), max_bytes)?;
        let document = Self::new(path, bytes.clone(), max_bytes)?;
        crate::loaders::Loader::load(
            &crate::loaders::pdf::PdfLoader::default(),
            bytes,
            &document.path,
        )?;
        Ok(document)
    }

    /// The pinned bytes, verbatim.
    ///
    /// Read-only: the rendered base64 is cached, so the bytes a host
    /// reads here are exactly the ones every render encodes. Shared
    /// across clones, so the read copies nothing.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::attachment::DocumentAttachment;
    ///
    /// let document = DocumentAttachment::new("spec.pdf", b"%PDF-1.5".to_vec(), 100)
    ///     .expect("within the cap");
    /// assert_eq!(document.bytes(), b"%PDF-1.5");
    /// ```
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The rendered base64 of the bytes, encoded on first use.
    ///
    /// Every render reads the same cached string, which is what keeps a
    /// pinned document's part byte-stable across turns.
    fn data(&self) -> &str {
        self.data.get_or_init(|| standard_base64(&self.bytes))
    }
}

/// Refuse a byte count over the cap, naming the path it belongs to.
///
/// Spelled once so every constructor checks the cap before it copies
/// the bytes: an over-cap file is refused on its length alone, never
/// after an allocation sized to it.
///
/// # Errors
///
/// [`LoopError::InvalidInput`] naming the path, the byte count, and the
/// cap when `len` is over `max_bytes`.
fn require_within_cap(path: &str, len: usize, max_bytes: usize) -> Result<(), LoopError> {
    if len > max_bytes {
        return Err(LoopError::InvalidInput(format!(
            "{path}: {len} bytes, over the document cap of {max_bytes} bytes"
        )));
    }
    Ok(())
}

impl Attachment for DocumentAttachment {
    fn id(&self) -> String {
        format!("document:{}", self.path)
    }

    fn kind(&self) -> AttachmentKind {
        AttachmentKind::Document
    }

    fn render(&self) -> MessagePart {
        MessagePart::Document {
            source: DocumentSource {
                data: self.data().to_string(),
            },
            media_type: DocumentMediaType::Pdf,
            title: Some(self.title.clone()),
        }
    }
}

/// `bytes` in standard base64 with padding, as the `base64` crate's
/// standard engine spells it.
///
/// Spelled here so a document attachment renders without the `base64`
/// crate, which is optional: the pin is feature-less, and only the
/// loader that validates one needs the dependency. Pinned against the
/// crate's own encoding under the `pdf` feature.
fn standard_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3).saturating_mul(4));
    for chunk in bytes.chunks(3) {
        let [b0, b1, b2] = [chunk.first(), chunk.get(1), chunk.get(2)]
            .map(|byte| byte.map_or(0, |byte| u32::from(*byte)));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        let digits = [
            ALPHABET.get((triple >> 18) as usize),
            ALPHABET.get(((triple >> 12) & 0x3f) as usize),
            ALPHABET.get(((triple >> 6) & 0x3f) as usize),
            ALPHABET.get((triple & 0x3f) as usize),
        ];
        for (index, digit) in digits.into_iter().enumerate() {
            let carried = index < chunk.len().saturating_add(1);
            match digit {
                Some(letter) if carried => out.push(char::from(*letter)),
                _ => out.push('='),
            }
        }
    }
    out
}

/// A memory-derived fact that must remain visible across compaction.
///
/// Typically produced from a memory-retrieval hit the agent deems
/// load-bearing, then pinned so a later compaction cannot summarise it
/// away. Renders as a text part:
///
/// ```text
/// [Pinned memory: auth-design]
/// Use Argon2id with the parameters from RFC 9106; do not use bcrypt.
/// ```
#[derive(Debug, Clone)]
pub struct MemoryAttachment {
    /// Slug identifying the memory; becomes part of the
    /// [`id`](Attachment::id).
    ///
    /// Two pins under one slug are one attachment — the newer replaces
    /// the older in place.
    pub slug: String,

    /// The memory text, verbatim.
    ///
    /// Rendered unchanged under the slug header; no summarisation ever
    /// touches it.
    pub memory: String,
}

impl MemoryAttachment {
    /// Pin a memory fact under its slug.
    ///
    /// The memory text rides every request verbatim under the slug
    /// header.
    pub fn new(slug: impl Into<String>, memory: impl Into<String>) -> Self {
        Self {
            slug: slug.into(),
            memory: memory.into(),
        }
    }
}

impl Attachment for MemoryAttachment {
    fn id(&self) -> String {
        format!("memory:{}", self.slug)
    }

    fn kind(&self) -> AttachmentKind {
        AttachmentKind::Memory
    }

    fn render(&self) -> MessagePart {
        MessagePart::text(format!("[Pinned memory: {}]\n\n{}", self.slug, self.memory))
    }
}

/// The live task list.
///
/// Renders as a text part with a checklist so the model re-enters the
/// session seeing exactly what is done and what is pending:
///
/// ```text
/// [Todo list]
/// - [x] read compact.rs
/// - [ ] wire the attachments system
/// ```
#[derive(Debug, Clone)]
pub struct TodoAttachment {
    /// Ordered items; the `completed` flags render as `[x]` / `[ ]`.
    ///
    /// The order is the render order — the model reads the list top
    /// to bottom.
    pub items: Vec<TodoItem>,
}

impl TodoAttachment {
    /// Pin the task list with its items in order.
    ///
    /// One live list per session: the fixed `todo:session` id means a
    /// later pin replaces this one in place.
    #[must_use]
    pub fn new(items: Vec<TodoItem>) -> Self {
        Self { items }
    }
}

impl Attachment for TodoAttachment {
    fn id(&self) -> String {
        "todo:session".to_string()
    }

    fn kind(&self) -> AttachmentKind {
        AttachmentKind::Todo
    }

    fn render(&self) -> MessagePart {
        let mut text = String::from("[Todo list]");
        for item in &self.items {
            text.push_str(if item.completed {
                "\n- [x] "
            } else {
                "\n- [ ] "
            });
            text.push_str(&item.text);
        }
        MessagePart::text(text)
    }
}

/// One entry in a [`TodoAttachment`].
///
/// Pure data: the text and its done flag, rendered in list order.
#[derive(Debug, Clone)]
pub struct TodoItem {
    /// The item's text as shown in the checklist.
    ///
    /// Rendered verbatim after the checkbox marker.
    pub text: String,

    /// Whether the item is done; renders as `[x]` versus `[ ]`.
    ///
    /// The one field a mid-session update flips.
    pub completed: bool,
}

impl TodoItem {
    /// One checklist entry.
    ///
    /// Shorthand for the struct literal with the same field order.
    pub fn new(text: impl Into<String>, completed: bool) -> Self {
        Self {
            text: text.into(),
            completed,
        }
    }
}

/// Holds the set of active attachments and renders them for the
/// per-turn request.
///
/// Owned by the engine alongside the machine-owned conversation;
/// insertion order is preserved so the rendered form is deterministic.
#[derive(Clone, Default)]
pub struct AttachmentStore {
    /// Insertion-ordered attachments, deduped by
    /// [`id`](Attachment::id).
    attachments: Vec<std::sync::Arc<dyn Attachment>>,
}

impl AttachmentStore {
    /// An empty store.
    ///
    /// A fresh loop starts here; an empty store builds no message, so
    /// requests stay byte-identical to an attachments-unaware loop.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of pinned attachments.
    ///
    /// After dedupe by [`id`](Attachment::id) — a re-pin does not
    /// grow the store.
    #[must_use]
    pub fn len(&self) -> usize {
        self.attachments.len()
    }

    /// Whether no attachments are pinned.
    ///
    /// The consolidated message is built only when this is `false`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.attachments.is_empty()
    }

    /// Pin an attachment, replacing the one already stored under the
    /// same [`id`](Attachment::id) in place.
    ///
    /// Replacement preserves the original insertion position, so the
    /// rendered order of an updated attachment does not move — the
    /// update path for a mutable attachment such as the todo list.
    pub fn insert(&mut self, attachment: std::sync::Arc<dyn Attachment>) {
        let id = attachment.id();
        if let Some(slot) = self.attachments.iter_mut().find(|stored| stored.id() == id) {
            *slot = attachment;
        } else {
            self.attachments.push(attachment);
        }
    }

    /// Unpin the attachment with this [`id`](Attachment::id).
    ///
    /// Returns whether an attachment was removed; an unknown `id` is a
    /// no-op returning `false`.
    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.attachments.len();
        self.attachments.retain(|stored| stored.id() != id);
        before != self.attachments.len()
    }

    /// Whether an attachment with this [`id`](Attachment::id) is
    /// pinned.
    #[must_use]
    pub fn contains(&self, id: &str) -> bool {
        self.attachments.iter().any(|stored| stored.id() == id)
    }

    /// The pinned attachments in insertion order.
    ///
    /// The raw store view; [`render_all`](Self::render_all) is the
    /// ordered render.
    #[must_use]
    pub fn attachments(&self) -> &[std::sync::Arc<dyn Attachment>] {
        &self.attachments
    }

    /// Render every attachment to its [`MessagePart`], most durable
    /// kind first.
    ///
    /// Ordering is kind precedence — [`Memory`](AttachmentKind::Memory),
    /// then [`Document`](AttachmentKind::Document), then
    /// [`File`](AttachmentKind::File), then
    /// [`Todo`](AttachmentKind::Todo) — with insertion order preserved
    /// within a kind, so the pinned context the model reads first is
    /// the least volatile.
    #[must_use]
    pub fn render_all(&self) -> Vec<MessagePart> {
        let mut ordered = self.attachments.clone();
        ordered.sort_by_key(|stored| kind_precedence(stored.kind()));
        ordered.iter().map(|stored| stored.render()).collect()
    }

    /// The consolidated message every outbound request carries ahead of
    /// the conversation, or `None` when nothing is pinned.
    ///
    /// One [`User`](Role::User) message holding every attachment's
    /// rendered part in [`render_all`](Self::render_all) order; a loop
    /// with no attachments builds no message at all, so its requests
    /// stay byte-identical to a loop that has never heard of
    /// attachments.
    ///
    /// Records the pinned set as telemetry on its way out — see
    /// [`record_pinned_telemetry`](Self::record_pinned_telemetry).
    #[must_use]
    pub fn consolidated_message(&self) -> Option<Message> {
        self.record_pinned_telemetry();
        if self.attachments.is_empty() {
            return None;
        }
        Some(Message::new(Role::User, self.render_all()))
    }

    /// Record the pinned set, one reading per [`AttachmentKind`].
    ///
    /// `loopctl.attachments.count` is a gauge: how many attachments of
    /// that kind are pinned *now*. `loopctl.attachments.tokens_estimate`
    /// is a histogram of those same pinned attachments' rendered size in
    /// estimated tokens — the shared heuristic, not a billed count. Both
    /// are recorded where the set becomes a request (this store's own
    /// consolidation seam) rather than at each pin, so a gauge read never
    /// counts a pin that a later replacement made stale, and the histogram
    /// samples the set that is actually being carried. Every kind is read at
    /// every consolidation, an empty kind as zero: the count says what is
    /// pinned *now*, so removing the last attachment of a kind takes its
    /// series to 0 instead of leaving it at its old height. The histogram has
    /// no empty sample to take, so an empty kind records no tokens estimate.
    pub fn record_pinned_telemetry(&self) {
        for (kind, kind_label) in [
            (AttachmentKind::Memory, "memory"),
            (AttachmentKind::Document, "document"),
            (AttachmentKind::File, "file"),
            (AttachmentKind::Todo, "todo"),
        ] {
            let pinned: Vec<std::sync::Arc<dyn Attachment>> = self
                .attachments
                .iter()
                .filter(|stored| stored.kind() == kind)
                .cloned()
                .collect();
            tracing::debug!(
                target: "loopctl::metrics",
                metric = "loopctl.attachments.count",
                kind = kind_label,
                value = i64::try_from(pinned.len()).unwrap_or(i64::MAX),
                "attachments of this kind pinned to every request"
            );
            if pinned.is_empty() {
                continue;
            }
            let parts: Vec<MessagePart> = pinned.iter().map(|stored| stored.render()).collect();
            let tokens = crate::compact::CompactionOutcome::estimate_tokens(&[Message::new(
                Role::User,
                parts,
            )]);
            tracing::debug!(
                target: "loopctl::metrics",
                metric = "loopctl.attachments.tokens_estimate",
                kind = kind_label,
                tokens_estimate = i64::try_from(tokens).unwrap_or(i64::MAX),
                "estimated tokens this kind's pinned set carries"
            );
        }
    }

    /// Record what this turn carried past the compaction boundary.
    ///
    /// Attachments never enter history, so the consolidated message built
    /// per turn *is* the seam where the pinned set crosses compaction —
    /// after a pass has emptied the history, what remains of the context
    /// is exactly this. `carried_count` counts the attachments that rode
    /// the message; `carried_bytes` sums their rendered length in bytes,
    /// the payload the pass could not take.
    pub fn record_carried_telemetry(&self) {
        if self.attachments.is_empty() {
            return;
        }
        let bytes: u64 = self
            .render_all()
            .iter()
            .map(|part| match part {
                MessagePart::Text { text } | MessagePart::Thinking { text, .. } => {
                    u64::try_from(text.len()).unwrap_or(u64::MAX)
                }
                other => serde_json::to_string(other)
                    .map_or(0, |json| u64::try_from(json.len()).unwrap_or(u64::MAX)),
            })
            .sum();
        tracing::debug!(
            target: "loopctl::metrics",
            metric = "loopctl.compaction.attachments.carried_count",
            carried_count = i64::try_from(self.attachments.len()).unwrap_or(i64::MAX),
            "attachments carried past the compaction boundary this turn"
        );
        tracing::debug!(
            target: "loopctl::metrics",
            metric = "loopctl.compaction.attachments.carried_bytes",
            carried_bytes = i64::try_from(bytes).unwrap_or(i64::MAX),
            "rendered bytes carried past the compaction boundary this turn"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn path_only_file_renders_the_header_and_a_note() {
        let part = FileAttachment::path_only("src/main.rs").render();
        let text = match &part {
            MessagePart::Text { text } => text.as_str(),
            _ => panic!("a file attachment renders a text part"),
        };
        assert!(
            text.starts_with("[Attached file: src/main.rs]\n\n"),
            "the header names the path: {text}"
        );
        assert!(
            text.contains("path pinned"),
            "the path-only body states that only the path is pinned: {text}"
        );
    }

    #[test]
    fn inline_file_contents_render_verbatim_under_the_ceiling() {
        let attachment = FileAttachment::inline("notes.txt", "keep this");
        let text = rendered_text(&attachment);
        assert_eq!(
            text, "[Attached file: notes.txt]\n\nkeep this",
            "inline contents render header plus body verbatim"
        );
    }

    #[test]
    fn oversized_contents_truncate_at_the_ceiling_with_a_byte_footer() {
        let body = "a".repeat(FILE_CONTENTS_LIMIT_BYTES + 40);
        let attachment = FileAttachment::inline("big.log", body);
        let text = rendered_text(&attachment);
        assert!(
            text.ends_with(&format!(
                "\n\n… (truncated, {} bytes total)",
                FILE_CONTENTS_LIMIT_BYTES + 40
            )),
            "the footer names the full byte count: …{}",
            text.chars().rev().take(60).collect::<String>()
        );
        let rendered_body = text
            .strip_prefix("[Attached file: big.log]\n\n")
            .unwrap_or_default();
        assert_eq!(
            rendered_body.len(),
            FILE_CONTENTS_LIMIT_BYTES + "\n\n… (truncated, 8232 bytes total)".len(),
            "the body is the ceiling-sized cut plus the footer — nothing more"
        );
    }

    #[test]
    fn a_truncation_cut_lands_on_a_char_boundary() {
        let mut body = String::from("x");
        body.push_str(&"é".repeat(4_100));
        let attachment = FileAttachment::inline("accents.txt", body);
        let text = rendered_text(&attachment);
        let cut = text
            .strip_prefix("[Attached file: accents.txt]\n\n")
            .unwrap_or_default();
        let footer_at = cut.find("\n\n… (truncated,").unwrap_or_default();
        let carried = &cut[..footer_at];
        assert_eq!(
            carried.len(),
            FILE_CONTENTS_LIMIT_BYTES - 1,
            "byte {} falls inside an é, so the largest boundary at or under \
             the ceiling is {} — the cut length itself is the oracle",
            FILE_CONTENTS_LIMIT_BYTES,
            FILE_CONTENTS_LIMIT_BYTES - 1
        );
        assert!(
            cut.is_char_boundary(footer_at)
                && cut.ends_with(&format!("\n\n… (truncated, {} bytes total)", 1 + 2 * 4_100)),
            "the footer names the full byte count: {cut}"
        );
    }

    #[test]
    fn contents_exactly_at_the_ceiling_render_verbatim() {
        let body = "y".repeat(FILE_CONTENTS_LIMIT_BYTES);
        let attachment = FileAttachment::inline("exact.log", body.clone());
        let text = rendered_text(&attachment);
        assert_eq!(
            text,
            format!("[Attached file: exact.log]\n\n{body}"),
            "a body exactly at the ceiling is not truncated"
        );
    }

    #[test]
    fn truncate_off_renders_verbatim_over_the_ceiling() {
        let body = "z".repeat(FILE_CONTENTS_LIMIT_BYTES + 40);
        let attachment = FileAttachment {
            truncate: false,
            ..FileAttachment::inline("raw.log", body.clone())
        };
        let text = rendered_text(&attachment);
        assert_eq!(
            text,
            format!("[Attached file: raw.log]\n\n{body}"),
            "truncate = false renders the whole body at the caller's risk"
        );
    }

    #[test]
    fn memory_renders_its_slug_header_and_text_verbatim() {
        let attachment = MemoryAttachment::new("auth-design", "Use Argon2id; do not use bcrypt.");
        let text = rendered_text(&attachment);
        assert_eq!(
            text, "[Pinned memory: auth-design]\n\nUse Argon2id; do not use bcrypt.",
            "the memory body rides verbatim under the slug header"
        );
    }

    #[test]
    fn todo_items_render_as_an_ordered_checklist() {
        let attachment = TodoAttachment::new(vec![
            TodoItem::new("read compact.rs", true),
            TodoItem::new("wire the attachments system", false),
        ]);
        let text = rendered_text(&attachment);
        assert_eq!(
            text, "[Todo list]\n- [x] read compact.rs\n- [ ] wire the attachments system",
            "completed and pending items render in order"
        );
    }

    #[test]
    fn an_empty_todo_list_renders_its_header_alone() {
        let attachment = TodoAttachment::new(Vec::new());
        let text = rendered_text(&attachment);
        assert_eq!(text, "[Todo list]", "the header survives an empty list");
    }

    #[test]
    fn ids_follow_the_kind_colon_slug_convention() {
        assert_eq!(
            FileAttachment::path_only("src/main.rs").id(),
            "file:src/main.rs",
            "the file id names its path"
        );
        assert_eq!(
            MemoryAttachment::new("auth-design", "").id(),
            "memory:auth-design",
            "the memory id names its slug"
        );
        assert_eq!(
            TodoAttachment::new(Vec::new()).id(),
            "todo:session",
            "one live todo list per session"
        );
        assert_eq!(
            DocumentAttachment::new("spec.pdf", Vec::new(), 1)
                .expect("within the cap")
                .id(),
            "document:spec.pdf",
            "the document id names its path"
        );
        assert_ne!(
            FileAttachment::path_only("a.rs").id(),
            FileAttachment::path_only("b.rs").id(),
            "different paths are different attachments"
        );
    }

    #[test]
    fn render_is_deterministic_for_an_unchanged_attachment() {
        let attachment = FileAttachment::inline("stable.txt", "stable body");
        assert_eq!(
            rendered_text(&attachment),
            rendered_text(&FileAttachment::inline("stable.txt", "stable body")),
            "same state renders the same part — the prefix-cache invariant"
        );
        let todo = TodoAttachment::new(vec![TodoItem::new("one", true)]);
        assert_eq!(
            rendered_text(&todo),
            rendered_text(&TodoAttachment::new(vec![TodoItem::new("one", true)])),
            "same state renders the same part — the prefix-cache invariant"
        );
    }

    #[test]
    fn insert_replaces_in_place_preserving_order() {
        let mut store = AttachmentStore::new();
        let first = MemoryAttachment::new("first", "one");
        let second = MemoryAttachment::new("second", "two");
        store.insert(Arc::new(first));
        store.insert(Arc::new(second));
        store.insert(Arc::new(MemoryAttachment::new("first", "updated")));
        assert_eq!(store.len(), 2, "a re-pin under the same id replaces");
        assert_eq!(
            rendered_text(store.attachments()[0].as_ref()),
            rendered_text(&MemoryAttachment::new("first", "updated")),
            "the replacement keeps the original position"
        );
        assert_eq!(
            rendered_text(store.attachments()[1].as_ref()),
            rendered_text(&MemoryAttachment::new("second", "two")),
            "the untouched attachment keeps its position"
        );
    }

    #[test]
    fn remove_flips_contains_and_unknown_ids_are_no_ops() {
        let mut store = AttachmentStore::new();
        store.insert(Arc::new(FileAttachment::path_only("gone.rs")));
        assert!(store.contains("file:gone.rs"), "the pin is stored");
        assert!(
            store.remove("file:gone.rs"),
            "removing a stored id reports true"
        );
        assert!(!store.contains("file:gone.rs"), "the pin is gone");
        assert!(
            !store.remove("file:never-was.rs"),
            "removing an unknown id reports false"
        );
    }

    #[test]
    fn render_all_orders_by_kind_precedence_then_insertion() {
        let mut store = AttachmentStore::new();
        store.insert(Arc::new(TodoAttachment::new(Vec::new())));
        store.insert(Arc::new(FileAttachment::path_only("b.rs")));
        store.insert(Arc::new(MemoryAttachment::new("fact", "keep")));
        store.insert(Arc::new(FileAttachment::path_only("a.rs")));
        let parts = store.render_all();
        let texts = parts
            .iter()
            .map(|part| match part {
                MessagePart::Text { text } => text.as_str(),
                _ => panic!("attachments render text parts"),
            })
            .collect::<Vec<_>>();
        assert_eq!(
            texts,
            vec![
                "[Pinned memory: fact]\n\nkeep",
                "[Attached file: b.rs]\n\n(path pinned; contents not inlined — read the file when its contents matter)",
                "[Attached file: a.rs]\n\n(path pinned; contents not inlined — read the file when its contents matter)",
                "[Todo list]",
            ],
            "memory leads, files follow in pin order, the todo list trails"
        );
    }

    #[test]
    fn every_text_builtin_renders_a_text_part() {
        let parts = [
            FileAttachment::path_only("contract.rs").render(),
            MemoryAttachment::new("contract", "keep").render(),
            TodoAttachment::new(vec![TodoItem::new("pin the contract", false)]).render(),
        ];
        assert!(
            parts
                .iter()
                .all(|part| matches!(part, MessagePart::Text { .. })),
            "every text kind renders text; a document part comes from a document attachment alone"
        );
    }

    #[test]
    fn test_document_attachment_renders_a_document_part_with_title() {
        let document = DocumentAttachment::new("docs/report.pdf", b"%PDF-1.5".to_vec(), 1024)
            .expect("within the cap");
        assert_eq!(
            document.title, "report.pdf",
            "the title is the path's file name"
        );
        match document.render() {
            MessagePart::Document {
                source,
                media_type,
                title,
            } => {
                assert_eq!(media_type, DocumentMediaType::Pdf);
                assert_eq!(title.as_deref(), Some("report.pdf"));
                assert_eq!(source.data, "JVBERi0xLjU=", "standard base64 of the bytes");
            }
            other => panic!("a document attachment renders a document part, got {other:?}"),
        }
        assert_eq!(
            document.bytes(),
            b"%PDF-1.5",
            "the accessor hands back what was pinned"
        );
        let twin = DocumentAttachment::new("docs/report.pdf", b"%PDF-1.5".to_vec(), 1024)
            .expect("within the cap");
        assert_eq!(
            serde_json::to_string(&document.render()).expect("serializes"),
            serde_json::to_string(&twin.render()).expect("serializes"),
            "two constructions of one state render the same part — the prefix-cache invariant"
        );
        assert_eq!(
            DocumentAttachment::new("C:\\specs\\plan.pdf", Vec::new(), 10)
                .expect("within the cap")
                .title,
            "plan.pdf",
            "a Windows path yields its file name too"
        );
        assert_eq!(
            DocumentAttachment::new("no-extension", Vec::new(), 10)
                .expect("within the cap")
                .title,
            "no-extension",
            "a path without a separator is its own title"
        );
        for path in ["specs/", ""] {
            assert_eq!(
                DocumentAttachment::new(path, Vec::new(), 10)
                    .expect("within the cap")
                    .title,
                "",
                "{path:?}: nothing follows the last separator, so the title is empty"
            );
        }
    }

    #[test]
    fn test_document_attachment_refuses_bytes_over_the_cap() {
        let error = DocumentAttachment::new("big.pdf", vec![0; 5], 4).expect_err("over the cap");
        let text = error.to_string();
        assert!(
            matches!(error, LoopError::InvalidInput(_)),
            "typed: {error}"
        );
        assert!(text.contains("big.pdf"), "names the path: {text}");
        assert!(
            text.contains("5 bytes, over the document cap of 4 bytes"),
            "names the count and the cap: {text}"
        );
        assert!(
            DocumentAttachment::new("exact.pdf", vec![0; 4], 4).is_ok(),
            "a document exactly at the cap is within it"
        );
        assert_eq!(MAX_DOCUMENT_BYTES, 20 * 1024 * 1024, "twenty MiB");
        assert!(
            DocumentAttachment::new(
                "big.pdf",
                vec![0; MAX_DOCUMENT_BYTES],
                MAX_DOCUMENT_BYTES - 1
            )
            .is_err(),
            "the default cap is enforced like any other"
        );
    }

    #[test]
    fn test_document_kind_orders_stably() {
        let mut store = AttachmentStore::new();
        store.insert(Arc::new(TodoAttachment::new(Vec::new())));
        store.insert(Arc::new(FileAttachment::path_only("b.rs")));
        store.insert(Arc::new(
            DocumentAttachment::new("spec.pdf", b"%PDF".to_vec(), 100).expect("within the cap"),
        ));
        store.insert(Arc::new(MemoryAttachment::new("fact", "keep")));
        store.insert(Arc::new(FileAttachment::path_only("a.rs")));
        let parts = store.render_all();
        let shapes = parts
            .iter()
            .map(|part| match part {
                MessagePart::Text { text } => text.lines().next().unwrap_or_default().to_string(),
                MessagePart::Document { title, .. } => {
                    format!("[document {}]", title.as_deref().unwrap_or(""))
                }
                other => format!("{other:?}"),
            })
            .collect::<Vec<_>>();
        assert_eq!(
            shapes,
            vec![
                "[Pinned memory: fact]",
                "[document spec.pdf]",
                "[Attached file: b.rs]",
                "[Attached file: a.rs]",
                "[Todo list]",
            ],
            "memory leads, the document follows, files trail in pin order, the todo list last"
        );
        let message = store
            .consolidated_message()
            .expect("a pinned set builds a message");
        assert_eq!(
            message.role,
            Role::User,
            "one user message carries every part"
        );
        assert_eq!(message.parts.len(), 5);
        assert_eq!(document_at(&message.parts, 1), "spec.pdf");
        assert_eq!(
            kind_precedence(AttachmentKind::Document),
            1,
            "documents sit between memories and files"
        );
    }

    fn document_at(parts: &[MessagePart], index: usize) -> String {
        match parts.get(index) {
            Some(MessagePart::Document { title, .. }) => title.clone().unwrap_or_default(),
            other => panic!("expected a document part at {index}, got {other:?}"),
        }
    }

    #[test]
    fn the_document_id_names_its_path() {
        assert_eq!(
            DocumentAttachment::new("docs/spec.pdf", Vec::new(), 1)
                .expect("within the cap")
                .id(),
            "document:docs/spec.pdf",
            "the kind colon slug convention"
        );
    }

    #[test]
    fn standard_base64_matches_the_rfc_4648_vectors() {
        for (bytes, expected) in [
            (&b""[..], ""),
            (b"f", "Zg=="),
            (b"fo", "Zm8="),
            (b"foo", "Zm9v"),
            (b"foob", "Zm9vYg=="),
            (b"fooba", "Zm9vYmE="),
            (b"foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(standard_base64(bytes), expected, "{bytes:?}");
        }
        assert_eq!(
            standard_base64(&[0xFF, 0xFF, 0xFF]),
            "////",
            "the full alphabet is reached"
        );
    }

    #[cfg(feature = "pdf")]
    #[test]
    fn standard_base64_agrees_with_the_crate_under_every_length_class() {
        use base64::Engine as _;
        let bytes: Vec<u8> = (0..=255u8).cycle().take(1_000).collect();
        for len in 0..=bytes.len() {
            let slice = &bytes[..len];
            assert_eq!(
                standard_base64(slice),
                base64::engine::general_purpose::STANDARD.encode(slice),
                "{len} bytes"
            );
        }
    }

    #[cfg(feature = "pdf")]
    #[test]
    fn test_from_bytes_pins_a_readable_pdf_and_refuses_the_rest() {
        use base64::Engine as _;

        let pdf = one_page_pdf();
        let document = DocumentAttachment::from_bytes("specs/one.pdf", pdf.clone(), pdf.len())
            .expect("a readable one-page PDF within the cap");
        assert_eq!(document.title, "one.pdf");
        assert_eq!(
            document.bytes(),
            pdf.as_slice(),
            "the accessor reads the pinned bytes back"
        );
        match document.render() {
            MessagePart::Document { source, .. } => assert_eq!(
                base64::engine::general_purpose::STANDARD
                    .decode(source.data)
                    .expect("decodes"),
                pdf,
                "the rendered bytes round-trip through the crate's engine"
            ),
            other => panic!("expected a document part, got {other:?}"),
        }

        let error =
            DocumentAttachment::from_bytes("specs/broken.pdf", b"not a pdf".to_vec(), 1_000)
                .expect_err("bytes that are not a PDF are refused before they are pinned");
        assert!(
            error
                .to_string()
                .contains("specs/broken.pdf: not a readable PDF"),
            "{error}"
        );
        let error = DocumentAttachment::from_bytes("specs/over.pdf", vec![0; 6], 5)
            .expect_err("the cap is checked before the read");
        assert!(
            error
                .to_string()
                .contains("over the document cap of 5 bytes"),
            "{error}"
        );
    }

    #[cfg(feature = "pdf")]
    fn one_page_pdf() -> Vec<u8> {
        use lopdf::{Document, Object, dictionary};
        let mut doc = Document::with_version("1.5");
        let tree_id = doc.new_object_id();
        let page_id = doc.add_object(dictionary! { "Type" => "Page", "Parent" => tree_id });
        doc.objects.insert(
            tree_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => vec![Object::Reference(page_id)],
                "Count" => 1,
            }),
        );
        let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => tree_id });
        doc.trailer.set("Root", catalog_id);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("the fixture saves");
        bytes
    }

    #[test]
    fn the_consolidated_message_is_none_for_an_empty_store() {
        let store = AttachmentStore::new();
        assert!(
            store.consolidated_message().is_none(),
            "an empty store builds no message — requests stay byte-identical"
        );
    }

    fn rendered_text(attachment: &dyn Attachment) -> String {
        match attachment.render() {
            MessagePart::Text { text } => text,
            _ => panic!("attachments render text parts"),
        }
    }
}
