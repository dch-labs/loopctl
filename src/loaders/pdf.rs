//! PDF text extraction, behind the `pdf` feature.
//!
//! [`PdfLoader`] reads a PDF with `lopdf` and answers one
//! [`PageText`] per page: a page whose content stream decodes yields its
//! text with trailing whitespace removed — `lopdf` ends every text
//! object with a newline, which is how it is written, not something a
//! page says — and a page that is an image, or whose content fails to
//! decode, comes back empty and is counted, never dropped. The page count is
//! capped at [`DEFAULT_MAX_PAGES`] unless a loader names its own ceiling,
//! since every provider that reads documents stops somewhere, and a file
//! past the cap is refused whole rather than cut to the pages that fit.
//! The bytes themselves become a `MessagePart::Document` part through
//! [`document_part`](PdfLoader::document_part), after the same
//! read, so a file that is not a readable PDF never reaches a wire as a
//! part — and neither does one locked behind a password. A content stream
//! cannot inflate without bound: extraction bounds the decompressed size
//! of each page by `lopdf`'s own default limit (256 `MiB` a page; `load`
//! has no byte ceiling of its own), and a page over it counts as empty.

use base64::Engine as _;
use lopdf::Document;

use super::{LoadedDocument, Loader, PageText};
use crate::error::LoopError;
use crate::message::MessagePart;

/// The page ceiling a loader applies when none is named.
///
/// Providers that read documents accept on the order of a hundred pages;
/// past that a request is refused by the provider without saying why. A
/// loader refuses such a file itself, by name, before any bytes leave.
pub const DEFAULT_MAX_PAGES: u32 = 100;

/// A PDF reader over `lopdf`.
///
/// Every page is reported, in order, text or not; see the
/// [module](self) for what an empty page means. `Default` caps the page
/// count at [`DEFAULT_MAX_PAGES`].
///
/// # Example
///
/// ```
/// use loopctl::loaders::pdf::PdfLoader;
/// use loopctl::loaders::Loader;
///
/// let loader = PdfLoader::default();
/// let error = loader
///     .load(b"not a pdf".to_vec(), "notes.pdf")
///     .expect_err("bytes that are not a PDF are refused by name");
/// assert!(error.to_string().contains("notes.pdf"));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfLoader {
    /// The most pages a document may have; `None` lifts the ceiling.
    ///
    /// A document past the ceiling is refused whole, by name, rather than
    /// cut to the pages that fit — [`DEFAULT_MAX_PAGES`] says why — and
    /// [`Default`](Default::default) names that constant.
    pub max_pages: Option<u32>,
}

impl Default for PdfLoader {
    fn default() -> Self {
        Self {
            max_pages: Some(DEFAULT_MAX_PAGES),
        }
    }
}

impl Loader for PdfLoader {
    fn load(&self, bytes: Vec<u8>, source: &str) -> Result<LoadedDocument, LoopError> {
        let document = read(&bytes, source)?;
        let numbers = page_numbers(&document);
        require_within_cap(self.max_pages, &numbers, source)?;
        let pages = numbers
            .into_iter()
            .map(|page| PageText {
                page,
                text: document
                    .extract_text(&[page])
                    .unwrap_or_default()
                    .trim_end()
                    .to_string(),
            })
            .collect();
        Ok(LoadedDocument {
            source: source.to_string(),
            pages,
        })
    }
}

impl PdfLoader {
    /// The bytes as a [`Document`](MessagePart::Document) part — the PDF
    /// itself in standard base64, titled — after the read
    /// [`load`](Loader::load) makes.
    ///
    /// The same checks come first, by name: the bytes are a readable,
    /// unlocked PDF with at least one page, and within the page cap. Only
    /// then are they encoded, so a part a host attaches is a document a
    /// model can open, and a file over `max_bytes` is refused before it is
    /// copied into a request. Being `Copy`, the loader keeps working after
    /// the call.
    ///
    /// # Errors
    ///
    /// [`LoopError::InvalidInput`] naming `title` when the bytes are over
    /// `max_bytes`, not a readable PDF, locked behind a password, without a
    /// page, or over the page cap.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::loaders::pdf::PdfLoader;
    ///
    /// let error = PdfLoader::default()
    ///     .document_part(b"not a pdf", "notes.pdf", 1_000)
    ///     .expect_err("bytes that are not a PDF never become a part");
    /// assert!(error.to_string().contains("notes.pdf"));
    /// ```
    pub fn document_part(
        self,
        bytes: &[u8],
        title: &str,
        max_bytes: usize,
    ) -> Result<MessagePart, LoopError> {
        if bytes.len() > max_bytes {
            return Err(LoopError::InvalidInput(format!(
                "{title}: {} bytes, over the cap of {max_bytes} bytes",
                bytes.len()
            )));
        }
        let document = read(bytes, title)?;
        require_within_cap(self.max_pages, &page_numbers(&document), title)?;
        let data = base64::engine::general_purpose::STANDARD.encode(bytes);
        Ok(MessagePart::document_pdf(Some(title), data))
    }
}

/// Refuse a document with more pages than `cap`, when there is a cap.
///
/// # Errors
///
/// [`LoopError::InvalidInput`] naming `source`, the page count, and the cap
/// when the document has more pages than `cap`; `None` never refuses.
fn require_within_cap(cap: Option<u32>, pages: &[u32], source: &str) -> Result<(), LoopError> {
    let Some(cap) = cap else {
        return Ok(());
    };
    let count = u64::try_from(pages.len()).unwrap_or(u64::MAX);
    if count > u64::from(cap) {
        return Err(LoopError::InvalidInput(format!(
            "{source}: {count} pages, over the cap of {cap}"
        )));
    }
    Ok(())
}

/// The bytes as a `lopdf` document that can be read: not locked behind a
/// password, and with at least one page.
///
/// `load_mem` opens a file encrypted with an empty user password — the
/// common permission lock — and decrypts it like any other; one that
/// waits for a password it does not have stays encrypted with nothing
/// loaded, which is the state refused here by name rather than reported
/// as a document with no pages. A file whose page tree yields no page is
/// refused for the same reason: it is not something a model can read.
///
/// # Errors
///
/// [`LoopError::InvalidInput`] naming `source` and the fault: the bytes
/// are not a PDF `lopdf` can load, the PDF waits for its password, or no
/// page could be read.
fn read(bytes: &[u8], source: &str) -> Result<Document, LoopError> {
    let document = Document::load_mem(bytes).map_err(|error| {
        LoopError::InvalidInput(format!("{source}: not a readable PDF ({error})"))
    })?;
    if document.is_encrypted() {
        return Err(LoopError::InvalidInput(format!(
            "{source}: an encrypted PDF waiting for its password, which the loader does not open"
        )));
    }
    if document.get_pages().is_empty() {
        return Err(LoopError::InvalidInput(format!(
            "{source}: no pages could be read"
        )));
    }
    Ok(document)
}

/// The numbers of every page the document has, in order.
///
/// Read from the page tree, so a blank page keeps its number and its
/// place: the count here is the count a cap is checked against.
fn page_numbers(document: &Document) -> Vec<u32> {
    document.get_pages().into_keys().collect()
}

#[cfg(test)]
mod tests {
    use lopdf::content::{Content, Operation};
    use lopdf::{Object, Stream, dictionary};

    use super::super::require_text;
    use super::*;

    /// One page of a generated fixture: a line of text, nothing, or a
    /// content stream whose text operators lack their operands, so
    /// `lopdf` fails to decode it.
    enum Page {
        Text(&'static str),
        Blank,
        Corrupt,
    }

    /// The operations that show `text` once, in the fixture's font.
    fn text_operations(text: &str) -> Vec<Operation> {
        vec![
            Operation::new("BT", vec![]),
            Operation::new("Tf", vec!["F1".into(), 12.into()]),
            Operation::new("Td", vec![72.into(), 720.into()]),
            Operation::new("Tj", vec![Object::string_literal(text)]),
            Operation::new("ET", vec![]),
        ]
    }

    /// A PDF with one page per entry, generated with `lopdf`'s writer so
    /// no fixture binary is committed.
    fn pdf(pages: &[Page]) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let tree_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let resources_id = doc.add_object(dictionary! {
            "Font" => dictionary! { "F1" => font_id },
        });
        let mut kids = Vec::new();
        for page in pages {
            let stream = match page {
                Page::Text(text) => {
                    let content = Content {
                        operations: text_operations(text),
                    }
                    .encode()
                    .expect("the fixture encodes");
                    Stream::new(dictionary! {}, content)
                }
                Page::Blank => Stream::new(dictionary! {}, Vec::new()),
                Page::Corrupt => Stream::new(dictionary! {}, b"BT Tf Tj".to_vec()),
            };
            let content_id = doc.add_object(stream);
            let page_id = doc.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => tree_id,
                "Contents" => content_id,
                "Resources" => resources_id,
            });
            kids.push(Object::Reference(page_id));
        }
        let count = i64::try_from(pages.len()).expect("a fixture page count fits");
        doc.objects.insert(
            tree_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => kids,
                "Count" => count,
            }),
        );
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => tree_id,
        });
        doc.trailer.set("Root", catalog_id);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("the fixture saves");
        bytes
    }

    /// A two-page text PDF encrypted with `owner` as the owner password
    /// and `user` as the user password — `""` being the permission lock
    /// that opens everywhere.
    fn encrypted(user: &str, owner: &str) -> Vec<u8> {
        use lopdf::StringFormat;
        use lopdf::encryption::{EncryptionState, EncryptionVersion, Permissions};

        let pages = pdf(&[Page::Text("one"), Page::Text("two")]);
        let mut doc = Document::load_mem(&pages).expect("the fixture loads");
        let id = || Object::String(b"[0-9a-f]".to_vec(), StringFormat::Literal);
        doc.trailer.set(b"ID", Object::Array(vec![id(), id()]));
        let state = EncryptionState::try_from(EncryptionVersion::V2 {
            document: &doc,
            owner_password: owner,
            user_password: user,
            key_length: 128,
            permissions: Permissions::default(),
        })
        .expect("the encryption state builds");
        doc.encrypt(&state).expect("the fixture encrypts");
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("the fixture saves");
        bytes
    }

    #[test]
    fn test_a_password_locked_pdf_is_refused_by_name() {
        let locked = encrypted("secret", "owner");
        let error = PdfLoader::default()
            .load(locked.clone(), "locked.pdf")
            .expect_err("a PDF waiting for its password is refused, not reported as a document with no pages");
        let text = error.to_string();
        assert!(
            matches!(error, LoopError::InvalidInput(_)),
            "typed: {error:?}"
        );
        assert!(text.contains("locked.pdf"), "names the source: {text}");
        assert!(
            text.contains("encrypted PDF waiting for its password"),
            "names the fault: {text}"
        );
        let error = PdfLoader::default()
            .document_part(&locked, "locked.pdf", 10_000)
            .expect_err("locked bytes never become a part");
        assert!(
            error
                .to_string()
                .contains("encrypted PDF waiting for its password"),
            "a part is refused for the same reason: {error}"
        );
    }

    #[test]
    fn test_a_permission_locked_pdf_with_an_empty_user_password_reads_like_any_other() {
        let loaded = PdfLoader::default()
            .load(encrypted("", "owner"), "print-only.pdf")
            .expect("a permission lock with an empty user password opens");
        assert_eq!(loaded.pages.len(), 2);
        assert_eq!(loaded.pages[0].text, "one");
        assert_eq!(loaded.pages[1].text, "two");
        assert_eq!(loaded.empty_pages(), 0);
    }

    #[test]
    fn test_a_pdf_with_no_pages_is_refused_by_name() {
        let error = PdfLoader::default()
            .load(pdf(&[]), "empty.pdf")
            .expect_err("a document with no pages is refused, not diagnosed as a scan");
        let text = error.to_string();
        assert!(text.contains("empty.pdf"), "names the source: {text}");
        assert!(
            text.contains("no pages could be read"),
            "names the fault: {text}"
        );
        let error = PdfLoader::default()
            .document_part(&pdf(&[]), "empty.pdf", 10_000)
            .expect_err("a document with no pages never becomes a part");
        assert!(error.to_string().contains("no pages could be read"));
    }

    #[test]
    fn test_pdf_extracts_text_per_page() {
        let loaded = PdfLoader::default()
            .load(
                pdf(&[Page::Text("first page"), Page::Text("second page")]),
                "two.pdf",
            )
            .expect("a generated PDF loads");
        assert_eq!(loaded.source, "two.pdf");
        assert_eq!(loaded.pages.len(), 2);
        assert_eq!(loaded.pages[0].page, 1);
        assert_eq!(loaded.pages[0].text, "first page");
        assert_eq!(loaded.pages[1].page, 2);
        assert_eq!(loaded.pages[1].text, "second page");
        assert_eq!(loaded.empty_pages(), 0);
        assert_eq!(
            loaded.into_text(),
            "--- page 1 ---\nfirst page\n\n--- page 2 ---\nsecond page"
        );
    }

    #[test]
    fn test_pdf_counts_blank_pages_instead_of_hiding_them() {
        let scan = PdfLoader::default()
            .load(pdf(&[Page::Blank, Page::Blank]), "scan.pdf")
            .expect("a blank PDF is still a PDF");
        assert_eq!(scan.pages.len(), 2, "every page is reported");
        assert_eq!(scan.empty_pages(), 2);
        let error = require_text(&scan).expect_err("a scan has no text");
        let text = error.to_string();
        assert!(text.contains("scan.pdf"), "names the source: {text}");
        assert!(text.contains("2 page(s)"), "names the count: {text}");
        assert!(text.contains("OCR"), "names the advice: {text}");

        let mixed = PdfLoader::default()
            .load(
                pdf(&[
                    Page::Text("cover"),
                    Page::Blank,
                    Page::Corrupt,
                    Page::Text("back"),
                ]),
                "mixed.pdf",
            )
            .expect("a mixed PDF loads");
        assert_eq!(
            mixed.pages.len(),
            4,
            "every page is reported, the corrupt one too"
        );
        assert_eq!(mixed.empty_pages(), 2);
        assert!(mixed.has_extractable_text());
        assert_eq!(mixed.pages[1].text, "", "the blank page is reported empty");
        assert_eq!(
            mixed.pages[2].text, "",
            "the page whose content fails to decode is reported empty, in position"
        );
        assert_eq!(mixed.pages[3].text, "back", "its neighbours are intact");
    }

    #[test]
    fn test_pdf_page_cap_is_a_typed_error() {
        let two = pdf(&[Page::Text("one"), Page::Text("two")]);
        let loader = PdfLoader { max_pages: Some(1) };
        let error = loader
            .load(two.clone(), "two.pdf")
            .expect_err("a document past the cap is refused");
        let text = error.to_string();
        assert!(
            matches!(error, LoopError::InvalidInput(_)),
            "typed: {error:?}"
        );
        assert!(text.contains("two.pdf"), "names the source: {text}");
        assert!(
            text.contains("2 pages, over the cap of 1"),
            "names the cap: {text}"
        );

        assert!(
            PdfLoader { max_pages: Some(2) }
                .load(two, "two.pdf")
                .is_ok(),
            "a document at the cap is within it"
        );
        assert!(
            PdfLoader { max_pages: None }
                .load(
                    pdf(&[Page::Text("a"), Page::Text("b"), Page::Text("c")]),
                    "three.pdf"
                )
                .is_ok(),
            "no ceiling means no refusal"
        );
    }

    #[test]
    fn test_corrupt_pdf_is_rejected_by_name() {
        let error = PdfLoader::default()
            .load(b"not a readable PDF".to_vec(), "broken.pdf")
            .expect_err("bytes that are not a PDF are refused");
        let text = error.to_string();
        assert!(
            matches!(error, LoopError::InvalidInput(_)),
            "typed: {error:?}"
        );
        assert!(text.contains("broken.pdf"), "names the source: {text}");
        assert!(
            text.contains("not a readable PDF"),
            "names the fault: {text}"
        );
    }

    #[test]
    fn test_document_part_encodes_and_enforces_the_cap() {
        let bytes = pdf(&[Page::Text("attached")]);
        let part = PdfLoader::default()
            .document_part(&bytes, "attached.pdf", bytes.len())
            .expect("a PDF within the cap becomes a part");
        match &part {
            MessagePart::Document {
                source,
                media_type,
                title,
            } => {
                let decoded = base64::engine::general_purpose::STANDARD
                    .decode(source.data.as_bytes())
                    .expect("standard base64");
                assert_eq!(decoded, bytes, "the bytes round-trip");
                assert_eq!(*media_type, crate::message::DocumentMediaType::Pdf);
                assert_eq!(title.as_deref(), Some("attached.pdf"));
            }
            other => panic!("expected a document part, got {other:?}"),
        }

        let error = PdfLoader::default()
            .document_part(&bytes, "attached.pdf", bytes.len().saturating_sub(1))
            .expect_err("a file over the byte cap is refused before it is encoded");
        let text = error.to_string();
        assert!(text.contains("attached.pdf"), "names the title: {text}");
        assert!(text.contains("over the cap of"), "names the cap: {text}");

        let error = PdfLoader::default()
            .document_part(b"not a pdf", "attached.pdf", 1_000)
            .expect_err("bytes that are not a PDF never become a part");
        assert!(error.to_string().contains("not a readable PDF"));
        let error = PdfLoader { max_pages: Some(1) }
            .document_part(&pdf(&[Page::Text("a"), Page::Text("b")]), "two.pdf", 10_000)
            .expect_err("a document past the page cap never becomes a part");
        assert!(error.to_string().contains("over the cap of 1"));
    }

    #[test]
    fn test_the_default_caps_pages_at_the_provider_ceiling() {
        assert_eq!(PdfLoader::default().max_pages, Some(DEFAULT_MAX_PAGES));
        assert_eq!(DEFAULT_MAX_PAGES, 100);
    }
}
