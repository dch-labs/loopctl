//! Document loaders: bytes in, pages of text out, with the scan signal
//! kept honest.
//!
//! A text PDF needs no OCR and no special model — its pages carry text a
//! loader can extract. A scanned PDF is images, and its pages come back
//! empty. A loader says which case a file is instead of pretending a
//! blank page is content: every page is reported, the empty ones are
//! counted by [`LoadedDocument::empty_pages`], and [`require_text`]
//! refuses a document with no text at all, naming the count and what a
//! host can do about it — a model that reads documents natively, or OCR
//! outside loopctl.
//!
//! [`TextLoader`] reads any UTF-8 text file as one page and needs no
//! feature. The `pdf` feature adds `PdfLoader`, page-level extraction
//! over `lopdf` with a page ceiling, and `document_part` for the bytes
//! themselves as a `MessagePart::Document` part. Every loader
//! answers a [`LoadedDocument`], which renders as one text with page
//! headers or as one [`Text`](crate::message::MessagePart::Text) part per
//! page that has text.
//!
//! # Example
//!
//! ```
//! use loopctl::loaders::{Loader, TextLoader, require_text};
//!
//! let document = TextLoader
//!     .load(b"planets: eight".to_vec(), "notes.txt")
//!     .expect("UTF-8 text loads");
//! require_text(&document).expect("a text file has text");
//! assert_eq!(document.into_text(), "planets: eight");
//! ```

use crate::error::LoopError;
use crate::message::MessagePart;

/// One page of a document as a loader read it.
///
/// `page` is the page's number in the document, from `1`. `text` is the
/// page's content and nothing else — no header, no number — and empty
/// when the page carried no extractable text: a scanned page, or one
/// whose content failed to decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageText {
    /// The page's number in the document, from `1`.
    ///
    /// The number a host sees in a viewer and the one
    /// [`into_text`](LoadedDocument::into_text) prints in the page header,
    /// so a host can point at the page it means.
    pub page: u32,

    /// The page's text, empty when none could be extracted.
    ///
    /// Content and nothing else — no header, no number; a PDF page's
    /// trailing whitespace is trimmed, a text file's is kept verbatim. A
    /// page that is an image, or whose content failed to decode, is empty
    /// rather than dropped, which is what
    /// [`empty_pages`](LoadedDocument::empty_pages) counts.
    pub text: String,
}

/// A document as a loader read it.
///
/// Every page the document has is reported in order, with text or
/// without: the empty ones are the scan signal, counted by
/// [`empty_pages`](Self::empty_pages) rather than dropped. `source` is
/// the name the host gave the bytes, repeated in every error so a host
/// can tell which file failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedDocument {
    /// The name the host gave the bytes, as passed to [`Loader::load`].
    ///
    /// Repeated in every error the loaders raise about the document, so a
    /// host loading several files can tell which one failed without
    /// tracking the order itself.
    pub source: String,
    /// Every page of the document, in order, text or not.
    ///
    /// The count is the document's own: a blank page is reported as an
    /// empty [`PageText`] in its position, so a scan of twelve pages reads
    /// as twelve pages, and the empty ones are the host's signal.
    pub pages: Vec<PageText>,
}

impl LoadedDocument {
    /// The number of pages that carry no text.
    ///
    /// A text document answers `0`. A scan answers its page count — and a
    /// document with text on some pages and none on others answers the
    /// empty ones, which is the shape a mixed scan has.
    #[must_use]
    pub fn empty_pages(&self) -> usize {
        self.pages
            .iter()
            .filter(|page| page.text.is_empty())
            .count()
    }

    /// Whether at least one page carries text.
    ///
    /// What [`require_text`] checks; `false` is a document no model can
    /// read as text — a scan, an image-only file, or one whose pages all
    /// failed to decode.
    #[must_use]
    pub fn has_extractable_text(&self) -> bool {
        self.pages.iter().any(|page| !page.text.is_empty())
    }

    /// The document as one text: every page in order, each under a
    /// `--- page N ---` header, pages separated by a blank line.
    ///
    /// A single-page document is the exception — its text alone, with no
    /// header — since there is no page to tell it from. An empty page
    /// keeps its header with nothing under it, so a reader sees that the
    /// page exists and is blank.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::loaders::{LoadedDocument, PageText};
    ///
    /// let document = LoadedDocument {
    ///     source: "two.txt".to_string(),
    ///     pages: vec![
    ///         PageText { page: 1, text: "one".to_string() },
    ///         PageText { page: 2, text: "two".to_string() },
    ///     ],
    /// };
    /// assert_eq!(document.into_text(), "--- page 1 ---\none\n\n--- page 2 ---\ntwo");
    /// ```
    #[must_use]
    pub fn into_text(self) -> String {
        let multi = self.pages.len() > 1;
        self.pages
            .iter()
            .map(|page| page_section(page, multi))
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    /// The pages that carry text, one [`Text`](MessagePart::Text) part
    /// each, in order.
    ///
    /// The part's text is the page's section as [`into_text`](Self::into_text)
    /// renders it — the header included for a multi-page document — so a
    /// conversation built from these reads like the one text with its
    /// blank pages left out. A page without text yields no part: an empty
    /// text part says nothing a model can use, and the count of such pages
    /// is the host's to read from [`empty_pages`](Self::empty_pages) first.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::loaders::{LoadedDocument, PageText};
    ///
    /// let document = LoadedDocument {
    ///     source: "pages.txt".to_string(),
    ///     pages: vec![
    ///         PageText { page: 1, text: "one".to_string() },
    ///         PageText { page: 2, text: String::new() },
    ///         PageText { page: 3, text: "three".to_string() },
    ///     ],
    /// };
    /// let parts = document.into_message_parts();
    /// assert_eq!(parts.len(), 2, "the blank page yields no part");
    /// assert_eq!(parts[1].as_text(), Some("--- page 3 ---\nthree"));
    /// ```
    #[must_use]
    pub fn into_message_parts(self) -> Vec<MessagePart> {
        let multi = self.pages.len() > 1;
        self.pages
            .into_iter()
            .filter(|page| !page.text.is_empty())
            .map(|page| MessagePart::text(page_section(&page, multi)))
            .collect()
    }
}

/// The page's section as the renderings carry it.
///
/// The header over the text in a multi-page document, the text alone in a
/// single-page one.
fn page_section(page: &PageText, multi: bool) -> String {
    if multi {
        format!("--- page {} ---\n{}", page.page, page.text)
    } else {
        page.text.clone()
    }
}

/// Refuse a document no page of which carries text.
///
/// The check a host makes before handing a document's text to a model:
/// a scan or an image-only file has none, and a prompt built from it
/// would say nothing about the document while looking as if it did. The
/// error names the source, the page count, and the two ways out.
///
/// # Errors
///
/// [`LoopError::InvalidInput`] naming the source and the page count when
/// [`has_extractable_text`](LoadedDocument::has_extractable_text) is
/// `false`.
///
/// # Example
///
/// ```
/// use loopctl::loaders::{LoadedDocument, PageText, require_text};
///
/// let scan = LoadedDocument {
///     source: "scan.pdf".to_string(),
///     pages: vec![PageText { page: 1, text: String::new() }],
/// };
/// let error = require_text(&scan).expect_err("a scan has no text");
/// assert!(error.to_string().contains("scan.pdf"));
/// ```
pub fn require_text(document: &LoadedDocument) -> Result<(), LoopError> {
    if document.has_extractable_text() {
        return Ok(());
    }
    Err(LoopError::InvalidInput(format!(
        "{}: none of its {} page(s) carries extractable text — a scanned or image-only document needs a model that reads documents natively, or OCR outside loopctl",
        document.source,
        document.pages.len()
    )))
}

/// Reads bytes into a [`LoadedDocument`].
///
/// A loader never guesses: bytes it cannot read are an error naming the
/// source, and a page whose text it cannot extract is reported empty,
/// never dropped, so the scan signal stays the host's to read. Held as
/// `Box<dyn Loader>` or `&dyn Loader` where a host picks the format at
/// runtime.
///
/// # Example
///
/// ```
/// use loopctl::loaders::{Loader, TextLoader};
///
/// fn load_any(loader: &dyn Loader, bytes: Vec<u8>) -> usize {
///     loader.load(bytes, "input").expect("the loader reads it").pages.len()
/// }
/// assert_eq!(load_any(&TextLoader, b"hello".to_vec()), 1);
/// ```
pub trait Loader: Send + Sync {
    /// Read `bytes` as a document known to the host as `source`.
    ///
    /// # Errors
    ///
    /// [`LoopError::InvalidInput`] naming `source` when the bytes are not
    /// a document this loader reads — the wrong format, undecodable
    /// bytes, or a document past the loader's limits.
    fn load(&self, bytes: Vec<u8>, source: &str) -> Result<LoadedDocument, LoopError>;
}

/// Any UTF-8 text file, read as one page.
///
/// The file's content is the page's text verbatim. Bytes that are not
/// UTF-8 are refused by name rather than converted lossily, since a text
/// file that is not UTF-8 is a format question only the host can answer.
///
/// # Example
///
/// ```
/// use loopctl::loaders::{Loader, TextLoader};
///
/// let loader: Box<dyn Loader> = Box::new(TextLoader);
/// let document = loader.load(b"hello".to_vec(), "hello.txt").expect("text loads");
/// assert_eq!(document.pages[0].text, "hello");
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextLoader;

impl Loader for TextLoader {
    fn load(&self, bytes: Vec<u8>, source: &str) -> Result<LoadedDocument, LoopError> {
        let text = String::from_utf8(bytes)
            .map_err(|_| LoopError::InvalidInput(format!("{source}: not valid UTF-8 text")))?;
        Ok(LoadedDocument {
            source: source.to_string(),
            pages: vec![PageText { page: 1, text }],
        })
    }
}

#[cfg(feature = "pdf")]
pub mod pdf;

#[cfg(test)]
mod tests {
    use super::*;

    fn document(pages: &[(u32, &str)]) -> LoadedDocument {
        LoadedDocument {
            source: "fixture".to_string(),
            pages: pages
                .iter()
                .map(|(page, text)| PageText {
                    page: *page,
                    text: (*text).to_string(),
                })
                .collect(),
        }
    }

    #[test]
    fn test_text_loader_returns_one_page() {
        let loaded = TextLoader
            .load(b"notes\n".to_vec(), "notes.txt")
            .expect("UTF-8 text loads");
        assert_eq!(loaded.source, "notes.txt");
        assert_eq!(loaded.pages.len(), 1, "one page");
        assert_eq!(loaded.pages[0].page, 1, "numbered from one");
        assert_eq!(loaded.pages[0].text, "notes\n", "verbatim");

        let error = TextLoader
            .load(vec![0xFF, 0xFE, b'\n'], "latin.txt")
            .expect_err("bytes that are not UTF-8 are refused");
        let text = error.to_string();
        assert!(text.contains("latin.txt"), "names the source: {text}");
        assert!(text.contains("UTF-8"), "names the fault: {text}");
    }

    #[test]
    fn test_into_text_and_into_message_parts_carry_page_headers() {
        let two = document(&[(1, "one"), (2, "two")]);
        assert_eq!(
            two.clone().into_text(),
            "--- page 1 ---\none\n\n--- page 2 ---\ntwo",
            "every page under its header, a blank line between"
        );
        let parts = two.into_message_parts();
        assert_eq!(parts.len(), 2, "one Text part per page with text");
        assert_eq!(parts[0].as_text(), Some("--- page 1 ---\none"));
        assert_eq!(parts[1].as_text(), Some("--- page 2 ---\ntwo"));

        let one = document(&[(1, "only")]);
        assert_eq!(
            one.clone().into_text(),
            "only",
            "a single page carries no header"
        );
        assert_eq!(one.into_message_parts()[0].as_text(), Some("only"));

        let mixed = document(&[(1, "one"), (2, ""), (3, "three")]);
        assert_eq!(mixed.empty_pages(), 1);
        assert!(mixed.has_extractable_text());
        assert_eq!(
            mixed.clone().into_text(),
            "--- page 1 ---\none\n\n--- page 2 ---\n\n\n--- page 3 ---\nthree",
            "a blank page keeps its header with nothing under it"
        );
        let parts = mixed.into_message_parts();
        assert_eq!(parts.len(), 2, "the blank page yields no part");
        assert_eq!(parts[1].as_text(), Some("--- page 3 ---\nthree"));
    }

    #[test]
    fn test_require_text_names_the_count_and_the_advice() {
        let scan = document(&[(1, ""), (2, "")]);
        assert_eq!(scan.empty_pages(), 2);
        assert!(!scan.has_extractable_text());
        let error = require_text(&scan).expect_err("a scan has no text");
        let text = error.to_string();
        assert!(text.contains("fixture"), "names the source: {text}");
        assert!(text.contains("2 page(s)"), "names the count: {text}");
        assert!(text.contains("OCR"), "names the way out: {text}");

        assert!(require_text(&document(&[(1, ""), (2, "text")])).is_ok());
        assert!(
            require_text(&document(&[])).is_err(),
            "a document with no pages at all has no text"
        );
    }

    #[test]
    fn test_the_counts_read_every_page() {
        let loaded = document(&[(1, "a"), (2, ""), (3, ""), (4, "d")]);
        assert_eq!(loaded.empty_pages(), 2);
        assert_eq!(loaded.pages.len(), 4);
        assert!(loaded.has_extractable_text());
        assert!(!document(&[(1, "")]).has_extractable_text());
    }
}
