//! Tool-call memoizing middleware.
//!
//! [`MemoizingMiddleware`] caches successful tool-call results keyed on
//! `(tool_name, hash(canonical input))`. On a cache hit, the middleware
//! returns the prior [`ToolDispatchResult`] with a `[cached]` marker
//! appended and skips the inner dispatch entirely — saving a token-cost
//! and context-pollution hit when a small model re-reads a file or
//! re-runs a grep it already ran.
//!
//! Cache entries are invalidated by:
//!
//! 1. **TTL** — an entry expires after `ttl_turns` turns.
//! 2. **Path-aware write invalidation** — when a write-class tool runs,
//!    entries whose paths (per the [`PathExtractor`]) intersect the
//!    write's paths are evicted. A write to file A does not evict a
//!    cached read of file B.
//! 3. **Capacity** — the cache keeps at most [`DEFAULT_MAX_ENTRIES`]
//!    entries (configurable with
//!    [`MemoizingMiddleware::with_max_entries`]); an insert past the cap
//!    evicts the oldest entry first. Lazy TTL expiry alone cannot bound
//!    the map, since a key nobody looks up again is never revisited.
//!
//! A cache hit replays the stored output and duration, but never the
//! gate record: no gate ran for the replaying dispatch, so the hit
//! carries `gate: None` and the engine emits no gate decision for it.
//!
//! # Registration
//!
//! Register *before* `.with_core(registry)` so the middleware can short-circuit
//! on a hit before the inner dispatch fires:
//!
//! ```rust,ignore
//! // ignore — schematic fragment — the surrounding bindings are elided
//! use loopctl::middleware::{MemoizingMiddleware, PathExtractor, ToolPipeline};
//! use std::sync::Arc;
//!
//! let extractor: Arc<dyn PathExtractor> = /* … */;
//! let pipeline = ToolPipeline::builder()
//!     .with_middleware(MemoizingMiddleware::new(
//!         vec!["Read".into(), "Grep".into()],
//!         vec!["Write".into(), "Edit".into()],
//!         extractor,
//!         5, // ttl_turns
//!     ))
//!     .with_core(registry)
//!     .build()?;
//! ```

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::hash::{Hash, Hasher};
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::message::{ToolContent, ToolContentPart};

use super::{ToolDispatchContext, ToolDispatchResult, ToolMiddleware, ToolPipeline};

/// Extracts the filesystem paths a tool call touches, for cache invalidation.
///
/// Implement this per tool (or per tool family) to tell
/// [`MemoizingMiddleware`] which cached entries a write-class call should
/// invalidate. On a write-class call, the middleware intersects the
/// paths the write touches against each cached entry's paths, and evicts
/// any entry whose path set overlaps the write's.
///
/// # Generosity
///
/// Impls should be generous — return every path the call could affect,
/// not just the "primary" one. Over-returning is safe (just causes more
/// invalidation, never staleness); under-returning risks a stale cache
/// hit when a write should have invalidated an entry but didn't. For
/// example, a `Grep` over a directory should return every file path
/// that could be matched, so a write to any of them invalidates the
/// cached result.
///
/// # Tools that touch no paths
///
/// Return an empty `Vec` for tools whose output doesn't depend on the
/// filesystem (e.g. a pure-computation tool). Such entries are only
/// TTL-evicted, never path-evicted.
pub trait PathExtractor: Send + Sync {
    /// Paths the call touches, as canonical strings.
    ///
    /// The strings are matched verbatim against other calls' path
    /// strings — there is no glob, regex, or prefix logic in the
    /// middleware. If a caller wants prefix matching (e.g. a directory
    /// write invalidating file reads under it), the impl must emit the
    /// matching prefix form itself.
    fn paths(&self, tool_name: &str, input: &Value) -> Vec<String>;

    /// The context-aware twin of [`paths`](Self::paths): the same
    /// extraction, resolved against the working directory the call
    /// ran under.
    ///
    /// The default ignores `cwd` and defers to [`paths`](Self::paths),
    /// so extractors that emit already-absolute paths are unaffected;
    /// extractors that normalize relative paths override this instead.
    /// The middleware calls this seam, so a relative `{"path":
    /// "src/lib.rs"}` read under one cwd and a write under another
    /// still land on the same normalized string.
    fn paths_with_cwd(&self, tool_name: &str, input: &Value, cwd: &str) -> Vec<String> {
        let _ = cwd;
        self.paths(tool_name, input)
    }
}

/// A [`PathExtractor`] that extracts no paths.
///
/// Disables path-based cache invalidation entirely: cached entries are evicted
/// only by TTL (`ttl_turns`), never by write-class calls. Suitable when the
/// caller cannot (or does not want to) associate tool inputs with filesystem
/// paths — e.g. for a tool whose output is deterministic and path-independent.
///
/// Zero-sized; cheap to construct and `Arc`-share.
///
/// # Example
///
/// ```rust,ignore
/// // ignore — schematic fragment — the surrounding bindings are elided
/// use std::sync::Arc;
/// use loopctl::middleware::{MemoizingMiddleware, NoopPathExtractor};
///
/// let mw = MemoizingMiddleware::new(
///     vec!["Read".into()],
///     vec!["Write".into()],
///     Arc::new(NoopPathExtractor),
///     5, // TTL in turns — the only invalidation path with this extractor
/// );
/// ```
pub struct NoopPathExtractor;

impl PathExtractor for NoopPathExtractor {
    fn paths(&self, _tool_name: &str, _input: &Value) -> Vec<String> {
        Vec::new()
    }
}

/// Cache key: the tool name plus the hash of its canonical-serialized input.
///
/// Both components are required: the same input hash could theoretically
/// collide across tools, so the tool name disambiguates.
#[derive(Debug, Eq, PartialEq, Hash, Clone)]
struct CacheKey {
    /// The tool name the call was issued under.
    ///
    /// Compared verbatim against the configured `tools` list to decide
    /// whether the call is memoized at all. Stored as part of the key so
    /// that the same input hash under different tool names does not
    /// produce a false cache hit.
    tool_name: String,

    /// `DefaultHasher` digest of `serde_json::to_string(&input)`.
    ///
    /// Because `serde_json::Map` is `BTreeMap`-backed (keys sorted
    /// alphabetically), two inputs that differ only in JSON key order
    /// (`{"a":1,"b":2}` vs `{"b":2,"a":1}`) produce the same canonical
    /// string and therefore the same hash — so semantically-equal calls
    /// hit the same cache entry.
    input_hash: u64,
}

/// How many distinct entries the cache keeps when no cap is set.
///
/// The map is bounded independently of the TTL: lazy expiry only frees
/// a key someone looks up again, so a session that calls a tool with
/// many distinct inputs would otherwise retain every result it ever
/// produced. At capacity, each new insert drops the entries a turn reset
/// has already expired, then evicts the entry with the earliest
/// `turn_number` (then the earliest insertion) of those that remain.
///
/// Set a smaller cap with
/// [`MemoizingMiddleware::with_max_entries`] when one entry is large
/// — a cached file read or search result can be far larger than the
/// per-entry bookkeeping this default assumes.
pub const DEFAULT_MAX_ENTRIES: usize = 1024;

/// A single cached entry: the result, when it was inserted, and what
/// paths it touched.
struct CacheEntry {
    /// The successful `ToolDispatchResult` returned on the original call.
    ///
    /// Cloned (with `[cached]` appended to its output) on a hit — the
    /// recorded `duration` is preserved so a hit reports the original
    /// call's latency, not a zero-cost lookup. Only successful results
    /// (`is_error == false`) are cached; errors always re-run.
    result: ToolDispatchResult,

    /// The `turn_number` at which the entry was inserted.
    ///
    /// Compared against the current turn for TTL expiry via
    /// [`is_expired`]: a current turn that moved backwards reads as
    /// expired, so a fresh run resetting its counter cannot make an
    /// old entry look fresh. Stale entries are evicted lazily on
    /// lookup and, at the cap, the ones a reset expired go first and
    /// the oldest of the rest after them.
    turn_inserted: usize,

    /// Paths the original call touched, per the `PathExtractor`.
    ///
    /// Used for path-aware invalidation on write-class calls. When a
    /// write tool runs, the middleware intersects the write's paths
    /// against each entry's `paths` set and evicts any overlap. An
    /// empty vec means the call touches no paths (e.g. a pure
    /// computation tool) — such entries are only TTL-evicted, never
    /// path-evicted.
    paths: Vec<String>,

    /// Insertion order among entries sharing a turn.
    ///
    /// Stamped from [`CacheState::next_seq`] on insert and compared
    /// beside `turn_inserted` when the cache trims to capacity, so the
    /// earliest insertion on a turn is the first one evicted.
    seq: u64,

    /// The reset epoch the call that produced this entry was dispatched in.
    ///
    /// Compared with [`CacheState::reset_epoch`] when the cache trims to
    /// capacity: an entry from an earlier epoch was computed under the
    /// previous run's turn numbering and goes before any live entry. The
    /// dispatch entry decides it, never the completion — a slow call that
    /// finishes on a later turn is still this run's.
    reset_epoch: u64,
}

/// Interior cache state: the entry map plus the invalidation epoch.
///
/// Both live under one lock so an insert racing a concurrent write-class
/// invalidation is decided atomically: [`insert`] re-checks the epoch it
/// captured at dispatch start while holding the lock, so a result computed
/// before a write either lands before the write's eviction (and is evicted
/// by it) or is skipped — it can never land after an eviction it never
/// saw and outlive it until the TTL expires. The turn counter is watched
/// the same way: every dispatch reports its turn under the lock, a turn
/// lower than the last one seen is a fresh run's restart and steps the
/// reset epoch, and each entry carries the epoch it was dispatched in.
struct CacheState {
    /// Successful results keyed by `(tool, canonical input)`.
    ///
    /// Mirrors the pre-`CacheState` map verbatim; only the surrounding
    /// epoch moved beside it under the same lock.
    entries: HashMap<CacheKey, CacheEntry>,

    /// Monotonic count of write-class invalidation passes.
    ///
    /// Bumped by [`invalidate_paths`] under the lock; compared by
    /// [`insert`] under the same lock.
    write_epoch: u64,

    /// The turn number of the latest dispatch the cache has seen, if any.
    ///
    /// Replaced on every dispatch entry by [`enter_dispatch`]; a dispatch
    /// reporting a lower turn than this is the first of a fresh run.
    last_turn: Option<usize>,

    /// Monotonic count of turn-counter resets the cache has seen.
    ///
    /// Stepped by [`enter_dispatch`] when a dispatch reports a lower turn
    /// than the last one; stamped on each entry at insertion and read by
    /// [`trim_to_capacity`], which drops the entries of earlier epochs
    /// before choosing a victim among the rest.
    reset_epoch: u64,

    /// Monotonic counter stamped onto each inserted entry's sequence.
    ///
    /// Compared beside `turn_inserted` by [`trim_to_capacity`], so two
    /// entries inserted on the same turn evict in insertion order.
    next_seq: u64,

    /// Most entries this cache keeps before evicting the oldest.
    ///
    /// Set by [`MemoizingMiddleware::with_max_entries`]; defaults to
    /// [`DEFAULT_MAX_ENTRIES`].
    max_entries: usize,
}

impl Default for CacheState {
    /// The empty state, keeping [`DEFAULT_MAX_ENTRIES`] entries.
    ///
    /// Every cache starts here, with no entry, no write behind it, and the
    /// sequence counter at zero; the cap moves only when a host sets it
    /// through `MemoizingMiddleware::with_max_entries`.
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            write_epoch: 0,
            last_turn: None,
            reset_epoch: 0,
            next_seq: 0,
            max_entries: DEFAULT_MAX_ENTRIES,
        }
    }
}

/// Deduplicates repeat tool calls by `(tool_name, hash(canonical input))`.
///
/// On a cache hit (memoized tool + key present + not TTL-expired),
/// returns the prior [`ToolDispatchResult`] with a `[cached]` marker
/// appended and skips the inner dispatch entirely. On a cache miss,
/// runs the tool and stores the result. On a write-class tool call,
/// invalidates cache entries whose paths (per the [`PathExtractor`])
/// intersect the write's paths.
///
/// Only successful results are cached (`is_error == false`); errors
/// always re-run. Entries expire after `ttl_turns` turns.
///
/// # Cache size
///
/// The cache is bounded at [`DEFAULT_MAX_ENTRIES`] entries regardless
/// of the TTL. Lazy TTL expiry only frees a key that is looked up
/// again, so a long session calling a tool with many distinct inputs
/// would otherwise retain every result it ever stored; when an insert
/// would exceed the cap, the entries a turn reset has already expired
/// are dropped first and then the oldest entry (earliest `turn_number`,
/// then earliest insertion) is evicted. Pair a tighter
/// `ttl_turns` with [`with_max_entries`](Self::with_max_entries) when
/// the cached results are large.
///
/// # One turn counter
///
/// The cache reads the turn every dispatch reports, and takes a lower turn
/// than the last one for a fresh run's restart: such an entry is expired
/// on lookup and goes first at the cap. That reading is right for one
/// middleware serving one loop, whose runs number their turns in one
/// series. A middleware shared between sessions that number their turns
/// independently is not partitioned: a lookup compares turn numbers, never
/// sessions, so a session is served another's result whenever the two
/// happen to be on the same turn, while the other's lower counter still
/// reads as a reset and sends the first session's entries to the cap early.
/// Give each such session its own middleware; share one only where the
/// turn numbering is shared and the sessions may see each other's results.
///
/// # Registration
///
/// See the [module docs](self) for the registration pattern.
pub struct MemoizingMiddleware {
    /// Interior-mutable cache, guarded by a `std::sync::Mutex`.
    ///
    /// The lock is held only briefly during lookup / insert / evict —
    /// never across the inner `next.dispatch()` call (which could take
    /// seconds and would serialize all tool calls).
    cache: Mutex<CacheState>,

    /// Exact-match tool names whose results to cache.
    ///
    /// Tools not in this list bypass the cache entirely.
    tools: Vec<String>,

    /// Exact-match tool names that trigger path-aware invalidation.
    ///
    /// After a write tool runs, the cache evicts entries whose paths
    /// intersect the write's paths. Write results themselves are never
    /// cached.
    write_tools: Vec<String>,

    /// The shared path extractor consulted on every cache insert and
    /// every write-class invalidation.
    ///
    /// Required in the constructor; there is no blunt-clear fallback.
    /// Impls are shared via `Arc<dyn PathExtractor>` so the same path
    /// knowledge backs every cache lookup.
    path_extractor: Arc<dyn PathExtractor>,

    /// Max turns a cache entry is valid.
    ///
    /// An entry expires when
    /// `current_turn.saturating_sub(turn_inserted) >= ttl_turns`. So a
    /// `ttl_turns` of 1 means the entry expires on the turn after
    /// insertion — validity spans the insertion turn only.
    ttl_turns: u32,
}

impl MemoizingMiddleware {
    /// Construct a memoizing middleware.
    ///
    /// # Arguments
    ///
    /// - `tools` — exact-match names of tools whose results to cache.
    /// - `write_tools` — exact-match names of tools that trigger
    ///   path-aware invalidation.
    /// - `path_extractor` — required; supplies the per-tool path
    ///   knowledge the framework can't infer.
    /// - `ttl_turns` — max turns a cache entry is valid (entry expires
    ///   when `current_turn - turn_inserted >= ttl_turns`).
    #[must_use]
    pub fn new(
        tools: Vec<String>,
        write_tools: Vec<String>,
        path_extractor: Arc<dyn PathExtractor>,
        ttl_turns: u32,
    ) -> Self {
        Self {
            cache: Mutex::new(CacheState::default()),
            tools,
            write_tools,
            path_extractor,
            ttl_turns,
        }
    }

    /// Cap how many distinct entries the cache keeps.
    ///
    /// Builder-style; the default is [`DEFAULT_MAX_ENTRIES`]. The cap
    /// is clamped to at least one — a cache that can hold nothing
    /// would only pay the bookkeeping. When an insert pushes the
    /// count past the cap, the entries a turn reset has already expired
    /// go first, then the entry with the earliest `turn_number` (then the
    /// earliest insertion) is removed until the cap holds; an existing
    /// cache is trimmed by age when the cap is set.
    #[must_use]
    pub fn with_max_entries(mut self, max_entries: usize) -> Self {
        let state = crate::error::recover_guard(self.cache.get_mut());
        state.max_entries = max_entries.max(1);
        trim_to_capacity(state);
        self
    }
}

impl std::fmt::Debug for MemoizingMiddleware {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (len, max_entries) = {
            let guard = crate::error::recover_guard(self.cache.lock());
            (guard.entries.len(), guard.max_entries)
        };
        f.debug_struct("MemoizingMiddleware")
            .field("cache_entries", &len)
            .field("max_entries", &max_entries)
            .field("tools", &self.tools)
            .field("write_tools", &self.write_tools)
            .field("ttl_turns", &self.ttl_turns)
            .finish_non_exhaustive()
    }
}

impl ToolMiddleware for MemoizingMiddleware {
    fn name(&self) -> &'static str {
        "memoize"
    }

    fn dispatch<'a>(
        &'a self,
        ctx: &'a mut ToolDispatchContext,
        next: &'a ToolPipeline,
    ) -> Pin<Box<dyn Future<Output = ToolDispatchResult> + Send + 'a>> {
        let is_memoized = self.tools.iter().any(|t| t == &ctx.tool_name);
        let is_write = self.write_tools.iter().any(|t| t == &ctx.tool_name);
        let key = if is_memoized {
            Some(make_key(&ctx.tool_name, &ctx.input))
        } else {
            None
        };
        let input_at_key = is_memoized.then(|| ctx.input.clone());
        let ttl_turns = self.ttl_turns;
        let current_turn = ctx.turn_number;
        let epochs_at_dispatch = is_memoized.then(|| enter_dispatch(&self.cache, current_turn));

        Box::pin(async move {
            if is_memoized
                && let Some(key) = key.as_ref()
                && let Some(cached) = lookup_fresh(&self.cache, key, current_turn, ttl_turns)
            {
                let mut result = cached;
                append_cached_marker(&mut result.output);
                result.tool_call_id.clone_from(&ctx.call_id);
                result.gate = None;
                tracing::debug!(
                    target: "loopctl::metrics",
                    metric = "loopctl.memoize.hits",
                    "a memoized tool answered from cache and skipped dispatch"
                );
                return result;
            }
            record_cache_miss(is_memoized);

            let result = next.dispatch(ctx).await;

            if is_write && !result.is_error {
                let write_paths = self.path_extractor.paths_with_cwd(
                    &ctx.tool_name,
                    &ctx.input,
                    &ctx.tool_context.cwd,
                );
                invalidate_paths(&self.cache, &write_paths);
            } else if is_memoized && !result.is_error {
                let input = input_at_key.as_ref().unwrap_or(&ctx.input);
                let paths = self.path_extractor.paths_with_cwd(
                    &ctx.tool_name,
                    input,
                    &ctx.tool_context.cwd,
                );
                if let (Some(key), Some((epoch, reset_epoch))) = (key, epochs_at_dispatch) {
                    insert(
                        &self.cache,
                        key,
                        result.clone(),
                        current_turn,
                        paths,
                        epoch,
                        reset_epoch,
                    );
                }
            }

            result
        })
    }
}

/// Build a `CacheKey` for `(tool_name, input)`.
///
/// The input is canonicalized via `serde_json::to_string` (which, with
/// the default `BTreeMap`-backed `serde_json::Map`, sorts object keys
/// alphabetically — so semantically-equal inputs hash equally regardless
/// of key order) and then hashed with `DefaultHasher`. The
/// canonicalization relies on that default map: enabling the
/// `preserve_order` feature anywhere in the dependency graph would
/// silently break key equality for reordered objects.
fn make_key(tool_name: &str, input: &Value) -> CacheKey {
    let canonical = serde_json::to_string(input).unwrap_or_default();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    canonical.hash(&mut hasher);
    CacheKey {
        tool_name: tool_name.to_string(),
        input_hash: hasher.finish(),
    }
}

/// Count a memoized tool's cache miss.
///
/// Backs `loopctl.memoize.misses`. Reaching the miss arm with the call
/// memoized means the lookup found nothing — absent, or present but
/// TTL-expired and evicted by the lookup itself. A tool this middleware
/// does not track is not a miss: it was never a candidate, so counting it
/// would make the hits/misses ratio measure the middleware's configuration
/// rather than its usefulness. The counter therefore stays silent for an
/// untracked tool, and the pair reads as the value of the tracked set.
fn record_cache_miss(is_memoized: bool) {
    if is_memoized {
        tracing::debug!(
            target: "loopctl::metrics",
            metric = "loopctl.memoize.misses",
            "a memoized tool found nothing cached and dispatched for real"
        );
    }
}

/// Whether an entry has outlived its TTL at `current_turn`.
///
/// A turn counter that moved *backwards* — a fresh run reusing this
/// middleware with its count reset — reads as expired too. The
/// saturating subtraction this replaces made such a reset look like an
/// age of zero, so a result stored on a previous run's later turn was
/// served as fresh until the new count climbed past it.
fn is_expired(current_turn: usize, inserted_at: usize, ttl_turns: u32) -> bool {
    predates_turn_reset(current_turn, inserted_at)
        || current_turn.saturating_sub(inserted_at) >= ttl_turns as usize
}

/// Whether `inserted_at` lies beyond the current turn, as it does once a
/// fresh run has restarted the turn counter.
///
/// The condition [`is_expired`] reads as expiry and the capacity eviction
/// reads as dead weight: such an entry's turn is in the previous run's
/// numbering, so it never becomes fresh again and never deserves to
/// outlive a live entry at the cap.
fn predates_turn_reset(current_turn: usize, inserted_at: usize) -> bool {
    current_turn < inserted_at
}

/// Look up a key in the cache, returning a cloned entry only if it
/// exists and is not TTL-expired. Stale entries are evicted as a side
/// effect of the lookup (lazy expiry).
fn lookup_fresh(
    cache: &Mutex<CacheState>,
    key: &CacheKey,
    current_turn: usize,
    ttl_turns: u32,
) -> Option<ToolDispatchResult> {
    let mut guard = crate::error::recover_guard(cache.lock());
    if let Some(entry) = guard.entries.get(key)
        && is_expired(current_turn, entry.turn_inserted, ttl_turns)
    {
        guard.entries.remove(key);
        return None;
    }
    guard.entries.get(key).map(|e| e.result.clone())
}

/// Insert a successful tool result into the cache.
///
/// Stores the result under the computed key alongside the turn it was
/// inserted and the paths the call touched. If an entry with the same
/// key already exists (e.g. the same call was made earlier and the
/// entry wasn't TTL-evicted or path-invalidated in between), it is
/// replaced — the newer result wins.
///
/// `epoch_at_dispatch` is the invalidation epoch captured when the
/// dispatch started; when a write-class invalidation has bumped the
/// epoch since (a write may have completed while this call was in
/// flight), the insert is skipped — the computed result may reflect
/// pre-write state and would otherwise outlive the invalidation until
/// the TTL expires. `reset_epoch_at_dispatch` is the reset epoch captured
/// at the same moment and is only stamped on the entry, for the trim.
/// Returns whether the entry was stored.
fn insert(
    cache: &Mutex<CacheState>,
    key: CacheKey,
    result: ToolDispatchResult,
    turn_inserted: usize,
    paths: Vec<String>,
    epoch_at_dispatch: u64,
    reset_epoch_at_dispatch: u64,
) -> bool {
    let mut guard = crate::error::recover_guard(cache.lock());
    if guard.write_epoch != epoch_at_dispatch {
        return false;
    }
    let seq = guard.next_seq;
    guard.next_seq = guard.next_seq.saturating_add(1);
    guard.entries.insert(
        key,
        CacheEntry {
            result,
            turn_inserted,
            paths,
            seq,
            reset_epoch: reset_epoch_at_dispatch,
        },
    );
    trim_to_capacity(&mut guard);
    true
}

/// Note a dispatch of turn `turn` at its entry, and read both epochs it
/// is dispatched under.
///
/// Under the lock: a turn lower than the last one a dispatch reported is a
/// fresh run's restart, so the reset epoch steps; the latest turn is then
/// this one. The write epoch is read beside it. Deciding the reset here —
/// from the order dispatches *start* in, which a run keeps monotonic — is
/// what keeps a slow call's completion from reading as one: its result
/// arrives carrying the epoch it started in, whatever turn the run has
/// reached since.
fn enter_dispatch(cache: &Mutex<CacheState>, turn: usize) -> (u64, u64) {
    let mut guard = crate::error::recover_guard(cache.lock());
    if guard.last_turn.is_some_and(|last| turn < last) {
        guard.reset_epoch = guard.reset_epoch.saturating_add(1);
    }
    guard.last_turn = Some(turn);
    (guard.write_epoch, guard.reset_epoch)
}

/// Evict the oldest entries until the state holds at most its cap.
///
/// "Oldest" is the smallest `(turn_number, insertion sequence)` pair:
/// TTL expiry is lazy and only touches a key someone looks up again, so
/// without this bound every distinct input ever seen would stay
/// allocated for the life of the middleware. Over the cap, the entries of
/// earlier reset epochs are dropped first: their turns belong to the
/// previous run's numbering, so after the counter restarted they sort
/// *after* every fresh entry, and the fresh one would otherwise be the
/// victim of its own insert, over and over, until the counter caught up.
/// The epoch each entry was dispatched in decides it, never the turn the
/// inserting call was dispatched on — a slow call finishing on a later
/// turn is no reset, and its own entry is the one that goes.
fn trim_to_capacity(state: &mut CacheState) {
    if state.entries.len() > state.max_entries {
        let current = state.reset_epoch;
        state
            .entries
            .retain(|_, entry| entry.reset_epoch == current);
    }
    while state.entries.len() > state.max_entries {
        let Some(victim) = state
            .entries
            .iter()
            .min_by_key(|(_, entry)| (entry.turn_inserted, entry.seq))
            .map(|(key, _)| key.clone())
        else {
            break;
        };
        state.entries.remove(&victim);
    }
}

/// Read the current invalidation epoch under the cache lock.
///
/// For the tests that insert entries directly: the dispatch path reads
/// both epochs through [`enter_dispatch`] under one hold instead, and
/// [`insert`] compares the one it captured with the live value to detect a
/// write-class invalidation that landed while the call ran.
#[cfg(test)]
fn current_epoch(cache: &Mutex<CacheState>) -> u64 {
    crate::error::recover_guard(cache.lock()).write_epoch
}

/// Evict entries whose paths intersect any of `write_paths`.
///
/// Intersection is exact string equality — no prefix or glob logic.
/// An empty `write_paths` set evicts nothing (a write that touches no
/// known paths can't path-invalidate anything) and bumps no epoch.
/// A real eviction also bumps the invalidation epoch so in-flight
/// cache misses computed against pre-write state are not inserted
/// afterwards (see [`insert`]).
fn invalidate_paths(cache: &Mutex<CacheState>, write_paths: &[String]) {
    if write_paths.is_empty() {
        return;
    }
    let write_set: HashSet<&str> = write_paths.iter().map(String::as_str).collect();
    let mut guard = crate::error::recover_guard(cache.lock());
    guard
        .entries
        .retain(|_, entry| !entry.paths.iter().any(|p| write_set.contains(p.as_str())));
    guard.write_epoch = guard.write_epoch.saturating_add(1);
}

/// Append the `[cached]` marker to a `ToolContent`.
///
/// For `Text`, the marker is appended to the existing string. For
/// `Multipart`, a new `Text { text: "[cached]" }` part is pushed.
fn append_cached_marker(output: &mut ToolContent) {
    match output {
        ToolContent::Text(s) => s.push_str("\n[cached]"),
        ToolContent::Multipart(parts) => parts.push(ToolContentPart::Text {
            text: "[cached]".to_string(),
        }),
    }
}

mod builtin;
pub use builtin::WritePathExtractor;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cancel::CancelSignal;
    use crate::message::ToolContent;
    use crate::middleware::{OutputLimitMiddleware, ToolDispatchContext, ToolPipeline};
    use crate::tool::{PermissionCheck, ToolContext, ToolRegistry};
    use std::future::Future;
    use std::sync::Arc;
    use std::time::Duration;

    /// A `PathExtractor` that reads `input.path` for memoized tools
    /// and `input.path` for write tools. Returns `[]` otherwise.
    struct PathFromInput;

    impl PathExtractor for PathFromInput {
        fn paths(&self, _tool_name: &str, input: &Value) -> Vec<String> {
            input
                .get("path")
                .and_then(Value::as_str)
                .map(std::string::ToString::to_string)
                .into_iter()
                .collect()
        }
    }

    /// A `PathExtractor` that returns `[]` for everything — no path
    /// invalidation possible. Useful for TTL-only tests.
    struct NoPaths;
    impl PathExtractor for NoPaths {
        fn paths(&self, _: &str, _: &Value) -> Vec<String> {
            Vec::new()
        }
    }

    /// A middleware that short-circuits with a fixed result, counting
    /// how many times it was dispatched.
    struct FixedOutputMiddleware {
        output: ToolContent,
        is_error: bool,
        call_count: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ToolMiddleware for FixedOutputMiddleware {
        fn name(&self) -> &'static str {
            "fixed_output"
        }
        fn dispatch<'a>(
            &'a self,
            _ctx: &'a mut ToolDispatchContext,
            _next: &'a ToolPipeline,
        ) -> Pin<Box<dyn Future<Output = ToolDispatchResult> + Send + 'a>> {
            let output = self.output.clone();
            let is_error = self.is_error;
            let count = self.call_count.clone();
            Box::pin(async move {
                count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                ToolDispatchResult {
                    output,
                    is_error,
                    resolved_tool_name: String::new(),
                    tool_call_id: "fixture_call_id".to_string(),
                    duration: Duration::ZERO,
                    display_hint: None,
                    retention: None,
                    gate: None,
                }
            })
        }
    }

    /// Like `FixedOutputMiddleware`, but returns a different result
    /// depending on whether the tool is "Read" or "Write". Needed for
    /// tests that exercise the write-invalidation path in a single
    /// shared pipeline (shared cache).
    struct RoutingFixedOutputMiddleware {
        read_output: ToolContent,
        write_output: ToolContent,
        write_is_error: bool,
        call_count: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ToolMiddleware for RoutingFixedOutputMiddleware {
        fn name(&self) -> &'static str {
            "routing_fixed_output"
        }
        fn dispatch<'a>(
            &'a self,
            ctx: &'a mut ToolDispatchContext,
            _next: &'a ToolPipeline,
        ) -> Pin<Box<dyn Future<Output = ToolDispatchResult> + Send + 'a>> {
            let (output, is_error) = if ctx.tool_name == "Write" {
                (self.write_output.clone(), self.write_is_error)
            } else {
                (self.read_output.clone(), false)
            };
            let count = self.call_count.clone();
            Box::pin(async move {
                count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                ToolDispatchResult {
                    output,
                    is_error,
                    resolved_tool_name: String::new(),
                    tool_call_id: "fixture_call_id".to_string(),
                    duration: Duration::ZERO,
                    display_hint: None,
                    retention: None,
                    gate: None,
                }
            })
        }
    }

    fn make_middleware(extractor: Arc<dyn PathExtractor>, ttl: u32) -> MemoizingMiddleware {
        MemoizingMiddleware::new(
            vec!["Read".to_string()],
            vec!["Write".to_string()],
            extractor,
            ttl,
        )
    }

    fn pipeline(
        mw: MemoizingMiddleware,
        output: ToolContent,
        is_error: bool,
    ) -> (ToolPipeline, Arc<std::sync::atomic::AtomicUsize>) {
        let call_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let registry = Arc::new(ToolRegistry::new());
        let pipeline = ToolPipeline::builder()
            .with_middleware(mw)
            .with_middleware(FixedOutputMiddleware {
                output,
                is_error,
                call_count: call_count.clone(),
            })
            .with_core(registry)
            .build()
            .expect("pipeline builds");
        (pipeline, call_count)
    }

    fn ctx_for(tool_name: &str, input: Value, turn: usize) -> ToolDispatchContext {
        ToolDispatchContext {
            tool_name: tool_name.to_string(),
            input,
            call_id: "c1".to_string(),
            turn_number: turn,
            cancel: Arc::new(CancelSignal::new()),
            permission: PermissionCheck::Allow,
            tool_context: ToolContext::default(),
        }
    }

    #[tokio::test]
    async fn repeat_read_returns_cached() {
        let mw = make_middleware(Arc::new(PathFromInput), 10);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("file contents"), false);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 0);
        let first = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 1);
        let second = pipeline.dispatch(&mut ctx).await;
        // Inner dispatch not called on a cache hit.
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "second call should hit the cache, not the inner dispatch"
        );
        assert!(
            second.output.to_string().contains("[cached]"),
            "second call output should carry [cached]: {}",
            second.output
        );
        // First call (the cache miss) should not carry [cached].
        assert!(
            !first.output.to_string().contains("[cached]"),
            "first call output should not carry [cached]"
        );
    }

    #[tokio::test]
    async fn cache_hit_returns_requesting_call_id() {
        let mw = make_middleware(Arc::new(PathFromInput), 10);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("file contents"), false);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 0);
        ctx.call_id = "call_first".to_string();
        let first = pipeline.dispatch(&mut ctx).await;

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 1);
        ctx.call_id = "call_second".to_string();
        let second = pipeline.dispatch(&mut ctx).await;

        assert_eq!(
            second.tool_call_id, "call_second",
            "a cache hit must answer the requesting call, not replay the \
             first call's id"
        );
        assert_eq!(
            first.tool_call_id, "fixture_call_id",
            "a miss passes the inner result through untouched"
        );
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "the second call was served from the cache"
        );
    }

    #[tokio::test]
    async fn different_input_not_cached() {
        let mw = make_middleware(Arc::new(PathFromInput), 10);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("content"), false);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "a.rs"}), 0);
        let _ = pipeline.dispatch(&mut ctx).await;

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "b.rs"}), 1);
        let _ = pipeline.dispatch(&mut ctx).await;

        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "different input should be a cache miss — inner dispatched twice"
        );
    }

    #[tokio::test]
    async fn write_invalidates_path_matching_cache() {
        let mw = make_middleware(Arc::new(PathFromInput), 10);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("ok"), false);

        // Read(foo.rs) — cached.
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 0);
        let _ = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // Write(bar.rs) — should NOT invalidate the Read(foo.rs) entry.
        let mut ctx = ctx_for("Write", serde_json::json!({"path": "bar.rs"}), 1);
        let _ = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);

        // Read(foo.rs) again — should still be cached (Write was to bar.rs).
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 2);
        let r = pipeline.dispatch(&mut ctx).await;
        assert!(
            r.output.to_string().contains("[cached]"),
            "Read(foo.rs) should still be cached after Write(bar.rs): {}",
            r.output
        );

        // Write(foo.rs) — should invalidate the Read(foo.rs) entry.
        let mut ctx = ctx_for("Write", serde_json::json!({"path": "foo.rs"}), 3);
        let _ = pipeline.dispatch(&mut ctx).await;

        // Read(foo.rs) again — should re-run (cache invalidated).
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 4);
        let r = pipeline.dispatch(&mut ctx).await;
        assert!(
            !r.output.to_string().contains("[cached]"),
            "Read(foo.rs) should re-run after Write(foo.rs): {}",
            r.output
        );
    }

    #[tokio::test]
    async fn ttl_expiry() {
        // ttl_turns = 2: entry inserted at turn 0 is fresh at turn 1,
        // expired at turn 2 (>= ttl_turns).
        let mw = make_middleware(Arc::new(PathFromInput), 2);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("v"), false);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x"}), 0);
        let _ = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // Turn 1 — fresh, should hit.
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x"}), 1);
        let r = pipeline.dispatch(&mut ctx).await;
        assert!(
            r.output.to_string().contains("[cached]"),
            "should be fresh at turn 1"
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // Turn 2 — expired (1 - 0 = 1, not >= 2; but 2 - 0 = 2 >= 2). Re-runs.
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x"}), 2);
        let r = pipeline.dispatch(&mut ctx).await;
        assert!(
            !r.output.to_string().contains("[cached]"),
            "should be expired at turn 2 (2-0 >= ttl_turns=2): {}",
            r.output
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn non_memoized_tool_passes_through() {
        let mw = make_middleware(Arc::new(PathFromInput), 10);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("grep result"), false);

        // Grep is not in the memoize list (only Read is).
        let mut ctx = ctx_for("Grep", serde_json::json!({"pattern": "foo"}), 0);
        let _ = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        let mut ctx = ctx_for("Grep", serde_json::json!({"pattern": "foo"}), 1);
        let r = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert!(
            !r.output.to_string().contains("[cached]"),
            "non-memoized tool should never carry [cached]"
        );
    }

    #[tokio::test]
    async fn write_tool_result_not_cached() {
        let mw = make_middleware(Arc::new(PathFromInput), 10);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("wrote"), false);

        // Write is a write tool, not a memoized tool.
        let mut ctx = ctx_for("Write", serde_json::json!({"path": "x"}), 0);
        let r1 = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(
            !r1.output.to_string().contains("[cached]"),
            "write tool should never be cached"
        );

        let mut ctx = ctx_for("Write", serde_json::json!({"path": "x"}), 1);
        let r2 = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert!(
            !r2.output.to_string().contains("[cached]"),
            "write tool should never be cached"
        );
    }

    #[tokio::test]
    async fn error_result_not_cached() {
        let mw = make_middleware(Arc::new(PathFromInput), 10);
        let (pipeline, calls) = pipeline(
            mw,
            ToolContent::from_string("file not found"),
            true, // is_error
        );

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "missing"}), 0);
        let _ = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "missing"}), 1);
        let _ = pipeline.dispatch(&mut ctx).await;
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "error result should not be cached — second call re-ran"
        );
    }

    #[tokio::test]
    async fn cached_marker_format_text_and_multipart() {
        // Text variant.
        let mw_text = make_middleware(Arc::new(NoPaths), 10);
        let (p_text, _) = pipeline(mw_text, ToolContent::from_string("t"), false);
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "a"}), 0);
        let _ = p_text.dispatch(&mut ctx).await;
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "a"}), 1);
        let r = p_text.dispatch(&mut ctx).await;
        match r.output {
            ToolContent::Text(s) => assert!(s.ends_with("\n[cached]"), "text marker: {s}"),
            ToolContent::Multipart(parts) => {
                panic!("expected Text, got Multipart with {} parts", parts.len())
            }
        }

        // Multipart variant.
        let mw2 = make_middleware(Arc::new(NoPaths), 10);
        let existing = ToolContent::from_multipart(vec![ToolContentPart::Text {
            text: "original".to_string(),
        }]);
        let (p_multi, _) = pipeline(mw2, existing, false);
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "b"}), 0);
        let _ = p_multi.dispatch(&mut ctx).await;
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "b"}), 1);
        let r = p_multi.dispatch(&mut ctx).await;
        match r.output {
            ToolContent::Multipart(parts) => {
                assert_eq!(parts.len(), 2, "should have original + [cached] part");
                match &parts[1] {
                    ToolContentPart::Text { text } => {
                        assert_eq!(text, "[cached]", "multipart marker part: {text}");
                    }
                    ToolContentPart::Image { .. } => panic!("expected Text part, got Image"),
                }
            }
            ToolContent::Text(t) => panic!("expected Multipart, got Text: {t}"),
        }
    }

    #[tokio::test]
    async fn cache_key_canonicalizes_input_key_order() {
        let mw = make_middleware(Arc::new(NoPaths), 10);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("ok"), false);

        // Same logical input, different key order.
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x", "limit": 10}), 0);
        let _ = pipeline.dispatch(&mut ctx).await;

        let mut ctx = ctx_for("Read", serde_json::json!({"limit": 10, "path": "x"}), 1);
        let r = pipeline.dispatch(&mut ctx).await;

        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "different key order, same logical input should hit the cache"
        );
        assert!(
            r.output.to_string().contains("[cached]"),
            "should be cached despite key-order difference"
        );
    }

    #[test]
    fn memoize_middleware_name() {
        let mw = MemoizingMiddleware::new(vec![], vec![], Arc::new(NoPaths), 5);
        assert_eq!(mw.name(), "memoize");
    }

    #[test]
    fn make_key_same_input_same_hash() {
        let k1 = make_key("Read", &serde_json::json!({"path": "foo.rs"}));
        let k2 = make_key("Read", &serde_json::json!({"path": "foo.rs"}));
        assert_eq!(k1, k2, "identical inputs must produce identical keys");
    }

    #[test]
    fn make_key_different_tool_different_hash() {
        let k1 = make_key("Read", &serde_json::json!({"path": "foo.rs"}));
        let k2 = make_key("Grep", &serde_json::json!({"path": "foo.rs"}));
        assert_ne!(k1, k2, "different tool names must produce different keys");
    }

    #[test]
    fn make_key_different_input_different_hash() {
        let k1 = make_key("Read", &serde_json::json!({"path": "foo.rs"}));
        let k2 = make_key("Read", &serde_json::json!({"path": "bar.rs"}));
        assert_ne!(k1, k2, "different inputs must produce different keys");
    }

    #[test]
    fn lookup_fresh_returns_none_on_miss() {
        let cache = Mutex::new(CacheState::default());
        let key = make_key("Read", &serde_json::json!({"path": "x"}));
        let result = lookup_fresh(&cache, &key, 0, 10);
        assert!(result.is_none(), "empty cache should miss");
    }

    #[test]
    fn lookup_fresh_returns_result_on_hit() {
        let cache = Mutex::new(CacheState::default());
        let key = make_key("Read", &serde_json::json!({"path": "x"}));
        insert(
            &cache,
            key.clone(),
            ToolDispatchResult {
                tool_call_id: String::new(),
                output: ToolContent::from_string("content"),
                is_error: false,
                duration: Duration::ZERO,
                resolved_tool_name: String::new(),
                display_hint: None,
                retention: None,
                gate: None,
            },
            0,
            vec![],
            0,
            0,
        );
        let result = lookup_fresh(&cache, &key, 1, 10);
        assert!(result.is_some(), "fresh entry should hit");
    }

    #[test]
    fn lookup_fresh_expires_and_evicts_stale_entry() {
        let cache = Mutex::new(CacheState::default());
        let key = make_key("Read", &serde_json::json!({"path": "x"}));
        insert(
            &cache,
            key.clone(),
            ToolDispatchResult {
                tool_call_id: String::new(),
                output: ToolContent::from_string("content"),
                is_error: false,
                duration: Duration::ZERO,
                resolved_tool_name: String::new(),
                display_hint: None,
                retention: None,
                gate: None,
            },
            0,
            vec![],
            0,
            0,
        );
        // ttl_turns=2: entry inserted at turn 0 is fresh at turn 1
        // (1-0=1 < 2), expired at turn 2 (2-0=2 >= 2).
        assert!(
            lookup_fresh(&cache, &key, 1, 2).is_some(),
            "should be fresh at turn 1"
        );
        assert!(
            lookup_fresh(&cache, &key, 2, 2).is_none(),
            "should be expired at turn 2"
        );
        // Lazy eviction: the entry should have been removed by the lookup.
        let guard = crate::error::recover_guard(cache.lock());
        assert!(
            guard.entries.is_empty(),
            "expired entry should be evicted from cache"
        );
    }

    #[test]
    fn insert_stores_entry_and_replace_overwrites() {
        let cache = Mutex::new(CacheState::default());
        let key = make_key("Read", &serde_json::json!({"path": "x"}));
        insert(
            &cache,
            key.clone(),
            ToolDispatchResult {
                tool_call_id: String::new(),
                output: ToolContent::from_string("first"),
                is_error: false,
                duration: Duration::ZERO,
                resolved_tool_name: String::new(),
                display_hint: None,
                retention: None,
                gate: None,
            },
            0,
            vec![],
            0,
            0,
        );
        insert(
            &cache,
            key.clone(),
            ToolDispatchResult {
                tool_call_id: String::new(),
                output: ToolContent::from_string("second"),
                is_error: false,
                duration: Duration::ZERO,
                resolved_tool_name: String::new(),
                display_hint: None,
                retention: None,
                gate: None,
            },
            1,
            vec![],
            0,
            0,
        );
        let result = lookup_fresh(&cache, &key, 2, 10).unwrap();
        match result.output {
            ToolContent::Text(s) => assert_eq!(s, "second", "second insert should overwrite"),
            ToolContent::Multipart(parts) => {
                panic!("expected Text, got Multipart with {} parts", parts.len())
            }
        }
    }

    #[test]
    fn invalidate_paths_removes_overlapping_entries() {
        let cache = Mutex::new(CacheState::default());
        let key_a = make_key("Read", &serde_json::json!({"path": "a.rs"}));
        let key_b = make_key("Read", &serde_json::json!({"path": "b.rs"}));
        let result = ToolDispatchResult {
            tool_call_id: String::new(),
            output: ToolContent::from_string("content"),
            is_error: false,
            duration: Duration::ZERO,
            resolved_tool_name: String::new(),
            display_hint: None,
            retention: None,
            gate: None,
        };
        insert(
            &cache,
            key_a.clone(),
            result.clone(),
            0,
            vec!["a.rs".to_string()],
            0,
            0,
        );
        insert(
            &cache,
            key_b.clone(),
            result,
            0,
            vec!["b.rs".to_string()],
            0,
            0,
        );

        // Write to a.rs should evict key_a but not key_b.
        invalidate_paths(&cache, &["a.rs".to_string()]);

        let guard = crate::error::recover_guard(cache.lock());
        assert!(
            !guard.entries.contains_key(&key_a),
            "overlapping entry should be evicted"
        );
        assert!(
            guard.entries.contains_key(&key_b),
            "non-overlapping entry should survive"
        );
    }

    #[test]
    fn invalidate_paths_noop_on_empty_write_paths() {
        let cache = Mutex::new(CacheState::default());
        let key = make_key("Read", &serde_json::json!({"path": "x"}));
        insert(
            &cache,
            key,
            ToolDispatchResult {
                tool_call_id: String::new(),
                output: ToolContent::from_string("content"),
                is_error: false,
                duration: Duration::ZERO,
                resolved_tool_name: String::new(),
                display_hint: None,
                retention: None,
                gate: None,
            },
            0,
            vec!["x".to_string()],
            0,
            0,
        );
        invalidate_paths(&cache, &[]);
        let guard = crate::error::recover_guard(cache.lock());
        assert_eq!(
            guard.entries.len(),
            1,
            "empty write_paths should evict nothing"
        );
    }

    #[test]
    fn invalidate_paths_evicts_all_matching() {
        let cache = Mutex::new(CacheState::default());
        let result = ToolDispatchResult {
            tool_call_id: String::new(),
            output: ToolContent::from_string("content"),
            is_error: false,
            duration: Duration::ZERO,
            resolved_tool_name: String::new(),
            display_hint: None,
            retention: None,
            gate: None,
        };
        // Two entries both touching "shared.rs".
        let k1 = make_key(
            "Read",
            &serde_json::json!({"path": "shared.rs", "limit": 10}),
        );
        let k2 = make_key(
            "Grep",
            &serde_json::json!({"path": "shared.rs", "pattern": "foo"}),
        );
        insert(
            &cache,
            k1,
            result.clone(),
            0,
            vec!["shared.rs".to_string()],
            0,
            0,
        );
        insert(&cache, k2, result, 0, vec!["shared.rs".to_string()], 0, 0);

        invalidate_paths(&cache, &["shared.rs".to_string()]);
        let guard = crate::error::recover_guard(cache.lock());
        assert!(
            guard.entries.is_empty(),
            "both entries touch shared.rs — both evicted"
        );
    }

    #[tokio::test]
    async fn ttl_of_zero_caches_nothing() {
        let mw = make_middleware(Arc::new(PathFromInput), 0);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("file contents"), false);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 0);
        let first = pipeline.dispatch(&mut ctx).await;
        assert!(
            matches!(&first.output, ToolContent::Text(t) if t.contains("file contents")),
            "the first call executes the tool"
        );

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 0);
        let second = pipeline.dispatch(&mut ctx).await;
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "a ttl of zero expires every entry immediately — no call is ever served from the cache"
        );
        assert!(
            matches!(&second.output, ToolContent::Text(t) if t.contains("file contents")),
            "the second call re-executes the tool"
        );
    }

    #[test]
    fn insert_after_invalidation_is_skipped() {
        let cache = Mutex::new(CacheState::default());
        let key = make_key("Read", &serde_json::json!({"path": "x"}));
        let result = ToolDispatchResult {
            tool_call_id: String::new(),
            output: ToolContent::from_string("content"),
            is_error: false,
            duration: Duration::ZERO,
            resolved_tool_name: String::new(),
            display_hint: None,
            retention: None,
            gate: None,
        };
        let epoch = current_epoch(&cache);
        invalidate_paths(&cache, &["x".to_string()]);
        assert_eq!(
            current_epoch(&cache),
            epoch.saturating_add(1),
            "an eviction bumps the invalidation epoch"
        );
        assert!(
            !insert(&cache, key, result, 0, vec!["x".to_string()], epoch, 0),
            "an insert whose dispatch predated the invalidation must be skipped"
        );
        assert!(
            crate::error::recover_guard(cache.lock()).entries.is_empty(),
            "no entry may land after an unseen eviction"
        );
    }

    #[test]
    fn insert_at_the_current_epoch_is_stored() {
        let cache = Mutex::new(CacheState::default());
        let key = make_key("Read", &serde_json::json!({"path": "x"}));
        let result = ToolDispatchResult {
            tool_call_id: String::new(),
            output: ToolContent::from_string("content"),
            is_error: false,
            duration: Duration::ZERO,
            resolved_tool_name: String::new(),
            display_hint: None,
            retention: None,
            gate: None,
        };
        let epoch = current_epoch(&cache);
        assert!(
            insert(
                &cache,
                key.clone(),
                result,
                0,
                vec!["x".to_string()],
                epoch,
                0
            ),
            "an insert at the current epoch must be stored"
        );
        assert!(
            crate::error::recover_guard(cache.lock())
                .entries
                .contains_key(&key),
            "the entry must be present"
        );
    }

    #[tokio::test]
    async fn cache_hit_through_outer_cap_re_applies_the_limit() {
        struct LongOutputMiddleware;
        impl ToolMiddleware for LongOutputMiddleware {
            fn name(&self) -> &'static str {
                "long_output"
            }
            fn dispatch<'a>(
                &'a self,
                _ctx: &'a mut ToolDispatchContext,
                _next: &'a ToolPipeline,
            ) -> Pin<Box<dyn Future<Output = ToolDispatchResult> + Send + 'a>> {
                Box::pin(async {
                    ToolDispatchResult {
                        output: ToolContent::from_string("x".repeat(100)),
                        is_error: false,
                        resolved_tool_name: String::new(),
                        tool_call_id: String::new(),
                        duration: Duration::ZERO,
                        display_hint: None,
                        retention: None,
                        gate: None,
                    }
                })
            }
        }

        let memoize = make_middleware(Arc::new(NoopPathExtractor), 10);
        let registry = Arc::new(ToolRegistry::new());
        let pipeline = ToolPipeline::builder()
            .with_middleware(OutputLimitMiddleware::new(20))
            .with_middleware(memoize)
            .with_middleware(LongOutputMiddleware)
            .with_core(registry)
            .build()
            .expect("pipeline builds");

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x"}), 0);
        let first = pipeline.dispatch(&mut ctx).await;
        let first_len = match &first.output {
            ToolContent::Text(text) => text.chars().count(),
            ToolContent::Multipart(_) => 0,
        };
        assert_eq!(first_len, 20, "the miss is capped at exactly 20 chars");

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x"}), 1);
        let second = pipeline.dispatch(&mut ctx).await;
        let second_text = match &second.output {
            ToolContent::Text(text) => text.clone(),
            ToolContent::Multipart(_) => String::new(),
        };
        let second_len = second_text.chars().count();
        assert!(
            second_text.contains("[truncated]"),
            "the cap truncates the cached result: {second_text:?}"
        );
        assert_eq!(
            second_len, 20,
            "the cached 100-char result flows back through the outer cap — \
             re-capped to exactly 20, no bypass: got {second_text:?}"
        );
    }

    #[tokio::test]
    async fn cache_hit_preserves_the_original_call_duration() {
        struct SlowOutputMiddleware;
        impl ToolMiddleware for SlowOutputMiddleware {
            fn name(&self) -> &'static str {
                "slow_output"
            }
            fn dispatch<'a>(
                &'a self,
                _ctx: &'a mut ToolDispatchContext,
                _next: &'a ToolPipeline,
            ) -> Pin<Box<dyn Future<Output = ToolDispatchResult> + Send + 'a>> {
                Box::pin(async {
                    ToolDispatchResult {
                        output: ToolContent::from_string("content"),
                        is_error: false,
                        resolved_tool_name: String::new(),
                        tool_call_id: String::new(),
                        duration: Duration::from_millis(250),
                        display_hint: None,
                        retention: None,
                        gate: None,
                    }
                })
            }
        }

        let memoize = make_middleware(Arc::new(NoopPathExtractor), 10);
        let registry = Arc::new(ToolRegistry::new());
        let pipeline = ToolPipeline::builder()
            .with_middleware(memoize)
            .with_middleware(SlowOutputMiddleware)
            .with_core(registry)
            .build()
            .expect("pipeline builds");

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x"}), 0);
        let first = pipeline.dispatch(&mut ctx).await;
        assert_eq!(
            first.duration,
            Duration::from_millis(250),
            "the miss reports the tool's own duration"
        );
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x"}), 1);
        let second = pipeline.dispatch(&mut ctx).await;
        assert_eq!(
            second.duration,
            Duration::from_millis(250),
            "a hit must preserve the cached duration so health statistics \
             track the real tool latency, not a zero-cost lookup"
        );
    }

    #[test]
    fn append_cached_marker_text() {
        let mut content = ToolContent::from_string("hello");
        append_cached_marker(&mut content);
        match content {
            ToolContent::Text(s) => assert!(s.ends_with("\n[cached]"), "marker appended: {s}"),
            ToolContent::Multipart(parts) => {
                panic!("expected Text, got Multipart with {} parts", parts.len())
            }
        }
    }

    #[test]
    fn append_cached_marker_multipart() {
        let mut content = ToolContent::from_multipart(vec![ToolContentPart::Text {
            text: "original".to_string(),
        }]);
        append_cached_marker(&mut content);
        match content {
            ToolContent::Multipart(parts) => {
                assert_eq!(parts.len(), 2, "should push a new part");
                match &parts[1] {
                    ToolContentPart::Text { text } => {
                        assert_eq!(text, "[cached]", "marker text: {text}");
                    }
                    ToolContentPart::Image { .. } => panic!("expected Text part, got Image"),
                }
            }
            ToolContent::Text(t) => panic!("expected Multipart, got Text: {t}"),
        }
    }

    #[test]
    fn append_cached_marker_empty_text() {
        let mut content = ToolContent::from_string("");
        append_cached_marker(&mut content);
        match content {
            ToolContent::Text(s) => assert_eq!(s, "\n[cached]", "empty text + marker"),
            ToolContent::Multipart(parts) => {
                panic!("expected Text, got Multipart with {} parts", parts.len())
            }
        }
    }

    #[tokio::test]
    async fn failed_write_does_not_invalidate_cache() {
        // A write that errors (permission denied, disk full) didn't
        // modify the filesystem, so cached reads are still accurate and
        // must NOT be invalidated. This uses a shared middleware so the
        // same cache is consulted across both Read and Write calls.
        let mw = make_middleware(Arc::new(PathFromInput), 10);
        let registry = Arc::new(ToolRegistry::new());
        let pipeline = ToolPipeline::builder()
            .with_middleware(mw)
            .with_middleware(RoutingFixedOutputMiddleware {
                read_output: ToolContent::from_string("file contents"),
                write_output: ToolContent::from_string("permission denied"),
                write_is_error: true,
                call_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            })
            .with_core(registry)
            .build()
            .expect("pipeline builds");

        // Step 1: Read(foo.rs) — cache it.
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 0);
        let r1 = pipeline.dispatch(&mut ctx).await;
        assert!(!r1.is_error);

        // Step 2: Write(foo.rs) fails — should NOT invalidate.
        let mut ctx = ctx_for("Write", serde_json::json!({"path": "foo.rs"}), 1);
        let wr = pipeline.dispatch(&mut ctx).await;
        assert!(wr.is_error, "write should return an error");

        // Step 3: Read(foo.rs) again — should still be cached.
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 2);
        let r3 = pipeline.dispatch(&mut ctx).await;
        assert!(
            r3.output.to_string().contains("[cached]"),
            "failed write should not invalidate cached read: {}",
            r3.output
        );
    }

    #[tokio::test]
    async fn successful_write_does_invalidate_cache() {
        // The counterpart: a successful write to the same path MUST
        // invalidate the cached read.
        let mw = make_middleware(Arc::new(PathFromInput), 10);
        let registry = Arc::new(ToolRegistry::new());
        let pipeline = ToolPipeline::builder()
            .with_middleware(mw)
            .with_middleware(RoutingFixedOutputMiddleware {
                read_output: ToolContent::from_string("file contents"),
                write_output: ToolContent::from_string("wrote"),
                write_is_error: false,
                call_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            })
            .with_core(registry)
            .build()
            .expect("pipeline builds");

        // Step 1: Read(foo.rs) — cache it.
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 0);
        let r1 = pipeline.dispatch(&mut ctx).await;
        assert!(!r1.is_error);

        // Step 2: Write(foo.rs) succeeds — should invalidate.
        let mut ctx = ctx_for("Write", serde_json::json!({"path": "foo.rs"}), 1);
        let wr = pipeline.dispatch(&mut ctx).await;
        assert!(!wr.is_error, "write should succeed");

        // Step 3: Read(foo.rs) again — should re-run (invalidated).
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 2);
        let r3 = pipeline.dispatch(&mut ctx).await;
        assert!(
            !r3.output.to_string().contains("[cached]"),
            "successful write should invalidate cached read: {}",
            r3.output
        );
    }

    #[test]
    fn noop_path_extractor_returns_empty() {
        let extractor = NoopPathExtractor;
        // Arbitrary tool/input combinations all yield no paths.
        assert!(
            extractor
                .paths("Read", &serde_json::json!({"path": "/etc/hosts"}))
                .is_empty()
        );
        assert!(
            extractor
                .paths("Grep", &serde_json::json!({"pattern": "x"}))
                .is_empty()
        );
        assert!(extractor.paths("Write", &serde_json::json!({})).is_empty());
    }

    #[tokio::test]
    async fn noop_path_extractor_disables_path_invalidation() {
        let mw = make_middleware(Arc::new(NoopPathExtractor), 5);
        let read_content = ToolContent::from_string("file body");
        let (pipeline, _calls) = pipeline(mw, read_content.clone(), false);

        // Step 1: Read(foo.rs) — populates the cache.
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 1);
        let r1 = pipeline.dispatch(&mut ctx).await;
        assert!(!r1.output.to_string().contains("[cached]"));

        // Step 2: Write(foo.rs) — would normally invalidate, but the
        // no-op extractor contributes no paths, so the cache survives.
        let mut ctx = ctx_for("Write", serde_json::json!({"path": "foo.rs"}), 1);
        let wr = pipeline.dispatch(&mut ctx).await;
        assert!(!wr.is_error, "write should succeed");

        // Step 3: Read(foo.rs) again — still cached (NOT invalidated).
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 2);
        let r3 = pipeline.dispatch(&mut ctx).await;
        assert!(
            r3.output.to_string().contains("[cached]"),
            "NoopPathExtractor disables path invalidation; read still cached: {}",
            r3.output
        );
    }

    #[tokio::test]
    async fn ttl_of_one_expires_on_the_next_turn() {
        // Expiry is >=: turn 1 - turn 0 = 1 >= ttl_turns, so validity
        // spans the insertion turn only.
        let mw = make_middleware(Arc::new(NoPaths), 1);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("v"), false);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x"}), 0);
        let _ = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x"}), 0);
        let same_turn = pipeline.dispatch(&mut ctx).await;
        assert!(
            same_turn.output.to_string().contains("[cached]"),
            "the insertion turn is still within the ttl: {}",
            same_turn.output
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x"}), 1);
        let next_turn = pipeline.dispatch(&mut ctx).await;
        assert!(
            !next_turn.output.to_string().contains("[cached]"),
            "a ttl_turns of 1 expires on the turn after insertion: {}",
            next_turn.output
        );
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the expired entry re-runs the inner dispatch"
        );
    }
    /// Random interleavings of reads and writes never serve a stale
    /// entry: after a completed write to a path, the next read of that
    /// path executes.
    ///
    /// The shadow model tracks which paths hold a valid cache entry
    /// (inserted by an executed read, evicted by a write); every read's
    /// `[cached]` marker must agree with it. This is the sequential
    /// core of the epoch/invalidation contract — the concurrent races
    /// are covered by the epoch-guard pins.
    #[test]
    fn no_stale_entry_survives_a_completed_write_over_random_interleavings() {
        use proptest::prelude::*;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("test runtime builds");

        proptest!(|(ops in prop::collection::vec(
            prop_oneof![Just("read-a"), Just("read-b"), Just("write-a"), Just("write-b")],
            0..40,
        ))| {
            let (pipeline, _calls) = pipeline(make_middleware(Arc::new(PathFromInput), 1_000), ToolContent::from_string("ok"), false);
            let mut valid: std::collections::HashSet<&str> = std::collections::HashSet::new();
            for (turn, op) in ops.iter().enumerate() {
                match *op {
                    read @ ("read-a" | "read-b") => {
                        let path = if read == "read-a" { "a.rs" } else { "b.rs" };
                        let mut ctx = ctx_for("Read", serde_json::json!({"path": path}), turn);
                        let result = runtime.block_on(pipeline.dispatch(&mut ctx));
                        let cached = result.output.to_string().contains("[cached]");
                        prop_assert!(
                            cached == valid.contains(path),
                            "turn {}: cache disagrees with the shadow model for {}",
                            turn,
                            path
                        );
                        if !cached {
                            valid.insert(path);
                        }
                    }
                    write @ ("write-a" | "write-b") => {
                        let path = if write == "write-a" { "a.rs" } else { "b.rs" };
                        let mut ctx = ctx_for("Write", serde_json::json!({"path": path}), turn);
                        let _ = runtime.block_on(pipeline.dispatch(&mut ctx));
                        valid.remove(path);
                    }
                    other => panic!("fixed op set: {other}"),
                }
            }
        });
    }

    #[tokio::test]
    async fn a_concurrent_wave_of_identical_reads_all_execute() {
        // The inner tool sleeps briefly so all eight dispatches are
        // genuinely in flight before the first completes — an instantly
        // resolving tool would let each future run to completion on its
        // first poll, which is sequential, not concurrent.
        struct SlowFixedOutput {
            output: ToolContent,
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }
        impl ToolMiddleware for SlowFixedOutput {
            fn name(&self) -> &'static str {
                "slow_fixed_output"
            }
            fn dispatch<'a>(
                &'a self,
                _ctx: &'a mut ToolDispatchContext,
                _next: &'a ToolPipeline,
            ) -> Pin<Box<dyn Future<Output = ToolDispatchResult> + Send + 'a>> {
                let output = self.output.clone();
                let calls = Arc::clone(&self.calls);
                Box::pin(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    ToolDispatchResult {
                        output,
                        is_error: false,
                        resolved_tool_name: String::new(),
                        tool_call_id: String::new(),
                        duration: std::time::Duration::ZERO,
                        display_hint: None,
                        retention: None,
                        gate: None,
                    }
                })
            }
        }
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pipeline = ToolPipeline::builder()
            .with_middleware(make_middleware(Arc::new(PathFromInput), 1_000))
            .with_middleware(SlowFixedOutput {
                output: ToolContent::from_string("ok"),
                calls: Arc::clone(&calls),
            })
            .with_core(Arc::new(ToolRegistry::new()))
            .build()
            .expect("pipeline builds");
        let mut contexts = Vec::new();
        for _ in 0..8 {
            contexts.push(ctx_for("Read", serde_json::json!({"path": "wave.rs"}), 0));
        }
        let mut joins = Vec::new();
        for mut ctx in contexts {
            let pipeline_ref = &pipeline;
            joins.push(async move { pipeline_ref.dispatch(&mut ctx).await });
        }
        let results = futures::future::join_all(joins).await;
        assert_eq!(results.len(), 8, "every wave member completed");
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            8,
            "no coalescing: every concurrent duplicate executes"
        );
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "wave.rs"}), 1);
        let cached = pipeline.dispatch(&mut ctx).await;
        assert!(
            cached.output.to_string().contains("[cached]"),
            "after the wave settles, the next identical read is served from the cache"
        );
    }

    #[tokio::test]
    async fn cache_keeps_at_most_its_cap_evicting_the_oldest_entry() {
        let mw = make_middleware(Arc::new(PathFromInput), 10).with_max_entries(2);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("file contents"), false);

        for path in ["a.rs", "b.rs", "c.rs"] {
            let mut ctx = ctx_for("Read", serde_json::json!({"path": path}), 0);
            pipeline.dispatch(&mut ctx).await;
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "a.rs"}), 0);
        let evicted = pipeline.dispatch(&mut ctx).await;
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            4,
            "the oldest entry was evicted, so its read runs again"
        );
        assert!(!evicted.output.to_string().contains("[cached]"));

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "c.rs"}), 0);
        let cached = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 4);
        assert!(
            cached.output.to_string().contains("[cached]"),
            "the newest entry is the one that stays"
        );
    }

    #[test]
    fn trim_to_capacity_evicts_the_earliest_turn_first() {
        let cache = Mutex::new(CacheState {
            max_entries: 2,
            ..CacheState::default()
        });
        let result = || ToolDispatchResult {
            tool_call_id: String::new(),
            output: ToolContent::from_string("content"),
            is_error: false,
            duration: Duration::ZERO,
            resolved_tool_name: String::new(),
            display_hint: None,
            retention: None,
            gate: None,
        };
        let early = make_key("Read", &serde_json::json!({"path": "early"}));
        let late = make_key("Read", &serde_json::json!({"path": "late"}));
        let newest = make_key("Read", &serde_json::json!({"path": "newest"}));
        insert(&cache, early.clone(), result(), 5, vec![], 0, 0);
        insert(&cache, late.clone(), result(), 9, vec![], 0, 0);
        insert(&cache, newest.clone(), result(), 9, vec![], 0, 0);

        let guard = crate::error::recover_guard(cache.lock());
        assert_eq!(guard.entries.len(), 2, "the cap holds");
        assert!(
            !guard.entries.contains_key(&early),
            "the entry from the earliest turn was evicted"
        );
        assert!(guard.entries.contains_key(&late));
        assert!(guard.entries.contains_key(&newest));
    }

    #[tokio::test]
    async fn a_reset_turn_counter_expires_entries_from_the_older_count() {
        let mw = make_middleware(Arc::new(PathFromInput), 10);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("file contents"), false);
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 5);
        pipeline.dispatch(&mut ctx).await;

        // A fresh run reuses the middleware with its turn count reset to
        // zero; a stored entry from the previous run's later turn must
        // not read as age zero and answer the new run from cache.
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "foo.rs"}), 0);
        let fresh = pipeline.dispatch(&mut ctx).await;
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the backwards turn count expires the old entry"
        );
        assert!(!fresh.output.to_string().contains("[cached]"));
    }

    #[tokio::test]
    async fn after_a_turn_reset_a_fresh_entry_replaces_the_expired_one_instead_of_itself() {
        let mw = make_middleware(Arc::new(PathFromInput), 10).with_max_entries(1);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("file contents"), false);
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "a.rs"}), 5);
        pipeline.dispatch(&mut ctx).await;

        // A new run restarts the turn counter at zero. The turn-5 entry is
        // expired from here on, but only a lookup of its own key would have
        // noticed — so the eviction has to see it too, or the fresh entry
        // sorts "older" than it and evicts itself on every insert.
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "b.rs"}), 0);
        pipeline.dispatch(&mut ctx).await;
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "b.rs"}), 0);
        let again = pipeline.dispatch(&mut ctx).await;
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the second read of b.rs is served from the cache: a.rs went, not b.rs"
        );
        assert!(again.output.to_string().contains("[cached]"));
    }

    #[tokio::test]
    async fn a_delayed_completion_evicts_itself_and_keeps_the_newer_entries() {
        // Read A starts on turn 0 and finishes late; B and C run and finish
        // on turn 1 and fill a cache of two. A's result then arrives
        // carrying the turn it was dispatched on — a slow call, not a reset
        // — and must be the entry that goes to the cap, not the newer two.
        struct GatedRead {
            gate: Arc<tokio::sync::Notify>,
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }
        impl ToolMiddleware for GatedRead {
            fn name(&self) -> &'static str {
                "gated_read"
            }
            fn dispatch<'a>(
                &'a self,
                ctx: &'a mut ToolDispatchContext,
                _next: &'a ToolPipeline,
            ) -> Pin<Box<dyn Future<Output = ToolDispatchResult> + Send + 'a>> {
                let calls = Arc::clone(&self.calls);
                let gate = Arc::clone(&self.gate);
                let gated = ctx.input.get("path").and_then(Value::as_str) == Some("a.rs");
                Box::pin(async move {
                    if gated {
                        gate.notified().await;
                    }
                    calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    ToolDispatchResult {
                        output: ToolContent::from_string(if gated { "a" } else { "bc" }),
                        is_error: false,
                        resolved_tool_name: String::new(),
                        tool_call_id: String::new(),
                        duration: std::time::Duration::ZERO,
                        display_hint: None,
                        retention: None,
                        gate: None,
                    }
                })
            }
        }
        let gate = Arc::new(tokio::sync::Notify::new());
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pipeline = ToolPipeline::builder()
            .with_middleware(make_middleware(Arc::new(PathFromInput), 10).with_max_entries(2))
            .with_middleware(GatedRead {
                gate: Arc::clone(&gate),
                calls: Arc::clone(&calls),
            })
            .with_core(Arc::new(ToolRegistry::new()))
            .build()
            .expect("pipeline builds");

        let mut ctx_a = ctx_for("Read", serde_json::json!({"path": "a.rs"}), 0);
        let a = pipeline.dispatch(&mut ctx_a);
        tokio::pin!(a);
        assert!(
            futures::poll!(a.as_mut()).is_pending(),
            "a.rs is held at the gate"
        );
        for path in ["b.rs", "c.rs"] {
            let mut ctx = ctx_for("Read", serde_json::json!({"path": path}), 1);
            pipeline.dispatch(&mut ctx).await;
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        gate.notify_one();
        a.await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);

        let mut ctx = ctx_for("Read", serde_json::json!({"path": "b.rs"}), 1);
        let again = pipeline.dispatch(&mut ctx).await;
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "b.rs is still cached: the slow a.rs went to the cap, not the newer entries"
        );
        assert!(again.output.to_string().contains("[cached]"));
    }

    #[tokio::test]
    async fn a_memoizer_shared_between_two_turn_numberings_hits_across_them_on_equal_turns_and_evicts_the_older_session_first()
     {
        // Session A numbers its turns 0..; session B, sharing the pipeline,
        // restarts at 0. The cache compares turn numbers, not sessions: B's
        // lookup of x.rs at turn 0 is a hit on A's turn-0 entry — the
        // cross-session reuse the doc admits. Every dispatch still reports
        // its turn, so B's lower turn reads as a reset, and the cost falls
        // at the cap: A's entries go first.
        let mw = make_middleware(Arc::new(PathFromInput), 10).with_max_entries(2);
        let (pipeline, calls) = pipeline(mw, ToolContent::from_string("file contents"), false);
        for (path, turn) in [("x.rs", 0), ("y.rs", 5)] {
            let mut ctx = ctx_for("Read", serde_json::json!({"path": path}), turn);
            pipeline.dispatch(&mut ctx).await;
        }
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "x.rs"}), 0);
        let from_b = pipeline.dispatch(&mut ctx).await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert!(from_b.output.to_string().contains("[cached]"));
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "z.rs"}), 5);
        pipeline.dispatch(&mut ctx).await;
        let mut ctx = ctx_for("Read", serde_json::json!({"path": "y.rs"}), 5);
        let y_again = pipeline.dispatch(&mut ctx).await;
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            4,
            "B's lower turn stepped the reset epoch, so A's x.rs and y.rs went before z.rs at the cap"
        );
        assert!(!y_again.output.to_string().contains("[cached]"));
    }
}
