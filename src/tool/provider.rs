//! Provider-native tools: a server-side tool the provider runs on its own
//! infrastructure, carried on the request instead of dispatched by the
//! loop.
//!
//! Every [`Tool`](crate::tool::Tool) in the registry is client-side — the
//! model asks, the loop runs it, the result goes back. A provider tool is
//! the other arrangement: the provider's own search or code execution,
//! invoked server-side inside one request, which is how a small model
//! that cannot hold a multi-step tool loop still gets one lookup done.
//! [`ProviderToolDefinition`] names such a tool in the provider's own
//! vocabulary and rides the request's options
//! ([`RequestOptions::provider_tools`](crate::structured::RequestOptions::provider_tools));
//! whether a client can forward it is the client's to say
//! ([`ApiClient::supports_provider_tools`](crate::api::ApiClient::supports_provider_tools)),
//! and a client that cannot refuses the request rather than dropping the
//! tools — a tool the host asked for that never reached the model is
//! indistinguishable from a model that ignored it.
//!
//! # Example
//!
//! ```
//! use loopctl::tool::provider::ProviderToolDefinition;
//! use loopctl::structured::RequestOptions;
//!
//! let search = ProviderToolDefinition::new("web_search_20250305")
//!     .with_name("web")
//!     .with_config(serde_json::json!({ "max_uses": 3 }));
//! let options = RequestOptions::default().with_provider_tools(vec![search]);
//! assert_eq!(options.provider_tools.len(), 1);
//! ```

use serde::{Deserialize, Serialize};

/// A server-side tool the provider runs on its own infrastructure.
///
/// `kind` is the provider's own spelling of the tool, and the crate never
/// translates it — only the provider knows its vocabulary. `name` and
/// `config` are whatever the host wants beside it. The definition is
/// serialized as given — `name` absent when `None`, `config` absent when
/// null — and none of the three is validated here, so what a provider
/// makes of a definition is between the host and the provider.
///
/// # Example
///
/// ```
/// use loopctl::tool::provider::ProviderToolDefinition;
///
/// let search = ProviderToolDefinition::new("web_search_20250305");
/// assert_eq!(search.kind, "web_search_20250305");
/// assert_eq!(search.name, None);
/// assert!(search.config.is_null());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderToolDefinition {
    /// The provider's name for the tool, exactly as its API spells it.
    ///
    /// The one field without a default: a definition without a kind names
    /// nothing. Carried as given — the crate translates no provider's
    /// vocabulary into another's.
    pub kind: String,

    /// An optional name for the tool, carried as given.
    ///
    /// Serialized as the definition's `name` and absent from it when
    /// `None`. The crate neither requires it nor reads it; whether a
    /// provider makes use of a name is the provider's to say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// The provider-specific configuration for the tool, verbatim.
    ///
    /// `null` by default and then absent from the definition; whatever the
    /// host puts here is the host's responsibility to spell in the
    /// provider's terms.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub config: serde_json::Value,
}

impl ProviderToolDefinition {
    /// A definition of the provider tool the provider calls `kind`.
    ///
    /// Unnamed and unconfigured — `name` is `None`, `config` null — so the
    /// definition serializes as the kind alone. The builders below add what
    /// the host wants beside the kind.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::tool::provider::ProviderToolDefinition;
    ///
    /// let search = ProviderToolDefinition::new("google_search");
    /// assert_eq!(search.kind, "google_search");
    /// ```
    #[must_use]
    pub fn new(kind: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            name: None,
            config: serde_json::Value::Null,
        }
    }

    /// Name the tool `name`, consuming the definition.
    ///
    /// Carried as the definition's `name`, serialized as given; what a
    /// provider does with it is the provider's to say.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::tool::provider::ProviderToolDefinition;
    ///
    /// let search = ProviderToolDefinition::new("web_search").with_name("web");
    /// assert_eq!(search.name.as_deref(), Some("web"));
    /// ```
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Configure the tool with `config`, consuming the definition.
    ///
    /// Carried verbatim in the provider's own shape — the crate spells
    /// nothing for the host, so `max_uses` on one provider and
    /// `quota` on another are both the host's to write.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::tool::provider::ProviderToolDefinition;
    ///
    /// let search = ProviderToolDefinition::new("web_search_20250305")
    ///     .with_config(serde_json::json!({ "max_uses": 3 }));
    /// assert_eq!(search.config["max_uses"], 3);
    /// ```
    #[must_use]
    pub fn with_config(mut self, config: serde_json::Value) -> Self {
        self.config = config;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_provider_tool_definition_serde_round_trips() {
        let minimal = r#"{"kind":"web_search_20250305"}"#;
        let parsed: ProviderToolDefinition =
            serde_json::from_str(minimal).expect("a kind alone is a definition");
        assert_eq!(parsed, ProviderToolDefinition::new("web_search_20250305"));
        assert_eq!(
            serde_json::to_string(&parsed).expect("serializes"),
            minimal,
            "the minimal form carries the kind alone"
        );

        let full = r#"{"kind":"google_search","name":"web","config":{"quota":2}}"#;
        let parsed: ProviderToolDefinition =
            serde_json::from_str(full).expect("the full form parses");
        assert_eq!(parsed.name.as_deref(), Some("web"));
        assert_eq!(parsed.config, serde_json::json!({ "quota": 2 }));
        assert_eq!(
            serde_json::to_string(&parsed).expect("serializes"),
            full,
            "the full form round-trips field for field"
        );

        let error =
            serde_json::from_str::<ProviderToolDefinition>(r#"{"kind":"web_search","vendor":"x"}"#)
                .expect_err("a field beyond the three is refused at the edge");
        assert!(error.to_string().contains("unknown field"), "{error}");
        assert!(
            serde_json::from_str::<ProviderToolDefinition>(r#"{"name":"web"}"#).is_err(),
            "a definition without a kind names nothing"
        );
    }

    #[test]
    fn test_null_config_is_absent_from_the_wire() {
        let built = ProviderToolDefinition::new("web_search").with_config(serde_json::Value::Null);
        assert_eq!(
            serde_json::to_string(&built).expect("serializes"),
            r#"{"kind":"web_search"}"#,
            "a null config serializes as no config at all"
        );
    }
}
