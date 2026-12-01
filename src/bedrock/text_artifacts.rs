//! Literal model artifacts cut from the end of a text block.
//!
//! Some models leave a fragment of their native tool-call markup at the end of
//! the text block that precedes a `toolUse` block: DeepSeek V3.2 on Converse
//! writes `<｜DSML｜function_calls` there. Bedrock parses the tool call; only the
//! text keeps the marker, which clients would show and replay. The strings are
//! model knowledge and live in `config/models.toml`
//! (`params.trailing_text_artifacts`); this module holds only the rule, for
//! every Converse render path. The non-stream mappers apply
//! [`strip_trailing`] to each text block, and both stream state machines feed
//! their text deltas through a [`TrailingArtifacts`] filter. The mantle
//! passthrough lanes never reach it.
//!
//! # The rule
//!
//! When a text block ends with an artifact, optionally followed by whitespace,
//! the artifact, the whitespace after it and the whitespace directly before it
//! are cut off. One artifact is cut, the longest when several match. Text
//! where the artifact is not at the end of its block is kept. Entries are
//! matched literally after trimming their surrounding whitespace, and empty
//! entries are ignored, so a model without entries renders unchanged.
//!
//! # Streams
//!
//! A delta cannot tell whether it starts an artifact, so the filter holds back
//! the shortest tail the rule could still cut: trailing whitespace, a suffix
//! that is a proper prefix of an artifact, or a whole artifact followed by
//! whitespace, each with the whitespace run before it. The next text delta
//! releases what it disambiguates. At the end of the block the held tail goes
//! through [`strip_trailing`]: a whole artifact is dropped, anything else is
//! flushed. Released text never ends with whitespace, so the text a stream
//! emits for a block is exactly [`strip_trailing`] of the whole block.
//!
//! The block ends at whichever comes first of the events
//! [`TrailingArtifacts::ended_by`] names (the block's `contentBlockStop`, a
//! `contentBlockStart`, a delta of another block, `messageStop`, `metadata`)
//! or the end of the stream, where the caller calls
//! [`TrailingArtifacts::finish`].

use aws_sdk_bedrockruntime::types::ConverseStreamOutput;

/// The entries that can match: trimmed, empty ones skipped.
fn effective(artifacts: &[String]) -> impl Iterator<Item = &str> {
    artifacts
        .iter()
        .map(|artifact| artifact.trim())
        .filter(|artifact| !artifact.is_empty())
}

/// `text` without its trailing artifact (see the module docs), or `None` when
/// it does not end with one.
#[must_use]
pub(crate) fn strip_trailing<'a>(text: &'a str, artifacts: &[String]) -> Option<&'a str> {
    let body = text.trim_end();
    let artifact = effective(artifacts)
        .filter(|artifact| body.ends_with(artifact))
        .max_by_key(|artifact| artifact.len())?;
    Some(body[..body.len() - artifact.len()].trim_end())
}

/// Holds back the tail of a streamed text block that the rule could still cut
/// (see the module docs).
///
/// Inert without artifacts: [`Self::push`] returns every delta unchanged and
/// nothing is held.
#[derive(Debug, Clone, Default)]
pub(crate) struct TrailingArtifacts {
    /// The effective entries.
    artifacts: Vec<String>,
    /// The held tail of the current text block.
    held: String,
    /// The Converse block index of `held`; set exactly while `held` is not
    /// empty.
    block: Option<i32>,
}

impl TrailingArtifacts {
    pub(crate) fn new(artifacts: &[String]) -> Self {
        Self {
            artifacts: effective(artifacts).map(str::to_string).collect(),
            ..Self::default()
        }
    }

    /// Whether any artifact can match. Without one the filter holds nothing.
    pub(crate) fn is_active(&self) -> bool {
        !self.artifacts.is_empty()
    }

    /// Add a text delta of Converse block `block`; returns the text that can
    /// be emitted now. A delta of another block first ends the held one, as
    /// [`Self::finish`] does.
    pub(crate) fn push(&mut self, block: i32, delta: &str) -> String {
        if !self.is_active() {
            return delta.to_string();
        }
        let mut released = if self.block.is_some_and(|held| held != block) {
            self.finish()
        } else {
            String::new()
        };
        self.held.push_str(delta);
        let tail = self.held.split_off(hold_start(&self.held, &self.artifacts));
        released.push_str(&std::mem::replace(&mut self.held, tail));
        self.block = (!self.held.is_empty()).then_some(block);
        released
    }

    /// Whether `event` ends the text block whose tail is held.
    pub(crate) fn ended_by(&self, event: &ConverseStreamOutput) -> bool {
        let Some(block) = self.block else {
            return false;
        };
        match event {
            // A delta of another block. A delta of this block (a citation)
            // keeps it open.
            ConverseStreamOutput::ContentBlockDelta(ev) => ev.content_block_index() != block,
            ConverseStreamOutput::ContentBlockStop(ev) => ev.content_block_index() == block,
            // Blocks do not nest: a starting block (a toolUse block) follows
            // the text block. Then the message ends.
            ConverseStreamOutput::ContentBlockStart(_)
            | ConverseStreamOutput::MessageStop(_)
            | ConverseStreamOutput::Metadata(_) => true,
            _ => false,
        }
    }

    /// The text block ended: the held text to emit, without its artifact. A
    /// held whole artifact comes back empty, so it is dropped.
    pub(crate) fn finish(&mut self) -> String {
        self.block = None;
        let held = std::mem::take(&mut self.held);
        match strip_trailing(&held, &self.artifacts) {
            Some(kept) => kept.to_string(),
            None => held,
        }
    }
}

/// The byte where the tail the rule could still cut starts in `pending`: the
/// earliest of the trailing whitespace, a whole artifact followed by
/// whitespace, and the longest proper prefix of an artifact that `pending`
/// ends with, each with the whitespace run directly before it.
fn hold_start(pending: &str, artifacts: &[String]) -> usize {
    let body = pending.trim_end();
    let mut start = body.len();
    for artifact in artifacts {
        if body.ends_with(artifact.as_str()) {
            start = start.min(whitespace_start(pending, body.len() - artifact.len()));
        }
        if let Some(len) = longest_prefix_at_end(pending, artifact) {
            start = start.min(whitespace_start(pending, pending.len() - len));
        }
    }
    start
}

/// The start of the whitespace run that ends at byte `at` of `text`.
fn whitespace_start(text: &str, at: usize) -> usize {
    text[..at].trim_end().len()
}

/// The byte length of the longest proper prefix of `artifact` that `text`
/// ends with. The prefix ends on a char boundary of `artifact` and starts with
/// a whole char, so the match starts on a char boundary of `text`.
fn longest_prefix_at_end(text: &str, artifact: &str) -> Option<usize> {
    (1..artifact.len())
        .rev()
        .filter(|&len| artifact.is_char_boundary(len))
        .find(|&len| text.ends_with(&artifact[..len]))
}

#[cfg(test)]
#[path = "text_artifacts_tests.rs"]
mod tests;
