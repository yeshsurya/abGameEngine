//! Cross-platform asset loading traits and sources (filesystem & in-memory).

use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};

/// Errors returned while loading or decoding engine assets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssetError {
    /// The requested asset path could not be found.
    NotFound,
    /// An underlying I/O failure occurred while reading the asset.
    Io(String),
    /// The asset bytes could not be parsed or decoded.
    Decode(String),
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => write!(f, "asset not found"),
            Self::Io(msg) => write!(f, "asset I/O error: {msg}"),
            Self::Decode(msg) => write!(f, "asset decode error: {msg}"),
        }
    }
}

impl Error for AssetError {}

/// Abstract byte source for loading assets across desktop, web, and mobile targets.
pub trait AssetSource {
    fn load_bytes(&self, path: &str) -> Result<Vec<u8>, AssetError>;
}

/// Native filesystem-backed asset source rooted at a base directory.
#[derive(Debug, Clone)]
pub struct FileSystemSource {
    root: PathBuf,
}

impl FileSystemSource {
    /// Creates a new filesystem asset source rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Returns the base directory path for this source.
    pub fn root(&self) -> &Path {
        &self.root
    }
}

impl AssetSource for FileSystemSource {
    fn load_bytes(&self, path: &str) -> Result<Vec<u8>, AssetError> {
        let trimmed = path.trim_start_matches(['/', '\\']);
        let full_path = self.root.join(trimmed);
        match std::fs::read(&full_path) {
            Ok(bytes) => Ok(bytes),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Err(AssetError::NotFound),
            Err(err) => Err(AssetError::Io(format!("{}: {err}", full_path.display()))),
        }
    }
}

/// In-memory asset source suitable for WebAssembly, Android bundles, and unit tests.
#[derive(Debug, Default, Clone)]
pub struct MemoryAssetSource {
    entries: HashMap<String, Vec<u8>>,
}

impl MemoryAssetSource {
    /// Creates an empty in-memory asset source.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces an asset entry at `path`.
    pub fn insert(&mut self, path: impl Into<String>, bytes: impl Into<Vec<u8>>) {
        let key = normalize_key(&path.into());
        self.entries.insert(key, bytes.into());
    }

    /// Builder-style helper to insert an asset entry and return `self`.
    pub fn with_asset(mut self, path: impl Into<String>, bytes: impl Into<Vec<u8>>) -> Self {
        self.insert(path, bytes);
        self
    }

    /// Returns `true` if an asset exists at `path`.
    pub fn contains(&self, path: &str) -> bool {
        self.entries.contains_key(&normalize_key(path))
    }

    /// Returns the number of stored assets.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no assets are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl AssetSource for MemoryAssetSource {
    fn load_bytes(&self, path: &str) -> Result<Vec<u8>, AssetError> {
        self.entries
            .get(&normalize_key(path))
            .cloned()
            .ok_or(AssetError::NotFound)
    }
}

fn normalize_key(path: &str) -> String {
    path.trim_start_matches(['/', '\\']).replace('\\', "/")
}
