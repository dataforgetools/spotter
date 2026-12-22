//! Small text files kept between launches: the window's file list and results.

use std::io::ErrorKind;
use std::path::PathBuf;

use anyhow::{ensure, Result};

pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn new(dir: PathBuf) -> Self {
        Store { dir }
    }

    /// Keys are plain names, so nothing outside the folder can be reached.
    fn path(&self, key: &str) -> Result<PathBuf> {
        ensure!(
            !key.is_empty() && key.len() <= 64 && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "invalid key"
        );
        Ok(self.dir.join(format!("{key}.json")))
    }

    pub fn read(&self, key: &str) -> Result<Option<String>> {
        match std::fs::read_to_string(self.path(key)?) {
            Ok(text) => Ok(Some(text)),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Replaces the file in one step, so closing the app mid-write cannot corrupt it.
    pub fn write(&self, key: &str, contents: &str) -> Result<()> {
        let path = self.path(key)?;
        std::fs::create_dir_all(&self.dir)?;
        let partial = path.with_extension("part");
        std::fs::write(&partial, contents)?;
        std::fs::rename(partial, path)?;
        Ok(())
    }

    pub fn delete(&self, key: &str) -> Result<()> {
        match std::fs::remove_file(self.path(key)?) {
            Err(e) if e.kind() != ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_replaces_and_deletes() {
        let dir = std::env::temp_dir().join(format!("spotter-store-{}", std::process::id()));
        let store = Store::new(dir.clone());
        assert_eq!(store.read("a").unwrap(), None);
        store.write("a", "one").unwrap();
        store.write("a", "two").unwrap();
        assert_eq!(store.read("a").unwrap().as_deref(), Some("two"));
        store.delete("a").unwrap();
        store.delete("a").unwrap();
        assert_eq!(store.read("a").unwrap(), None);
        assert!(store.write("../a", "x").is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
