//! Finding ONNX models on disk.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;

#[derive(Serialize, Clone, Debug)]
pub struct Model {
    pub id: String,
    pub name: String,
    /// Class names, indexed by class id.
    pub labels: Vec<String>,
    #[serde(skip)]
    pub path: PathBuf,
}

/// Models that look for whatever is typed: id, file and name.
const OPEN: [(&str, &str, &str); 2] = [
    ("find", "owlvit-base-patch32", "Find what you type (fast)"),
    ("find-accurate", "owlv2-base-patch16-ensemble", "Find what you type (accurate, slow)"),
];
const MAX_PHRASES: usize = 20;

/// What to look for, from a comma-separated list. The window reads it the same way.
fn phrases(list: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for phrase in list.split(',').map(|p| p.trim().to_lowercase()) {
        if !phrase.is_empty() && !found.contains(&phrase) && found.len() < MAX_PHRASES {
            found.push(phrase);
        }
    }
    found
}

impl Model {
    pub fn is_open(&self) -> bool {
        OPEN.iter().any(|o| self.id.split(':').next() == Some(o.0))
    }

    /// The side of the square picture the model looks at.
    pub fn input_side(&self) -> u32 {
        match self.id.split(':').next() {
            Some("find") => 768,
            Some("find-accurate") => 960,
            _ => crate::engine::SIZE,
        }
    }
}

/// The model for an id as given by a user or saved with results: a full id, a size (`s`, `m`, `l`,
/// `x`), or `find:<things>` / `find-accurate:<things>`, where the things become its classes.
pub fn resolve(models: &[Model], id: &str) -> Option<Model> {
    let Some((base, list)) = id.split_once(':') else {
        return find(models, id).filter(|m| !m.is_open()).cloned();
    };
    let labels = phrases(list);
    let model = find(models, base).filter(|m| m.is_open() && !labels.is_empty())?;
    Some(Model { id: format!("{base}:{}", labels.join(",")), labels, ..model.clone() })
}

const COCO: &str = "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,\
fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,\
backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,\
baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,\
banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,\
dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,\
refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush";

fn display_name(id: &str) -> String {
    match id {
        "rtdetrv2-s" => "RT-DETRv2 S (fastest)".into(),
        "rtdetrv2-m" => "RT-DETRv2 M".into(),
        "rtdetrv2-l" => "RT-DETRv2 L".into(),
        "rtdetrv2-x" => "RT-DETRv2 X (most accurate)".into(),
        other => other.into(),
    }
}

/// A `<model>.txt` beside the model (one class name per line) overrides the COCO names.
fn labels(model: &Path) -> Vec<String> {
    match std::fs::read_to_string(model.with_extension("txt")) {
        Ok(text) => text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect(),
        Err(_) => COCO.split(',').map(String::from).collect(),
    }
}

/// The folders the window searches, for programs running without it.
pub fn default_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    // Where the window keeps imported models (Tauri's app data folder).
    dirs.extend(std::env::var_os("APPDATA").map(|d| Path::new(&d).join("local.spotter.desktop").join("models")));
    dirs.extend(std::env::current_exe().ok().and_then(|p| Some(p.parent()?.join("models"))));
    if cfg!(debug_assertions) {
        dirs.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    }
    dirs
}

/// The most accurate built-in model present, used when none is asked for.
pub fn preferred(models: &[Model]) -> Option<&Model> {
    ["x", "l", "m", "s"].iter().find_map(|size| find(models, size)).or_else(|| models.iter().find(|m| !m.is_open()))
}

/// Accepts a full id or just the size: `s`, `m`, `l`, `x`.
pub fn find<'a>(models: &'a [Model], id: &str) -> Option<&'a Model> {
    let short = format!("rtdetrv2-{}", id.to_ascii_lowercase());
    models.iter().find(|m| m.id == id).or_else(|| models.iter().find(|m| m.id == short))
}

/// Lists `*.onnx` files; earlier directories win when names clash.
pub fn list(dirs: &[PathBuf]) -> Vec<Model> {
    let mut found = BTreeMap::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else { continue };
        for path in entries.flatten().map(|e| e.path()) {
            if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
                if let Some(id) = path.file_stem().and_then(|s| s.to_str()).map(String::from) {
                    found.entry(id.clone()).or_insert_with(|| Model {
                        name: display_name(&id),
                        labels: labels(&path),
                        id,
                        path,
                    });
                }
            }
        }
    }
    let mut open = Vec::new();
    for (id, file, name) in OPEN {
        let path = dirs.iter().map(|d| d.join("open").join(format!("{file}.onnx"))).find(|p| p.is_file());
        if let Some(path) = path {
            open.push(Model { id: id.into(), name: name.into(), labels: Vec::new(), path });
        }
    }
    // Built-in sizes first, smallest to largest, then anything imported.
    let order = ["rtdetrv2-s", "rtdetrv2-m", "rtdetrv2-l", "rtdetrv2-x"];
    let mut models: Vec<Model> = found.into_values().collect();
    models.sort_by_key(|m| order.iter().position(|&id| id == m.id).unwrap_or(order.len()));
    models.extend(open);
    models
}

#[cfg(test)]
mod tests {
    #[test]
    fn typed_phrases_become_classes() {
        let open = super::Model { id: "find".into(), name: String::new(), labels: vec![], path: Default::default() };
        let found = super::resolve(std::slice::from_ref(&open), "find: Hard Hat ,forklift,, hard hat").unwrap();
        assert_eq!(found.labels, ["hard hat", "forklift"]);
        assert_eq!(found.id, "find:hard hat,forklift");
        assert_eq!(found.input_side(), 768);
        assert!(super::resolve(std::slice::from_ref(&open), "find:  ,").is_none());
        assert!(super::resolve(std::slice::from_ref(&open), "find").is_none());
    }

    #[test]
    fn coco_has_eighty_classes() {
        assert_eq!(super::COCO.split(',').count(), 80);
    }
}
