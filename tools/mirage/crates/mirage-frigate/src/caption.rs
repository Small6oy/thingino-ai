//! Turns Mirage's JSON into a short English description for a Frigate event.
use crate::labels::canonical;
use mirage::{Description, Object};
use serde_json::Value;

/// Background things not worth naming in an event description.
const BACKGROUND: &[&str] = &[
    "wall", "ceiling", "floor", "sky", "ground", "grass", "tree", "trees", "road", "street", "pavement", "sidewalk",
    "driveway", "building", "fence", "light fixture", "window", "door", "bush", "bushes", "plant", "shadow", "pole",
    "curb", "lawn", "roof", "house", "path",
];

fn text_value(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Object(m) => ["text", "content", "value", "string"].iter().find_map(|k| m.get(*k)).and_then(text_value),
        _ => None,
    }
}

fn phrase(o: &Object) -> String {
    let mut s = String::new();
    let d = &o.description;
    let get = |k: &str| d.get(k).and_then(|v| v.as_str()).filter(|v| !v.is_empty() && *v != "various");
    if let Some(c) = get("color") {
        s.push_str(c);
        s.push(' ');
    }
    s.push_str(&o.name);
    if let Some(c) = get("clothing") {
        s.push_str(" in ");
        s.push_str(c);
        // "dark" alone reads badly: "person in dark clothing".
        if !c.contains(' ') && !c.ends_with("shirt") && !c.ends_with("dress") {
            s.push_str(" clothing");
        }
    }
    for k in ["posture", "state", "action"] {
        if let Some(v) = get(k) {
            s.push_str(", ");
            s.push_str(v);
        }
    }
    if let Some(p) = o.position.as_deref().filter(|p| !p.is_empty()) {
        s.push_str(" (");
        s.push_str(p);
        s.push(')');
    }
    s
}

fn capitalise(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// `label` is the Frigate label of the tracked object (person, car, ...), when known.
pub fn caption(d: &Description, label: Option<&str>) -> String {
    let mut out: Vec<String> = Vec::new();
    let all: Vec<&Object> = d.objects.iter().chain(d.regions.iter()).collect();

    // 1. The tracked object(s).
    let mut focus: Vec<&Object> = match label {
        Some(l) => all.iter().copied().filter(|o| canonical(&o.name) == Some(l)).collect(),
        None => all.iter().copied().filter(|o| canonical(&o.name).is_some()).collect(),
    };
    // The tracked object fills Frigate's snapshot crop, so the biggest box is the one we want;
    // things without a box (regions) go last.
    focus.sort_by(|a, b| area(b).total_cmp(&area(a)).then(b.score.unwrap_or(0.0).total_cmp(&a.score.unwrap_or(0.0))));
    focus.truncate(2);
    if focus.is_empty() {
        if let Some(l) = label {
            out.push(format!("No {l} clearly visible to Mirage."));
        }
    } else {
        out.push(capitalise(&focus.iter().map(|o| phrase(o)).collect::<Vec<_>>().join("; ")) + ".");
    }
    let focus_ids: Vec<u32> = focus.iter().map(|o| o.id).collect();

    // 2. What they do and how they relate to things.
    let mut acts: Vec<String> = Vec::new();
    for e in &d.events {
        if focus_ids.is_empty() || focus_ids.contains(&e.actor) {
            if let Some(n) = d.name_of(e.actor) {
                acts.push(format!("{n} {}", e.action.replace('_', " ")));
            }
        }
    }
    // Relations are left out: Mirage's are often wrong ("man walking on tree").
    acts.dedup();
    acts.truncate(4);
    if !acts.is_empty() {
        out.push(capitalise(&acts.join(", ")) + ".");
    }

    // 3. Scene.
    let scene: Vec<&str> = ["setting", "location", "lighting", "time_of_day"]
        .iter()
        .filter_map(|k| d.scene.get(*k).and_then(|v| v.as_str()))
        .filter(|v| !v.is_empty())
        .collect();
    let mut scene_d: Vec<&str> = Vec::new();
    for s in scene {
        if !scene_d.iter().any(|x| x.contains(s) || s.contains(*x)) {
            scene_d.push(s);
        }
    }
    if !scene_d.is_empty() {
        out.push(capitalise(&scene_d.join(", ")) + ".");
    }

    // 4. Other things worth naming (counted).
    let mut others: Vec<(String, usize)> = Vec::new();
    for o in &all {
        if focus.iter().any(|f| std::ptr::eq(*f, *o)) || BACKGROUND.contains(&o.name.as_str()) {
            continue;
        }
        let name = phrase_short(o);
        match others.iter_mut().find(|(n, _)| *n == name) {
            Some((_, c)) => *c += 1,
            None => others.push((name, 1)),
        }
    }
    others.truncate(5);
    if !others.is_empty() {
        let list: Vec<String> =
            others.into_iter().map(|(n, c)| if c > 1 { format!("{c} x {n}") } else { n }).collect();
        out.push(format!("Also: {}.", list.join(", ")));
    }

    // 5. Text Mirage read (plates, signs, labels).
    let texts: Vec<String> = d.text.iter().filter_map(text_value).filter(|t| !t.trim().is_empty()).collect();
    if !texts.is_empty() {
        out.push(format!("Text: \"{}\".", texts.join("\", \"")));
    }
    out.join(" ")
}

fn area(o: &Object) -> f32 {
    o.bbox.map(|b| (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)).unwrap_or(-1.0)
}

fn phrase_short(o: &Object) -> String {
    match o.description.get("color").and_then(|v| v.as_str()).filter(|c| !c.is_empty() && *c != "various") {
        Some(c) => format!("{c} {}", o.name),
        None => o.name.clone(),
    }
}

/// Finds the Frigate label in a prompt: our template puts `label=<label>` in it; otherwise the
/// first known label word wins.
pub fn label_from_prompt(prompt: &str) -> Option<&'static str> {
    if let Some(i) = prompt.find("label=") {
        let rest = &prompt[i + 6..];
        let word: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
        if let Some(l) = crate::labels::LABELS.iter().find(|l| **l == word) {
            return Some(l);
        }
    }
    prompt
        .split(|c: char| !c.is_ascii_alphanumeric())
        .find_map(|w| crate::labels::LABELS.iter().find(|l| l.eq_ignore_ascii_case(w)).copied())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sample() {
        let j = r#"{"scene":{"setting":"suburban street","lighting":"daylight","time_of_day":"day"},
          "objects":[{"id":3,"name":"car","bbox":[1,164,21,206],"score":0.425,"position":"background left","description":{"color":"white"}},
                     {"id":4,"name":"man","bbox":[341,131,364,182],"score":0.445,"position":"center","description":{"clothing":"black shirt","posture":"walking"}},
                     {"id":1,"name":"tree","bbox":[1,1,2,2],"score":0.4}],
          "regions":[{"id":6,"name":"fence","position":"left","description":{"material":"wood"}}],
          "text":[{"text":"ABC 123"}],"relations":[{"subject":4,"predicate":"walking_on","object":1}],
          "events":[{"actor":4,"action":"walking"}]}"#;
        let d: Description = serde_json::from_str(j).unwrap();
        let c = caption(&d, Some("person"));
        assert!(c.starts_with("Man in black shirt, walking (center). Man walking. Suburban street, daylight."), "{c}");
        assert!(c.contains("Also: white car."), "{c}");
        assert!(c.contains("Text: \"ABC 123\"."), "{c}");
        assert_eq!(label_from_prompt("mirage label=car camera=x"), Some("car"));
        assert_eq!(label_from_prompt("Analyze the sequence of images containing the person."), Some("person"));
    }
}
