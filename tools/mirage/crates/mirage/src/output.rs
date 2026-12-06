//! Mirage's JSON output. Every part is optional: `sections` and `fields` drop keys, and the model
//! adds keys (e.g. scene.time_of_day, description.posture) as it sees fit, so open-ended parts
//! stay as JSON maps.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Description {
    #[serde(default)]
    pub scene: Map<String, Value>,
    #[serde(default)]
    pub objects: Vec<Object>,
    /// Things named without a box (Mirage puts some people here too).
    #[serde(default)]
    pub regions: Vec<Object>,
    #[serde(default)]
    pub text: Vec<Value>,
    #[serde(default)]
    pub relations: Vec<Relation>,
    #[serde(default)]
    pub events: Vec<Event>,
    #[serde(default)]
    pub reasoning: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Object {
    /// Shared by every instance of the same name (it is a class id, not an instance id).
    #[serde(default)]
    pub id: u32,
    #[serde(default)]
    pub name: String,
    /// [x1, y1, x2, y2] on a 0..1000 scale of the input image.
    #[serde(default)]
    pub bbox: Option<[f32; 4]>,
    #[serde(default)]
    pub score: Option<f32>,
    #[serde(default)]
    pub position: Option<String>,
    #[serde(default)]
    pub description: Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Relation {
    #[serde(default)]
    pub subject: u32,
    #[serde(default)]
    pub predicate: String,
    #[serde(default)]
    pub object: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Event {
    #[serde(default)]
    pub actor: u32,
    #[serde(default)]
    pub action: String,
}

impl Description {
    /// Name for an id used in relations/events (objects first, then regions).
    pub fn name_of(&self, id: u32) -> Option<&str> {
        self.objects.iter().chain(self.regions.iter()).find(|o| o.id == id).map(|o| o.name.as_str())
    }
}
