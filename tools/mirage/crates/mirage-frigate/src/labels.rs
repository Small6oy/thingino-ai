//! Mirage names things in free text ("man", "white van"); Frigate wants fixed labels.

/// Frigate labelmap for the detector (index = class id).
pub const LABELS: &[&str] = &["person", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "cat", "bird", "horse", "package"];

/// Maps a Mirage object name to a Frigate label, or None for things Frigate does not track.
pub fn canonical(name: &str) -> Option<&'static str> {
    let n = name.trim().to_ascii_lowercase();
    // Take the last word ("white van" -> "van", "delivery truck" -> "truck").
    let word = n.rsplit(' ').next().unwrap_or(&n);
    let label = match word {
        "person" | "people" | "man" | "men" | "woman" | "women" | "boy" | "girl" | "child" | "children" | "kid" | "kids"
        | "pedestrian" | "pedestrians" | "worker" | "baby" | "adult" | "lady" | "guy" | "cyclist" | "rider" | "persons" => "person",
        "car" | "cars" | "sedan" | "suv" | "van" | "minivan" | "taxi" | "hatchback" | "vehicle" | "vehicles" | "jeep" | "wagon" => "car",
        "truck" | "trucks" | "pickup" | "lorry" | "ute" => "truck",
        "bus" | "buses" => "bus",
        "bicycle" | "bicycles" | "bike" | "bikes" => "bicycle",
        "motorcycle" | "motorcycles" | "motorbike" | "scooter" | "moped" => "motorcycle",
        "dog" | "dogs" | "puppy" => "dog",
        "cat" | "cats" | "kitten" => "cat",
        "bird" | "birds" => "bird",
        "horse" | "horses" => "horse",
        "package" | "parcel" | "box" | "boxes" => "package",
        _ => return None,
    };
    Some(label)
}

pub fn id_of(label: &str) -> Option<usize> {
    LABELS.iter().position(|l| *l == label)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn maps() {
        assert_eq!(canonical("man"), Some("person"));
        assert_eq!(canonical("White Van"), Some("car"));
        assert_eq!(canonical("tree"), None);
        assert_eq!(id_of("car"), Some(2));
    }
}
