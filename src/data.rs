use serde::{Deserialize, Serialize};
use std::{error::Error, fs::File, io::Read};

#[derive(Serialize, Deserialize, Debug)]
pub struct Data {
    pub training_inputs: Vec<[f64; 2]>,
    pub training_outputs: Vec<f64>,
    pub test_inputs: Vec<[f64; 2]>,
}

pub fn get_data() -> Result<Data, Box<dyn Error>> {
    let mut file = File::open("./data.json")?;
    let mut contents = String::new();
    // Reading alll file contents and storing the entire JSON string in memory
    file.read_to_string(&mut contents)?;
    // Allowing serde_json to convert the JSON-string to a struct whose fields
    // have the same name as the JSON data's keys
    let data: Data = serde_json::from_str(&contents)?;
    Ok(data)
}
