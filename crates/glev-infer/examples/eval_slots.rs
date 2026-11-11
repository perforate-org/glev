//! Token-level slot-tag accuracy for a pack carrying a slot head.
use std::{env, fs};

use glev_infer::model::Model;
use glev_infer::pack::Pack;

fn main() {
    let mut args = env::args().skip(1);
    let pack_path = args.next().expect("pack path");
    let eval_path = args.next().expect("eval jsonl");
    let bytes = fs::read(&pack_path).expect("read pack");
    let pack = Pack::parse(&bytes).expect("parse pack");
    let model = Model::from_pack(&pack).expect("load model");
    let text = fs::read_to_string(&eval_path).expect("read eval");
    let (mut correct, mut total, mut rows) = (0usize, 0usize, 0usize);
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(line).expect("json row");
        let ids: Vec<u32> = value["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let markers: Vec<usize> = value["markers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let tags: Vec<u8> = value["tags"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let (_, predicted, _) = model.forward_with_slots(&ids, &markers);
        let predicted = predicted.expect("pack has slot head");
        for (index, gold) in tags.iter().enumerate() {
            if index + 1 >= predicted.len() {
                break;
            }
            correct += usize::from(predicted[index + 1] == *gold);
            total += 1;
        }
        rows += 1;
    }
    println!(
        "rows {rows} token accuracy {:.4}",
        correct as f32 / total.max(1) as f32
    );
}
