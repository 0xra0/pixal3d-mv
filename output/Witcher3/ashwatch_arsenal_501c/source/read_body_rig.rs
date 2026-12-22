use std::{env, error::Error};
use w3modworkbench::{animation::Skeleton, bundle::Bundle};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let bundle = Bundle::open(args.next().ok_or("bundle path")?)?;
    let index = args.next().ok_or("entry index")?.parse()?;
    let bytes = bundle.read_entry(index, 16 << 20)?;
    let rig = Skeleton::read(&bytes)?;
    for ((name, parent), transform) in rig.names.iter().zip(&rig.parents).zip(&rig.pose) {
        let p = transform.position;
        let q = transform.rotation;
        let s = transform.scale;
        println!("{name}\t{parent}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                 p.x, p.y, p.z, q.w, q.x, q.y, q.z, s.x, s.y, s.z);
    }
    Ok(())
}
