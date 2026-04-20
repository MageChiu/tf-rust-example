
use tensorflow::Tensor;

fn work() {
    println!("work");
    let values: Vec<u64> = (0..100000).collect();
    let t = Tensor::new(&[2, 50000]).with_values(&values).unwrap();
    dbg!(t);
}

fn main() {
    println!("Hello, world!");
    work();
}
