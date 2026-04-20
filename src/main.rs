
mod common_ops;
use tensorflow::{Graph, Session, SessionOptions, Tensor};

// base example
fn base_example() {
    println!("base example");
    let values: Vec<u64> = (0..100000).collect();
    let t = Tensor::new(&[2, 50000]).with_values(&values).unwrap();
    dbg!(t);
}

fn tensor_example() -> Result<(), Box<dyn std::error::Error>> {
    println!("--- 基础张量操作 ---");
    // 1. 创建一个张量 (Tensor)
    // 形状为 [2, 3] 的二维矩阵，即 2 行 3 列
    let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let t1 = Tensor::new(&[2, 3]).with_values(&values)?;
    println!("创建张量 t1: {:?}", t1);

    println!("\n--- 计算图与加法运算 ---");
    // 2. 创建一个计算图 (Graph)
    let mut graph = Graph::new();
    
    // 3. 在图中添加常量节点
    let mut a_op = graph.new_operation("Const", "a")?;
    a_op.set_attr_tensor("value", Tensor::new(&[1]).with_values(&[10.0f32])?)?;
    a_op.set_attr_type("dtype", tensorflow::DataType::Float)?;
    let a = a_op.finish()?;

    let mut b_op = graph.new_operation("Const", "b")?;
    b_op.set_attr_tensor("value", Tensor::new(&[1]).with_values(&[20.0f32])?)?;
    b_op.set_attr_type("dtype", tensorflow::DataType::Float)?;
    let b = b_op.finish()?;

    // 4. 在图中添加加法操作节点: c = a + b
    let mut add_op = graph.new_operation("Add", "c")?;
    add_op.add_input(a);
    add_op.add_input(b);
    let c = add_op.finish()?;

    // 5. 创建会话 (Session) 并执行图
    let session = Session::new(&SessionOptions::new(), &graph)?;
    
    // 6. 运行会话，获取节点 c 的输出
    let mut args = tensorflow::SessionRunArgs::new();
    let c_token = args.request_fetch(&c, 0);
    session.run(&mut args)?;

    // 7. 获取结果并打印
    let output: Tensor<f32> = args.fetch(c_token)?;
    println!("a (10.0) + b (20.0) 的计算结果为: {}", output[0]);

    Ok(())
}

fn main() {
    let base_example_enabled = false;
    if base_example_enabled {
        println!("base example");
        base_example();
    }


    println!("Hello, TensorFlow Rust!");
    if let Err(e) = tensor_example() {
        eprintln!("Error: {}", e);
    }

    if let Err(e) = common_ops::matmul_example() {
        eprintln!("Error in matmul_example: {}", e);
    }
    
    if let Err(e) = common_ops::sub_and_mul_example() {
        eprintln!("Error in sub_and_mul_example: {}", e);
    }

    if let Err(e) = common_ops::reduce_sum_example() {
        eprintln!("Error in reduce_sum_example: {}", e);
    }
}
