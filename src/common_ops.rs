use std::error::Error;
use tensorflow::{Graph, Session, SessionOptions, SessionRunArgs, Tensor, DataType};

/// 创建一个常量节点
fn create_const_op(
    graph: &mut Graph,
    name: &str,
    values: &[f32],
    shape: &[u64],
) -> Result<tensorflow::Operation, Box<dyn Error>> {
    let mut op = graph.new_operation("Const", name)?;
    let tensor = Tensor::new(shape).with_values(values)?;
    op.set_attr_tensor("value", tensor)?;
    op.set_attr_type("dtype", DataType::Float)?;
    Ok(op.finish()?)
}

/// 矩阵乘法例子: A * B
pub fn matmul_example() -> Result<(), Box<dyn Error>> {
    println!("\n--- 矩阵乘法 (MatMul) 示例 ---");
    let mut graph = Graph::new();

    // 矩阵 A: 2x3
    // [1.0, 2.0, 3.0]
    // [4.0, 5.0, 6.0]
    let a_vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let a_op = create_const_op(&mut graph, "A", &a_vals, &[2, 3])?;

    // 矩阵 B: 3x2
    // [7.0, 8.0]
    // [9.0, 10.0]
    // [11.0, 12.0]
    let b_vals = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let b_op = create_const_op(&mut graph, "B", &b_vals, &[3, 2])?;

    // 矩阵乘法操作
    let mut matmul = graph.new_operation("MatMul", "matmul")?;
    matmul.add_input(a_op);
    matmul.add_input(b_op);
    let matmul_op = matmul.finish()?;

    // 执行计算图
    let session = Session::new(&SessionOptions::new(), &graph)?;
    let mut args = SessionRunArgs::new();
    let token = args.request_fetch(&matmul_op, 0);
    session.run(&mut args)?;

    let output: Tensor<f32> = args.fetch(token)?;
    println!("矩阵 A (2x3) 乘以矩阵 B (3x2) 的结果 (2x2):");
    println!("{:?}", output);

    Ok(())
}

/// 减法和乘法结合的例子: (A - B) * C
pub fn sub_and_mul_example() -> Result<(), Box<dyn Error>> {
    println!("\n--- 组合运算: (A - B) * C 示例 ---");
    let mut graph = Graph::new();

    let a_op = create_const_op(&mut graph, "A", &[10.0], &[1])?;
    let b_op = create_const_op(&mut graph, "B", &[4.0], &[1])?;
    let c_op = create_const_op(&mut graph, "C", &[2.5], &[1])?;

    // 减法 A - B
    let mut sub = graph.new_operation("Sub", "sub")?;
    sub.add_input(a_op);
    sub.add_input(b_op);
    let sub_op = sub.finish()?;

    // 乘法 (A - B) * C
    let mut mul = graph.new_operation("Mul", "mul")?;
    mul.add_input(sub_op);
    mul.add_input(c_op);
    let mul_op = mul.finish()?;

    let session = Session::new(&SessionOptions::new(), &graph)?;
    let mut args = SessionRunArgs::new();
    let token = args.request_fetch(&mul_op, 0);
    session.run(&mut args)?;

    let output: Tensor<f32> = args.fetch(token)?;
    println!("(10.0 - 4.0) * 2.5 = {}", output[0]);

    Ok(())
}

/// 归约求和 (ReduceSum) 例子
pub fn reduce_sum_example() -> Result<(), Box<dyn Error>> {
    println!("\n--- 归约求和 (Sum) 示例 ---");
    let mut graph = Graph::new();

    // 向量: [1.0, 2.0, 3.0, 4.0]
    let input_vals = [1.0, 2.0, 3.0, 4.0];
    let input_op = create_const_op(&mut graph, "Input", &input_vals, &[4])?;

    // ReduceSum 的第二个输入是要沿着哪个维度 (axis) 求和
    // 我们沿着第 0 个维度求和
    let mut axis_op = graph.new_operation("Const", "axis")?;
    let axis_tensor = Tensor::new(&[1]).with_values(&[0i32])?; // axis 通常是 int32
    axis_op.set_attr_tensor("value", axis_tensor)?;
    axis_op.set_attr_type("dtype", DataType::Int32)?;
    let axis = axis_op.finish()?;

    let mut sum = graph.new_operation("Sum", "sum")?;
    sum.add_input(input_op);
    sum.add_input(axis);
    // keep_dims 参数控制是否保留维度，设为 false
    sum.set_attr_bool("keep_dims", false)?;
    let sum_op = sum.finish()?;

    let session = Session::new(&SessionOptions::new(), &graph)?;
    let mut args = SessionRunArgs::new();
    let token = args.request_fetch(&sum_op, 0);
    session.run(&mut args)?;

    let output: Tensor<f32> = args.fetch(token)?;
    println!("向量 [1.0, 2.0, 3.0, 4.0] 的和为: {}", output[0]);

    Ok(())
}
