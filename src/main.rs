use data;
use rand::Rng;

struct NeuralNetwork {
    weights: Vec<f64>,
    bias: f64,
    learning_rate: f64,
}

impl NeuralNetwork {
    fn new() -> Self {
        // ThreadRng is a random number generator that is thread local. This
        // means that for a multi-threaded language like Rust, instead of creating
        // a global random-number-generator that is accessed through Mutex locks
        // by different threads, each threads gets a generator
        let mut range = rand::rng();

        // Now, I am generating two weights
        let weights = vec![range.random_range(0.0..1.0), range.random_range(0.0..1.0)];

        Self {
            weights,
            bias: range.random_range(0.0..1.0),
            learning_rate: 0.1,
        }
    }

    fn predict(&self, input: &[f64; 2]) -> f64 {
        let mut sum = self.bias;
        for (i, weight) in self.weights.iter().enumerate() {
            sum += input[i] * weight;
        }
        sigmoid(sum)
    }
}

/// 1 / 1 + e.power(-x); (x :: input)
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

// Here, x is the result of the sigmoid function. So essentially, this is the
// derivative of the sigmoid function
fn derivative(x: f64) -> f64 {
    x * (1.0 - x)
}

fn main() {
    let d = data::get_data().unwrap();
}
