mod data;
use rand::Rng;

#[derive(Debug)]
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

    // This is the activation function. Currently, it is working on the
    // principle that: Output = Activation(Weights x Inputs + Bias)
    fn predict(&self, input: &[f64; 2]) -> f64 {
        let mut sum = self.bias;
        for (i, weight) in self.weights.iter().enumerate() {
            sum += input[i] * weight;
        }

        // Sigmoid returns 0 or 1
        sigmoid(sum)
    }

    fn train(&mut self, inputs: Vec<[f64; 2]>, outputs: Vec<f64>, epochs: usize) {
        for _ in 0..epochs {
            for (i, input) in inputs.iter().enumerate() {
                // Get a prediction for a given input
                let output = self.predict(input);

                // Compute the difference between the actual and the desired output
                let error = outputs[i] - output;

                // Find the gradient of the loss function
                // (sort of like a hint about the direction to adjust the weights in)
                let delta = derivative(output);
                // Adjust the weights and the bias to reduce error in the output
                for j in 0..self.weights.len() {
                    self.weights[j] += self.learning_rate * error * input[j] * delta;
                }

                self.bias += self.learning_rate * error * delta;
            }
        }
    }
}

/// 1 / 1 + e.power(-x); (x :: input)
#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

// Here, x is the result of the sigmoid function. So essentially, this is the
// derivative of the sigmoid function
#[inline]
fn derivative(x: f64) -> f64 {
    x * (1.0 - x)
}

fn main() {
    let d = data::get_data().unwrap();

    let inputs = d.training_inputs;
    let outputs = d.training_outputs;
    let test_inputs = d.test_inputs;

    let mut neural_net = NeuralNetwork::new();
    neural_net.train(inputs, outputs, 10000);

    for input in test_inputs.iter() {
        let prediction = neural_net.predict(input);
        println!("Input: {:?}, Prediction: {:.1}", input, prediction);
    }
}
