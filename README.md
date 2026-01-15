# Neural Network from Scratch

A complete neural network implementation built from first principles using only NumPy. This project demonstrates a deep understanding of backpropagation, gradient descent, and the mathematical foundations of deep learning without relying on high-level frameworks like TensorFlow or PyTorch.

## Overview

This implementation showcases the fundamental building blocks of neural networks by manually coding each component: dense layers, activation functions, loss computation, backpropagation, and optimization. The network successfully trains on the MNIST dataset, achieving competitive accuracy through pure mathematical operations. 

## Key Features

### Core Components
- **Dense Layers**: Fully-connected layers with configurable dimensions
- **Activation Functions**: ReLU, Sigmoid, and Softmax implementations
- **Loss Function**: Cross-entropy loss with automatic gradient computation
- **Optimizer**: Stochastic Gradient Descent (SGD) with configurable learning rate
- **Backpropagation**: Manual gradient computation using the chain rule

### Advanced Capabilities
- **Multiple Weight Initialization Strategies**
  - Xavier/Glorot initialization for balanced gradient flow
  - He initialization optimized for ReLU activations
  - Standard normal initialization
- **Numerical Gradient Verification**: Finite difference method to validate backpropagation accuracy
- **Mini-batch Training**: Efficient training with configurable batch sizes
- **Model Persistence**: Save and load trained weights
- **Training Monitoring**: Track loss and accuracy across epochs with validation support

## Architecture

The implemented network follows this structure:
```
Input (784) → Dense(128) → ReLU → Dense(64) → ReLU → Dense(10) → Softmax
```

**Layer Breakdown:**
- **Input Layer**: 784 features (28×28 flattened MNIST images, normalized to [0,1])
- **Hidden Layer 1**: 128 neurons with ReLU activation
- **Hidden Layer 2**: 64 neurons with ReLU activation  
- **Output Layer**: 10 neurons (digit classes 0-9) with Softmax activation

## Technical Implementation

### Forward Propagation
Each layer implements a forward pass that transforms input data:
```python
Y = activation(X @ W + b)
```

### Backpropagation
Gradients flow backward through the network using the chain rule:
```python
dL/dW = X.T @ dL/dY
dL/db = sum(dL/dY, axis=0)
dL/dX = dL/dY @ W.T
```

### Gradient Checking
The implementation includes numerical gradient verification to ensure backpropagation correctness:
```python
numerical_gradient = (f(θ + ε) - f(θ - ε)) / (2ε)
relative_error = ||analytical - numerical|| / (||analytical|| + ||numerical||)
```

## Results

Training on MNIST dataset (60,000 training images, 10,000 test images):
- **Training Configuration**: 10 epochs, batch size 32, learning rate 0.06
- **Performance**: Achieves strong classification accuracy on handwritten digit recognition
- **Convergence**: Demonstrates effective learning through proper gradient flow

## Project Structure

```
neural-network-from-scratch/
├── neural_network.py          # Main implementation
├── README.md                  # This file
├── requirements.txt           # Dependencies
├── examples/
│   └── train_mnist.py        # MNIST training script
├── tests/
│   └── test_gradients.py     # Gradient verification tests
└── data/                     # MNIST dataset (auto-downloaded)
```

## Getting Started

### Prerequisites
```bash
python >= 3.7
numpy >= 1.19.0
```

### Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/neural-network-from-scratch.git
cd neural-network-from-scratch

# Install dependencies
pip install -r requirements.txt
```

### Training the Network
```python
from neural_network import NeuralNetwork, Dense, ReLU, Softmax
from neural_network import CrossEntropyLoss, SGD, load_mnist, one_hot_encode

# Load and prepare data
X_train, y_train, X_test, y_test = load_mnist()
y_train_oh = one_hot_encode(y_train)
y_test_oh = one_hot_encode(y_test)

# Build network
model = NeuralNetwork()
model.add(Dense(784, 128, weight_init='xavier'))
model.add(ReLU())
model.add(Dense(128, 64, weight_init='xavier'))
model.add(ReLU())
model.add(Dense(64, 10, weight_init='xavier'))
model.add(Softmax())

# Compile and train
model.compile(loss=CrossEntropyLoss(), optimizer=SGD(learning_rate=0.06))
history = model.fit(X_train, y_train_oh, epochs=10, batch_size=32,
                    X_val=X_test, y_val=y_test_oh, verbose=True)

# Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test_oh)
print(f"Test Accuracy: {test_acc:.4f}")
```

### Gradient Verification
```python
from neural_network import gradient_check

# Verify backpropagation implementation
X_sample = X_train[:10]
y_sample = y_train_oh[:10]
results = gradient_check(model, X_sample, y_sample)

for param, error in results.items():
    print(f"{param}: relative error = {error:.2e}")
# Errors < 1e-7 indicate correct implementation
```

## Key Learnings

Building this project from scratch reinforced several critical concepts:

1. **Mathematical Foundations**: Deep understanding of matrix calculus, chain rule application, and gradient-based optimization
2. **Numerical Stability**: Importance of careful initialization and numerical precision in avoiding vanishing/exploding gradients
3. **Software Architecture**: Designing modular, extensible systems with clear abstractions
4. **Debugging Complex Systems**: Using numerical gradient checking to validate mathematical implementations

## Why This Matters

While modern deep learning relies on frameworks like PyTorch and TensorFlow, understanding the underlying mechanics is crucial for:
- **Debugging**: Identifying when and why models fail to converge
- **Optimization**: Making informed decisions about architecture and hyperparameters
- **Innovation**: Implementing custom layers or training procedures
- **Interviews**: Demonstrating fundamental ML knowledge beyond API usage

This implementation proves capability to work at the algorithmic level, not just the framework level.

## Limitations & Future Enhancements

**Current Limitations:**
- CPU-only implementation (no GPU acceleration)
- Limited to fully-connected layers
- Basic SGD optimizer (no momentum, Adam, etc.)

**Potential Extensions:**
- Implement convolutional and recurrent layers
- Add advanced optimizers (Adam, RMSprop, AdaGrad)
- Include regularization techniques (L2, dropout, batch normalization)
- Parallel/GPU computation using CuPy or custom CUDA kernels
- Extended loss functions (MSE, Huber, focal loss)

## Technical Skills Demonstrated

- **Machine Learning**: Neural networks, backpropagation, gradient descent, loss functions
- **Mathematics**: Linear algebra, calculus, numerical optimization
- **Python**: Object-oriented programming, NumPy vectorization, type hints
- **Software Engineering**: Modular design, testing, documentation
- **Debugging**: Numerical gradient verification, error analysis

## License

MIT License - feel free to use this code for learning and educational purposes.

## Acknowledgments

- MNIST dataset: Yann LeCun, Corinna Cortes, and Christopher J.C. Burges
- Inspired by Stanford CS231n course materials
- Weight initialization strategies based on research by Xavier Glorot and Kaiming He

----

**Author**: Hemanth Vamsi Krishna Devadula  

