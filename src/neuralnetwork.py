#!/usr/bin/env python3
#CS5720: Neural Network Fundamentals


import numpy as np
import struct
import gzip
from typing import List, Tuple, Dict
import pickle


# ============================================================================
# Data Loading Utilities
# ============================================================================

def load_mnist(path='data/'):
    """
    Load MNIST dataset from files or download if not present.
    
    Returns:
        X_train, y_train, X_test, y_test as numpy arrays
    """
    import os
    import urllib.request
    
    # Create data directory if it doesn't exist
    if not os.path.exists(path):
        os.makedirs(path)
    
    # MNIST file information
    files = {
        'train_images': 'train-images-idx3-ubyte.gz',
        'train_labels': 'train-labels-idx1-ubyte.gz',
        'test_images': 't10k-images-idx3-ubyte.gz',
        'test_labels': 't10k-labels-idx1-ubyte.gz'
    }
    
    # Download files if not present
    base_url = 'https://raw.githubusercontent.com/fgnt/mnist/master/'
    for file in files.values():
        filepath = os.path.join(path, file)
        if not os.path.exists(filepath):
            print(f"Downloading {file}...")
            urllib.request.urlretrieve(base_url + file, filepath)
    
    # Load data
    def load_images(filename):
        with gzip.open(filename, 'rb') as f:
            magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
            images = np.frombuffer(f.read(), dtype=np.uint8)
            images = images.reshape(num, rows * cols)
            return images / 255.0  # Normalize to [0, 1]
    
    def load_labels(filename):
        with gzip.open(filename, 'rb') as f:
            magic, num = struct.unpack('>II', f.read(8))
            labels = np.frombuffer(f.read(), dtype=np.uint8)
            return labels
    
    X_train = load_images(os.path.join(path, files['train_images']))
    y_train = load_labels(os.path.join(path, files['train_labels']))
    X_test = load_images(os.path.join(path, files['test_images']))
    y_test = load_labels(os.path.join(path, files['test_labels']))
    
    return X_train, y_train, X_test, y_test


def one_hot_encode(y, num_classes=10):
    """Convert integer labels to one-hot encoding."""
    one_hot = np.zeros((y.shape[0], num_classes))
    one_hot[np.arange(y.shape[0]), y] = 1
    return one_hot


# ============================================================================
# Layer Implementations
# ============================================================================

class Layer:
    """Base class for all layers."""
    def forward(self, X):
        pass
    
    def backward(self, dL_dY):
        pass
    
    def get_params(self):
        return {}
    
    def get_grads(self):
        return {}
    
    def set_params(self, params):
        pass


class Dense(Layer):

    def __init__(self, input_dim, output_dim, weight_init='xavier'):
       self.input_dim = input_dim
       self.output_dim = output_dim

    # Hint: Use different initialization strategies:
    # - 'xavier': sqrt(2 / (input_dim + output_dim))
    # - 'he': sqrt(2 / input_dim)
    # - 'normal': standard normal * 0.01
       if weight_init == 'xavier':
        scale = np.sqrt(2.0 / (input_dim + output_dim))
       elif weight_init == 'he':
        scale = np.sqrt(2.0 / input_dim)
       elif weight_init == 'normal':
        scale = 0.01
       else:
        raise ValueError(f"Unknown weight initialization strategy: {weight_init}")

       self.W = np.random.randn(input_dim, output_dim) * scale
       self.b = np.zeros(output_dim)  # Shape: (output_dim,)

    # Storage for backward pass
       self.X = None
       self.dW = None
       self.db = None

    def forward(self, X):
      """
        Forward pass: Y = XW + b
    
       Args:
         X: Input data, shape (batch_size, input_dim)
        
      Returns:
        Y: Output data, shape (batch_size, output_dim)
       """
      self.X = X  # store for backward pass
      out = np.dot(X, self.W) + self.b
      return out
    
    def backward(self, dL_dY):
       """
       Backward pass: compute gradients.
    
       Args:
        dL_dY: Gradient of loss w.r.t. output, shape (batch_size, output_dim)
        
       Returns:
        dL_dX: Gradient of loss w.r.t. input, shape (batch_size, input_dim)
      """
       if self.X is None:
         raise ValueError("Must call forward() before backward()")
    
    # Gradients w.r.t. weights and biases (summed, not averaged)
       self.dW = self.X.T @ dL_dY  # (input_dim, output_dim)
       self.db = np.sum(dL_dY, axis=0)  # (output_dim,)
    
    # Gradient w.r.t. input
       dL_dX = dL_dY @ self.W.T  # (batch_size, input_dim)
    
       return dL_dX
  
    def get_params(self):
        return {'W': self.W, 'b': self.b}
    
    def get_grads(self):
        return {'W': self.dW, 'b': self.db}
    
    def set_params(self, params):
        self.W = params['W']
        self.b = params['b']


# ============================================================================
# Activation Functions
# ============================================================================

class Activation(Layer):
    """Base class for activation functions."""
    def __init__(self):
        self.cache = None


class ReLU(Activation):
    """Rectified Linear Unit activation function."""
    
    def forward(self, X):
        """
        Forward pass: f(x) = max(0, x)
        
        Args:
            X: Input data
            
        Returns:
            Output after applying ReLU
        """
        self.X = X
        return np.maximum(0, X)
    
    def backward(self, dL_dY):
        """
        Backward pass: f'(x) = 1 if x > 0 else 0
        
        Args:
            dL_dY: Gradient of loss w.r.t. output
            
        Returns:
            dL_dX: Gradient of loss w.r.t. input
        """
        dX = (self.X > 0).astype(float) * dL_dY
        return dX


class Sigmoid(Activation):
    """Sigmoid activation function."""
    
    def forward(self, X):
        """
        Forward pass: f(x) = 1 / (1 + exp(-x))
        
        Args:
            X: Input data
            
        Returns:
            Output after applying sigmoid
        """
        self.Y = 1 / (1 + np.exp(-X))
        return self.Y
    
    def backward(self, dL_dY):
        """
        Backward pass: f'(x) = f(x) * (1 - f(x))
        
        Args:
            dL_dY: Gradient of loss w.r.t. output
            
        Returns:
            dL_dX: Gradient of loss w.r.t. input
        """

        dX = dL_dY * (self.Y * (1 - self.Y))
        return dX

class Softmax(Activation):
    """Softmax activation function."""
    
    def forward(self, X):
        """
        Forward pass: f(x_i) = exp(x_i) / sum(exp(x))
        
        Args:
            X: Input data, shape (batch_size, num_classes)
            
        Returns:
            Output probabilities, shape (batch_size, num_classes)
        """
        # Hint: Subtract max for numerical stability
        shifted_X = X - np.max(X, axis=1, keepdims=True)
        exp_X = np.exp(shifted_X)
        self.Y = exp_X / np.sum(exp_X, axis=1, keepdims=True)
        return self.Y
    
    def backward(self, dL_dY):
        """
        Backward pass for softmax.
        
        Args:
            dL_dY: Gradient of loss w.r.t. output, shape (batch_size, num_classes)
            
        Returns:
            dL_dX: Gradient of loss w.r.t. input, shape (batch_size, num_classes)
        """
        # Using Jacobian: dS/dx = diag(S) - S S^T
        batch_size, num_classes = self.Y.shape
        dL_dX = np.zeros_like(dL_dY)

        for i in range(batch_size):
            y = self.Y[i].reshape(-1, 1)  # (num_classes, 1)
            jacobian = np.diagflat(y) - (y @ y.T)
            dL_dX[i] = dL_dY[i] @ jacobian  # (num_classes,)
        
        return dL_dX


# ============================================================================
# Loss Functions
# ============================================================================

class Loss:
    """Base class for loss functions."""
    def compute(self, y_pred, y_true):
        pass
    
    def gradient(self, y_pred, y_true):
        pass


class MSELoss(Loss):
    """Mean Squared Error loss."""
    
    def compute(self, y_pred, y_true):
        """
        Compute MSE loss: L = 0.5 * mean((y_pred - y_true)^2)
        
        Args:
            y_pred: Predictions, shape (batch_size, num_features)
            y_true: True values, shape (batch_size, num_features)
            
        Returns:
            Scalar loss value
        """
        loss = 0.5 * np.mean((y_pred - y_true) ** 2)
        return loss
    
    def gradient(self, y_pred, y_true):
        """
        Compute gradient of MSE loss.
        
        Args:
            y_pred: Predictions
            y_true: True values
            
        Returns:
            Gradient w.r.t. predictions
        """
        # dL/dy_pred = (y_pred - y_true) / batch_size
        batch_size = y_pred.shape[0]
        dL_dy_pred = (y_pred - y_true) / batch_size
        return dL_dy_pred

class CrossEntropyLoss(Loss):
    """Cross-entropy loss for classification."""
    
    def compute(self, y_pred, y_true):
        """
        Compute cross-entropy loss: L = -mean(sum(y_true * log(y_pred)))
        
        Args:
            y_pred: Predicted probabilities, shape (batch_size, num_classes)
            y_true: True labels (one-hot), shape (batch_size, num_classes)
            
        Returns:
            Scalar loss value
        """
        eps = 1e-15
        clipped_preds = np.clip(y_pred, eps, 1 - eps)
        loss = -np.mean(np.sum(y_true * np.log(clipped_preds), axis=1))
        return loss
    
    def gradient(self, y_pred, y_true):
        """
        Compute gradient of cross-entropy loss.
        
        Args:
            y_pred: Predicted probabilities
            y_true: True labels (one-hot)
            
        Returns:
            Gradient w.r.t. predictions
        """
        batch_size = y_pred.shape[0]
        grad = (y_pred - y_true) / batch_size
        return grad


# ============================================================================
# Optimizers
# ============================================================================

class Optimizer:
    """Base class for optimizers."""
    def update(self, params, grads):
        pass

class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer."""
    
    def __init__(self, learning_rate=0.001):
        self.lr = learning_rate
    
    def update(self, params, grads):
        """
        Update parameters using vanilla SGD.
        
        Args:
            params: Dictionary of parameters
            grads: Dictionary of gradients
        """
        for key in params:
            params[key] = params[key].astype(np.float64) 
            params[key] -= self.lr * grads[key]

class Momentum(Optimizer):
    """SGD with momentum optimizer."""
    
    def __init__(self, learning_rate=0.001, momentum=0.9):
        self.lr = learning_rate
        self.momentum = momentum
        self.velocity = {}
    
    def update(self, params, grads):
        """
        Update parameters using SGD with momentum.
        
        Args:
            params: Dictionary of parameters
            grads: Dictionary of gradients
        """
        # params = params + v
        for key in params:
            if key not in self.velocity:
                self.velocity[key] = np.zeros_like(params[key])
            
            self.velocity[key] = self.momentum * self.velocity[key] - self.lr * grads[key]
            params[key] = params[key].astype(np.float64)
            params[key] += self.velocity[key]


# ============================================================================
# Neural Network Class
# ============================================================================

class NeuralNetwork:
    """
    Modular neural network implementation.
    
    Example usage:
        model = NeuralNetwork()
        model.add(Dense(784, 128))
        model.add(ReLU())
        model.add(Dense(128, 10))
        model.add(Softmax())
        model.compile(loss=CrossEntropyLoss(), optimizer=SGD(0.01))
        model.fit(X_train, y_train, epochs=10, batch_size=32)
    """
    
    def __init__(self):
        self.layers = []
        self.loss_fn = None
        self.optimizer = None
    
    def add(self, layer):
        """Add a layer to the network."""
        self.layers.append(layer)
    
    def compile(self, loss, optimizer):
        """Configure the model for training."""
        self.loss_fn = loss
        self.optimizer = optimizer
    
    def forward(self, X):
        """
        Forward propagation through all layers.
        """
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out
    
    def backward(self, dL_dY):
        """
        Backward propagation through all layers in reverse order.
        """
        grad = dL_dY
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
    
    def update_params(self):
        """Update parameters of all trainable layers using the optimizer."""
        for layer in self.layers:
            if hasattr(layer, 'get_params') and hasattr(layer, 'get_grads'):
                params = layer.get_params()
                grads = layer.get_grads()
                self.optimizer.update(params, grads)
                layer.set_params(params)
    
    def fit(self, X_train, y_train, epochs, batch_size, 
            X_val=None, y_val=None, verbose=True):
        """
        Train the neural network.
        """
        history = {'train_loss': [], 'train_acc': [], 
                   'val_loss': [], 'val_acc': []}
        
        n_samples = X_train.shape[0]
        
        for epoch in range(epochs):
            # 1. Shuffle training data
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            X_train, y_train = X_train[indices], y_train[indices]
            
            epoch_loss, epoch_correct = 0, 0
            
            # 2. Mini-batch training
            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                X_batch, y_batch = X_train[start:end], y_train[start:end]
                
                # 3. Forward pass
                y_pred = self.forward(X_batch)
                
                # 4. Compute loss
                loss = self.loss_fn.compute(y_pred, y_batch)
                epoch_loss += loss * len(X_batch)
                
                # Accuracy tracking
                preds = np.argmax(y_pred, axis=1)
                labels = np.argmax(y_batch, axis=1)
                epoch_correct += np.sum(preds == labels)
                
                # 5. Backward pass
                dL_dY = self.loss_fn.gradient(y_pred, y_batch)
                self.backward(dL_dY)
                
                # 6. Update parameters
                self.update_params()
            
            # Epoch metrics
            train_loss = epoch_loss / n_samples
            train_acc = epoch_correct / n_samples
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            
            # Validation
            if X_val is not None and y_val is not None:
                val_loss, val_acc = self.evaluate(X_val, y_val)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
            else:
                history['val_loss'].append(None)
                history['val_acc'].append(None)
            
            if verbose:
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"loss: {train_loss:.4f} - acc: {train_acc:.4f}", end="")
                if X_val is not None and y_val is not None:
                    print(f" - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")
                else:
                    print()
        
        return history
    
    def predict(self, X):
        """Make predictions (class indices for classification)."""
        y_pred = self.forward(X)
        return np.argmax(y_pred, axis=1)
    
    def evaluate(self, X, y):
        """Evaluate model performance."""
        y_pred = self.forward(X)
        loss = self.loss_fn.compute(y_pred, y)
        acc = np.mean(np.argmax(y_pred, axis=1) == np.argmax(y, axis=1))
        return loss, acc
    
    def save_weights(self, filename):
        """Save model weights to file."""
        weights = {}
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'get_params'):
                weights[f'layer_{i}'] = layer.get_params()
        np.savez(filename, **weights)
    
    def load_weights(self, filename):
        """Load model weights from file."""
        weights = np.load(filename, allow_pickle=True)
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'set_params') and f'layer_{i}' in weights:
                layer.set_params(weights[f'layer_{i}'].item())


# ============================================================================
# Gradient Checking
# ============================================================================

def gradient_check(model, X, y, epsilon=1e-7):
    """
    Verify gradients using finite differences.
    
    Args:
        model: Neural network model
        X: Sample input data
        y: Sample labels
        epsilon: Small value for numerical differentiation
        
    Returns:
        Dictionary with gradient checking results
    """
    results = {}
    batch_size = X.shape[0]

    # 1. Forward & backward pass to get analytical gradients
    y_pred = model.forward(X)
    loss = model.loss_fn.compute(y_pred, y)
    dL_dY = model.loss_fn.gradient(y_pred, y)
    model.backward(dL_dY)

    # Collect analytical grads
    analytical_grads = {}
    for i, layer in enumerate(model.layers):
        if hasattr(layer, 'get_grads'):
            analytical_grads[f'layer_{i}'] = layer.get_grads()

    # 2. Numerical gradients (finite difference)
    for i, layer in enumerate(model.layers):
        if hasattr(layer, 'get_params'):
            params = layer.get_params()
            grads_num = {}
            
            for key in params:
                grad_num = np.zeros_like(params[key])
                it = np.nditer(params[key], flags=['multi_index'], op_flags=['readwrite'])
                
                while not it.finished:
                    idx = it.multi_index
                    old_val = params[key][idx]

                    # f(x + epsilon)
                    params[key][idx] = old_val + epsilon
                    layer.set_params(params)
                    plus_loss = model.loss_fn.compute(model.forward(X), y)

                    # f(x - epsilon)
                    params[key][idx] = old_val - epsilon
                    layer.set_params(params)
                    minus_loss = model.loss_fn.compute(model.forward(X), y)

                    # Restore original value
                    params[key][idx] = old_val
                    layer.set_params(params)

                    # Finite difference (scale by batch_size to match Dense.backward)
                    #grad_num[idx] = ((plus_loss - minus_loss) / (2 * epsilon))
                    grad_num[idx] = ((plus_loss - minus_loss) / (2 * epsilon))* X.shape[0]
                    it.iternext()

                grads_num[key] = grad_num

            # 3. Compare with analytical gradients
            if f'layer_{i}' in analytical_grads:
                for key in grads_num:
                    if key in analytical_grads[f'layer_{i}']:
                        num = grads_num[key]
                        ana = analytical_grads[f'layer_{i}'][key]
                        numerator = np.linalg.norm(ana - num)
                        denominator = np.linalg.norm(ana) + np.linalg.norm(num) + 1e-12
                        rel_error = numerator / denominator
                        results[f'layer_{i}_{key}'] = rel_error

    return results

# ============================================================================
# Main Training Script
# ============================================================================

if __name__ == "__main__":
    # Load MNIST dataset
    print("Loading MNIST dataset...")
    X_train, y_train, X_test, y_test = load_mnist()
    
    # Convert labels to one-hot encoding
    y_train_oh = one_hot_encode(y_train)
    y_test_oh = one_hot_encode(y_test)
    
    # Create model
    print("Building neural network...")
    model = NeuralNetwork()
    
    # Input (784) → Dense (128) → ReLU → Dense (64) → ReLU → Dense (10) → Softmax
    model.add(Dense(784, 128, weight_init='xavier'))
    model.add(ReLU())
    model.add(Dense(128, 64, weight_init='xavier'))
    model.add(ReLU())
    model.add(Dense(64, 10, weight_init='xavier'))
    model.add(Softmax())
    

    model.compile(loss=CrossEntropyLoss(), optimizer=SGD(learning_rate=0.06))
    
    print("Training model...")
    history = model.fit(X_train, y_train_oh, 
                        epochs=10, batch_size=32, 
                        X_val=X_test, y_val=y_test_oh, 
                        verbose=True)
    
    print("Evaluating model...")
    test_loss, test_acc = model.evaluate(X_test, y_test_oh)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
    

    model.save_weights('model_weights.npz')
    
    with open('training_log.txt', 'w') as f:
        f.write("Training Log\n")
        for epoch in range(len(history['train_loss'])):
            f.write(f"Epoch {epoch+1}: "
                    f"Train Loss={history['train_loss'][epoch]:.4f}, "
                    f"Train Acc={history['train_acc'][epoch]:.4f}, "
                    f"Val Loss={history['val_loss'][epoch]}, "
                    f"Val Acc={history['val_acc'][epoch]}\n")
    
    predictions = model.predict(X_test[:100])
    np.savetxt('predictions_sample.txt', predictions, fmt='%d')
    
    print("Training complete!")
