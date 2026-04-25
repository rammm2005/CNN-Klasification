import os
import numpy as np
import matplotlib
matplotlib.use('Agg') # Set backend before importing pyplot
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist, fashion_mnist
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score

# Konfigurasi Reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

def load_and_preprocess_data(dataset_name='mnist'):
    """
    Memuat dan melakukan preprocessing data.
    """
    if dataset_name == 'mnist':
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
    else:
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

    # Normalisasi pixel (0-1)
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Reshape ke (batch, 28, 28, 1) karena grayscale
    x_train = x_train.reshape((-1, 28, 28, 1))
    x_test = x_test.reshape((-1, 28, 28, 1))

    # One-hot encoding untuk label
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)

    return (x_train, y_train, y_train_cat), (x_test, y_test, y_test_cat)

def build_model(input_shape=(28, 28, 1), num_classes=10):
    """
    Mendefinisikan arsitektur CNN.
    """
    model = models.Sequential([
        # Convolutional Layer 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        
        # Convolutional Layer 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Flattening
        layers.Flatten(),
        
        # Fully Connected Layer
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5), # Regularisasi untuk mencegah overfitting
        
        # Output Layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def plot_history(history, dataset_name):
    """
    Visualisasi history training (loss & accuracy).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title(f'Accuracy - {dataset_name}')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    # Plot Loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title(f'Loss - {dataset_name}')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(f'{dataset_name.lower()}_history.png')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, dataset_name, labels):
    """
    Visualisasi Confusion Matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix - {dataset_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(f'{dataset_name.lower()}_cm.png')
    plt.show()

def run_experiment(dataset_name='mnist'):
    print(f"\n{'='*20} RUNNING EXPERIMENT: {dataset_name.upper()} {'='*20}")
    
    # Load Data
    (x_train, y_train, y_train_cat), (x_test, y_test, y_test_cat) = load_and_preprocess_data(dataset_name)
    
    # Build Model
    model = build_model()
    model.summary()
    
    # Train Model
    print(f"Training {dataset_name} for 20 epochs...")
    history = model.fit(x_train, y_train_cat, 
                        epochs=20, 
                        batch_size=64, 
                        validation_split=0.1, 
                        verbose=1)
    
    # Evaluate
    y_pred_probs = model.predict(x_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro')
    rec = recall_score(y_test, y_pred, average='macro')
    
    print(f"\nResults for {dataset_name.upper()}:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    
    # Visualization
    plot_history(history, dataset_name)
    
    if dataset_name == 'mnist':
        labels = [str(i) for i in range(10)]
    else:
        labels = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 
                  'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
        
    plot_confusion_matrix(y_test, y_pred, dataset_name, labels)
    
    return {
        'dataset': dataset_name,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'history': history.history
    }

if __name__ == "__main__":
    results = []
    
    # Run for MNIST
    mnist_res = run_experiment('mnist')
    results.append(mnist_res)
    
    # Run for FashionMNIST
    fmnist_res = run_experiment('fashion_mnist')
    results.append(fmnist_res)
    
    # Perbandingan singkat
    print("\n" + "="*50)
    print("COMPARISON SUMMARY")
    print("="*50)
    print(f"{'Dataset':<15} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10}")
    print("-" * 50)
    for res in results:
        print(f"{res['dataset']:<15} | {res['accuracy']:<10.4f} | {res['precision']:<10.4f} | {res['recall']:<10.4f}")
