# 🧠 Neural Network from Scratch

Une bibliothèque modulaire de réseaux de neurones construite **entièrement from scratch** avec NumPy, démontrant les concepts fondamentaux du deep learning.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![NumPy](https://img.shields.io/badge/NumPy-1.21+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📋 Table des matières

- [Caractéristiques](#-caractéristiques)
- [Installation](#-installation)
- [Démarrage rapide](#-démarrage-rapide)
- [Architecture](#-architecture)
- [Exemples](#-exemples)
- [Documentation](#-documentation)
- [Tests](#-tests)
- [Licence](#-licence)

## ✨ Caractéristiques

### Couches (Layers)
- **Dense** : Couche entièrement connectée avec support pour différents initialiseurs
- **Dropout** : Régularisation par abandon aléatoire de neurones
- **BatchNorm** : Normalisation par batch pour accélérer l'entraînement

### Fonctions d'activation
- **ReLU** : Rectified Linear Unit
- **Sigmoid** : Fonction sigmoïde
- **Tanh** : Tangente hyperbolique
- **Softmax** : Pour classification multi-classes (numériquement stable)
- **LeakyReLU** : ReLU avec fuite pour éviter le "dying ReLU"

### Fonctions de perte
- **MSE** : Mean Squared Error pour la régression
- **BinaryCrossEntropy** : Pour la classification binaire
- **CategoricalCrossEntropy** : Pour la classification multi-classes

### Optimiseurs
- **SGD** : Stochastic Gradient Descent (avec momentum et Nesterov)
- **Adam** : Adaptive Moment Estimation
- **RMSprop** : Root Mean Square Propagation

### Initialiseurs
- **Xavier/Glorot** : Optimal pour Sigmoid/Tanh
- **He/Kaiming** : Optimal pour ReLU
- **Random** : Initialisation aléatoire simple

### Utilitaires
- Gradient checking pour vérifier les implémentations
- One-hot encoding
- Normalisation des données
- Train/test split
- Learning rate scheduling
- Early stopping

## 🚀 Installation

```bash
# Cloner le dépôt
git clone https://github.com/votre-utilisateur/neural-network-from-scratch.git
cd neural-network-from-scratch

# Installer les dépendances
pip install -r requirements.txt
```

### Dépendances

- **NumPy** >= 1.21.0 (requis)
- **Matplotlib** >= 3.5.0 (optionnel, pour les visualisations)
- **scikit-learn** >= 1.0.0 (optionnel, pour charger MNIST)

## 🎯 Démarrage rapide

### Problème XOR

```python
from nn import Sequential, Dense, ReLU, Sigmoid, Adam, BinaryCrossEntropy
import numpy as np

# Données XOR
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
y = np.array([[0], [1], [1], [0]], dtype=np.float64)

# Créer le modèle
model = Sequential()
model.add(Dense(2, 4))      # 2 entrées -> 4 neurones cachés
model.add(ReLU())
model.add(Dense(4, 1))      # 4 cachés -> 1 sortie
model.add(Sigmoid())

# Compiler et entraîner
model.compile(optimizer=Adam(learning_rate=0.1), loss=BinaryCrossEntropy())
history = model.fit(X, y, epochs=1000, verbose=True)

# Prédire
print(model.predict(X))  # Devrait être proche de [[0], [1], [1], [0]]
```

### Classification multi-classes (MNIST)

```python
from nn import Sequential, Dense, ReLU, Softmax, Adam, CategoricalCrossEntropy
from nn.layers import Dropout, BatchNorm

# Construire le modèle
model = Sequential()
model.add(Dense(784, 256, initializer='he'))
model.add(BatchNorm())
model.add(ReLU())
model.add(Dropout(0.3))
model.add(Dense(256, 128, initializer='he'))
model.add(ReLU())
model.add(Dense(128, 10, initializer='xavier'))
model.add(Softmax())

# Compiler
model.compile(optimizer=Adam(learning_rate=0.001), loss=CategoricalCrossEntropy())

# Entraîner
history = model.fit(X_train, y_train, epochs=20, batch_size=32, 
                   validation_data=(X_val, y_val))

# Évaluer
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Accuracy: {accuracy:.2%}")
```

### Régression

```python
from nn import Sequential, Dense, Tanh, Adam, MSE
import numpy as np

# Générer des données sinusoïdales
X = np.linspace(-np.pi, np.pi, 100).reshape(-1, 1)
y = np.sin(X)

# Modèle
model = Sequential()
model.add(Dense(1, 32, initializer='he'))
model.add(Tanh())
model.add(Dense(32, 1))

model.compile(optimizer=Adam(learning_rate=0.01), loss=MSE())
model.fit(X, y, epochs=500)
```

## 📁 Architecture

```
neural_network_from_scratch/
├── nn/
│   ├── __init__.py          # Exports principaux
│   ├── model.py              # Classe Sequential
│   ├── utils.py              # Utilitaires (gradient check, etc.)
│   ├── layers/
│   │   ├── base.py           # Classe abstraite Layer
│   │   ├── dense.py          # Couche entièrement connectée
│   │   ├── dropout.py        # Régularisation Dropout
│   │   └── batchnorm.py      # Batch Normalization
│   ├── activations/
│   │   ├── relu.py
│   │   ├── sigmoid.py
│   │   ├── tanh.py
│   │   ├── softmax.py
│   │   └── leaky_relu.py
│   ├── losses/
│   │   ├── base.py           # Classe abstraite Loss
│   │   ├── mse.py
│   │   └── cross_entropy.py
│   ├── optimizers/
│   │   ├── base.py           # Classe abstraite Optimizer
│   │   ├── sgd.py
│   │   ├── adam.py
│   │   └── rmsprop.py
│   └── initializers/
│       ├── xavier.py
│       ├── he.py
│       └── random.py
├── examples/
│   ├── xor_problem.py        # Problème XOR classique
│   ├── mnist_classifier.py   # Classification MNIST
│   ├── regression.py         # Régression simple
│   └── spiral_dataset.py     # Classification non-linéaire
├── tests/
│   ├── test_layers.py
│   ├── test_activations.py
│   ├── test_gradients.py
│   └── test_optimizers.py
├── visualizations/
│   ├── training_plots.py     # Courbes d'apprentissage
│   ├── decision_boundary.py  # Frontières de décision 2D
│   └── weights_viz.py        # Visualisation des poids
├── requirements.txt
├── README.md
└── main.py                   # Script de démonstration
```

## 📚 Exemples

### Lancer les démos

```bash
# Toutes les démos
python main.py

# Demo spécifique
python main.py --demo xor
python main.py --demo classification
python main.py --demo regression
```

### Exemples détaillés

```bash
# Problème XOR
python examples/xor_problem.py

# Classification MNIST
python examples/mnist_classifier.py

# Régression
python examples/regression.py

# Dataset en spirale
python examples/spiral_dataset.py
```

## 📖 Documentation

### Créer une couche personnalisée

```python
from nn.layers.base import Layer
import numpy as np

class CustomLayer(Layer):
    def __init__(self):
        super().__init__(name="CustomLayer")
        self.trainable = False
    
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        self.input = input_data
        self.output = # votre transformation
        return self.output
    
    def backward(self, output_gradient: np.ndarray, learning_rate: float) -> np.ndarray:
        # Calculer le gradient par rapport à l'entrée
        return input_gradient
```

### Créer une fonction d'activation personnalisée

```python
from nn.layers.base import Layer
import numpy as np

class CustomActivation(Layer):
    def __init__(self):
        super().__init__(name="CustomActivation")
        self.trainable = False
    
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        self.input = input_data
        self.output = # f(x)
        return self.output
    
    def backward(self, output_gradient: np.ndarray, learning_rate: float) -> np.ndarray:
        # Multiplier par f'(x)
        return output_gradient * derivative
```

### Gradient Checking

```python
from nn.utils import gradient_check

# Vérifier que vos gradients sont corrects
passed = gradient_check(model, X_sample, y_sample, epsilon=1e-7)
```

## 🧪 Tests

```bash
# Lancer tous les tests
python -m pytest tests/ -v

# Tests spécifiques
python tests/test_layers.py
python tests/test_activations.py
python tests/test_gradients.py
python tests/test_optimizers.py

# Avec main.py
python main.py --test
```

## 📊 Visualisations

```python
from visualizations import plot_training_history, plot_decision_boundary, plot_weights

# Courbes d'apprentissage
plot_training_history(history)

# Frontière de décision (2D)
plot_decision_boundary(model, X, y)

# Poids du réseau
plot_weights(model)
```

## 🔑 Points clés d'implémentation

### Stabilité numérique
- Softmax stable : soustraction du max avant exp
- Clipping des probabilités pour éviter log(0)
- Initialisation correcte des poids

### Vectorisation
- Pas de boucles Python sur les échantillons
- Utilisation des opérations matricielles NumPy
- Broadcasting pour l'efficacité

### Backpropagation
- Stockage des inputs pour le backward pass
- Gradients moyennés sur le batch
- Support pour les optimiseurs externes

## 📈 Performance

| Dataset | Modèle | Accuracy |
|---------|--------|----------|
| XOR | 2-8-1 | 100% |
| Spiral (3 classes) | 2-64-32-3 | ~98% |
| MNIST | 784-256-128-10 | ~97% |

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésitez pas à :
1. Fork le projet
2. Créer une branche (`git checkout -b feature/amelioration`)
3. Commit vos changements (`git commit -m 'Ajout de fonctionnalité'`)
4. Push sur la branche (`git push origin feature/amelioration`)
5. Ouvrir une Pull Request

## 📝 Licence

Ce projet est sous licence MIT. Voir le fichier `LICENSE` pour plus de détails.

## 🙏 Références

- [Deep Learning Book](https://www.deeplearningbook.org/) - Goodfellow et al.
- [CS231n](http://cs231n.stanford.edu/) - Stanford CNN Course
- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) - Michael Nielsen

---

Fait avec ❤️ pour apprendre le deep learning from scratch !

