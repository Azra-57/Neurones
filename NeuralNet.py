import matplotlib.pyplot as plt
import numpy as np
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

import Utility

np.random.seed(42) # for reproductibility

class GrandNeuralNet:
    def __init__(self, hidden_layer_sizes=(16,8), activation='tanh', batch_size=8,
                 learning_rate=0.1, eta_decay=False, warm_start=False, 
                 early_stopping=False, patience=0, epoch=200):
      self.n_layers  = len(hidden_layer_sizes)
      self.n_inputs  = 0
      self.n_outputs = 0
      self.n_epoch   = epoch
      self.batch_size  = batch_size
      self.early_stopping = early_stopping
      self.patience       = patience
      self.learning_rate = learning_rate
      self.eta_decay     = eta_decay
      self.warm_start    = warm_start
      self.has_trained   = False
      
      self.weights = [None] * (self.n_layers + 1) # +1: output layer
      self.biases  = [None] * (self.n_layers + 1)
      self.Z       = [None] * (self.n_layers + 1)
      self.A       = [None] * (self.n_layers + 1)
      self.df      = [None] * (self.n_layers + 1)
      
      self.hidden_layer_sizes = hidden_layer_sizes # To later determine
                                                    # weights matrices dim.
      
      if   activation == 'tanh'    : self.activation = Utility.tanh
      elif activation == 'sigmoid' : self.activation = Utility.sigmoid
      elif activation == 'relu'    : self.activation = Utility.relu
      elif activation == 'sintr'   : self.activation = Utility.sintr 
      else : self.activation = Utility.identity
          
      return None
    
    def __weights_initialization(self, X, y):
      # Initialize hidden layers
      n_cols  = X.shape[1] # nb of features of X
      
      self.n_inputs = X.shape[1]
      for l in range (0, self.n_layers):
          n_lines         = self.hidden_layer_sizes[l]
          self.weights[l] = np.random.uniform(-1, 1, (n_lines,n_cols))
          self.biases[l]  = np.random.uniform(-1, 1, (n_lines, 1)) # bias: vector
          n_cols          = n_lines
      
      # Initialize output layer
      l_out = self.n_layers # index of the last layer
      self.n_outputs = y.shape[1]
      self.weights[l_out] = np.random.uniform(-1, 1, (self.n_outputs,n_cols) )
      self.biases[l_out]  = np.random.uniform(-1, 1, (self.n_outputs, 1) )
      
      return None
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, val=0.2):
      if not self.has_trained:
        self.__weights_initialization(X_train, y_train)
      
      if X_val is None:
        X_train, X_val, y_train, y_val = \
          train_test_split(X_train, y_train, test_size=val, random_state=42)
      
      epoch_train_error = []
      epoch_val_error  = []
      
      for e in range(0, self.n_epoch):
          ave_train_error = 0
          batch_train_error = []
          processed_batch = 0
          
          # Re-sample the training data
          X_train, y_train = shuffle(X_train, y_train) # sklearn
          
          # Training / Go over the data in batches
          for start in range(0, X_train.shape[0], self.batch_size):
              batch_X_train = X_train[start:start+self.batch_size].transpose()
              batch_y_train = y_train[start:start+self.batch_size].transpose()
              
              # Forward pass
              error_matrix, _ = self.__feed_forward(batch_X_train, batch_y_train)

              # On convertit la matrice en un seul chiffre (Mean Squared Error)
              batch_error_scalar = np.mean(np.square(error_matrix)) 

              batch_train_error.append(batch_error_scalar)
              ave_train_error += batch_train_error[processed_batch]
              
              # Backpropagation
              self.__backward_pass(batch_X_train, batch_y_train, e)
              
              processed_batch += 1
              # #### Training / End batch process for current epoch

          # Training error
          ave_train_error /= len(batch_train_error)
          epoch_train_error.append(ave_train_error)
              
# --- VALIDATION ---
          val_err_matrix, _ = self.__feed_forward(X_val.transpose(), y_val.transpose())
          
          # Le np.array() garantit que même si c'est du Pandas, ça devient du pur Numpy
          val_error = np.mean(np.square(np.array(val_err_matrix)))
          epoch_val_error.append(val_error)
          # ---------------------------------------
          
          if e % 10 == 0:
              # On ajoute float() par sécurité absolue
              print("* Epoch " + str(e) + " -- Error :   Train : " + \
                    "{:.4f}".format(float(ave_train_error)) + "    Validation : "+ \
                        "{:.4f}".format(float(val_error)))
          
          #### END OF CURRENT EPOCH ####
      #### END OF EPOCHS ####
      
      self.has_trained = True
      
      # Plot error as a function of training epoch
      fig = plt.figure(figsize=(12,8))
      fig.suptitle('Evolution of error during training', fontsize=20)
      plt.plot(epoch_train_error, label="Train")
      plt.plot(epoch_val_error,  label="Validation")
      plt.legend()
      plt.xlabel('Epoch of training', fontsize=20)
      plt.ylabel('Error', fontsize=20)
      plt.show()
      
      return None
    
    def predict(self, X_batch):
      """
      Compute the output for instances in X_batch
      Returns: output probabilities
      """

      X_transpose = X_batch.transpose()

      _, proba = self.__feed_forward(X_transpose)
      probabilities = proba
      return probabilities
    
    def __feed_forward(self, X_batch, y_batch=None):
      """
      Performs a forward pass using batch X_batch
        - Feed the batch through each hidden layer, and compute the output vector
        - Compute the error between output and ground truth y_batch using cross entropy loss
      Parameters:
        X_batch: batch used in forward pass
        y_batch: labels for X_batch
      Returns:
        model error on batch, output probabilities
      """
      A = X_batch
      
      # Feed input signal through the hidden layers
      # 
      for l in range(self.n_layers): 
         self.Z[l] = self.weights[l] @ A + self.biases[l]
         
         # MAGIQUE : On récupère A et df en une seule ligne grâce à  Utility.py
         self.A[l], self.df[l] = self.activation(self.Z[l])
             
         A = self.A[l]

         
      # Compute the output
      # 
      self.Z[self.n_layers] = self.weights[self.n_layers] @ A + self.biases[self.n_layers]
      self.A[self.n_layers] = self.Z[self.n_layers]
      self.df[self.n_layers] = np.ones_like(self.Z[self.n_layers])

  
      # Compute the error
      # 
      error = None
      if y_batch is not None:
          error = self.A[self.n_layers] - y_batch
      
      predictions = self.A[self.n_layers]
      return error, predictions
    
    def __backward_pass(self, X_batch, y_batch, epoch):
      """
      Perform gradient backpropagation
        (ASSUMES output softmax activation & cross-entropy cost)
        About biases update for batch size > 1:
        https://stats.stackexchange.com/questions/373163/how-are-biases-updated-when-batch-size-1
      Parameters:
        X_batch : batch used in forward pass
        y_batch : labels for X_batch
        epoch   : epoch # 
      Returns : None
      """
      m = X_batch.shape[1] # Ajout : on récupère la taille du batch pour moyenner dW plus tard
      
      delta = [None] * (self.n_layers + 1)
      dW = [None] * (self.n_layers + 1)
      db = [None] * (self.n_layers + 1)
      
      # Error on output layer
      # 
      error = self.A[self.n_layers] - y_batch
      delta[self.n_layers] = error # Assignation de l'erreur au delta de sortie

      # Backpropagate the error in the hidden layers
      # 
      for l in range(self.n_layers - 1, -1, -1):   
          # On calcule le delta de la couche l en fonction de la l+1
          delta[l] = (self.weights[l+1].transpose() @ delta[l+1]) * self.df[l]
                
      
      # Update the parameters
      # (Remplacement du TODO)
      A_prev = X_batch 
      
      for l in range(self.n_layers + 1):
          # Entrée de la couche courante (X pour la première, A[l-1] pour les suivantes)
          if l > 0:
              A_prev = self.A[l-1]
              
          # Calcul des dérivées des poids (moyennées sur le batch) et des biais
          dW[l] = (delta[l] @ A_prev.transpose()) / m
          db[l] = self.__ave_delta(delta[l])
          
          # Mise à jour (Descente de gradient)
          self.weights[l] -= self.learning_rate * dW[l]
          self.biases[l]  -= self.learning_rate * db[l]
      
      return None
    
    @staticmethod
    def __ave_delta(delta):
      return np.array([delta.mean(axis=1)]).transpose()
    
    def __str__(self):
      output = ""
      for l in range(0, self.n_layers+1): # +1: output layer
          output += "---- LAYER " + str(l) + "\n"
          output += "  * Weights"+ str(self.weights[l].shape) + "\n"
          output += str(self.weights[l]) + "\n"
          output += "  * Biases"+ str(self.biases[l].shape) + "\n"
          output += str(self.biases[l]) + "\n"
          if self.A[l] is not None:
              output += "  * Activations"+ str(self.A[l].shape) + "\n"
              output += str(self.A[l]) + "\n"
      return output
    
    def __repr__(self):
      return self.__str__()


###############################################################################
# MODULE TEST
###############################################################################
import pandas as pd

def main(): 
    # Load data
    root = ""
    iris_df = pd.read_csv(root + 'iris.csv')
    
    # Extrate attributes names and target
    df_columns = iris_df.columns.values.tolist()
    features = df_columns[0:4]
    label    = df_columns[4:] # ['class']
    
    X = iris_df[features]
    y = iris_df[label]
    y = pd.get_dummies(y, dtype='int') # one-hot encoding
    
    X_train, X_val, y_train, y_val = \
      train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Convert dataframes to numpy arrays
    X_train, y_train = X_train.to_numpy(), y_train.to_numpy()
    X_val, y_val = X_val.to_numpy(), y_val.to_numpy()
    
    # Instanciate a neural network
    nn = NeuralNet(hidden_layer_sizes=(3,2), batch_size=4, activation='tanh',
                   learning_rate=0.01, epoch=100)
    
    # Fit the model
    nn.fit(X_train, y_train, X_val, y_val)
    
    return

if __name__ == '__main__':
    main()