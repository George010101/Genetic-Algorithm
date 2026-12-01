# Import libraries
import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt


# Import data
data = pd.read_csv("D:\Medipol-MEBIS\Courses\AI-Principles\Wustl-IIoT-2021\Insider_Threat_dataset.csv")
print(data.head())
print(data.info())
print(data["potential_threat"].unique())

# Extract calssification target
target = data.loc[:, "potential_threat"]

# Extract all other columns except 'potential_threat' as predictors
data_predictors = data.loc[:, data.columns != 'potential_threat']

# Store user ID before excluding it
user_ids = data['user'].copy()

# Exclude the first column (user ID)
data_predictors = data_predictors.drop('user', axis=1)
data_predictors = data_predictors.drop('first_use_date', axis=1)

# Create a list of predictor names
predictor_names = data_predictors.columns

print(f"Features used: {len(predictor_names)}")
print(f"Feature names: {list(predictor_names)}")

# Split data
x_train, x_test, y_train, y_test = train_test_split(data_predictors, target, test_size=0.3, random_state=0)

#Create an initial population
def generate_random_individuals(population_size, num_features, min_features, max_features):
    individuals = np.zeros((population_size, num_features))
    for i in range(population_size):
        num_ones = np.random.randint(min_features, max_features+1)
        ones_indices = np.random.choice(num_features, num_ones, replace=False)
        individuals[i, ones_indices] = 1
    return individuals

#Train a model on every chromosome from the population and calculate F1
# 2.& 3.: Train model and get precision
# predictor_names which contains binary representation of predictors
# Every chromosome will be in fact a predictor_names
#Later on, main code will iterate from first to last row to obtain F1 scores for every chromosome.

def train_model(x_train, x_test, y_train, y_test, predictor_names):
    x_train = x_train.loc[:, predictor_names]
    x_test = x_test.loc[:, predictor_names]
    
    #Building the random forest model 
    mdl = RandomForestClassifier(random_state=1) #Creating the Random Forest Classifier Model
    mdl.fit(x_train, y_train)                    #Training the Model with x_train & y_train
    y_hat = mdl.predict(x_test)                  #Predicting the x_test 
    F1_Score = f1_score(y_test, y_hat)      #F1-Score: The best value is 1 and the worst value is 0.
    return F1_Score

#Selecting parents
def choose_parents(population,F1,elite_percent):

    # Get elite of top 0.4 which do not mutate
    elite_num = int(round(((elite_percent*population.shape[0]) // 2) * 2)) #Cal Num of elite chromosomes to keep
    ind_ac = np.argsort(-F1) #Sort in descending order
    top_perc = ind_ac[:elite_num]
    elite_population = population[top_perc,:]   # We should keep this elite
    
    # Normalize F1 to obtain weights for roulette wheel selection
    weight_norm = F1 / F1.sum()     # calculate normalised weight from F1
    weight_comu = weight_norm.cumsum()          # calc cumulative weight from F1
   
    # Roulette wheel selection   
    num_parents_wo_elite = population.shape[0] - elite_num
    parents_wo_elite = np.empty([num_parents_wo_elite,population.shape[1]])
    for count in range(num_parents_wo_elite):
        b = weight_comu[-1]                         # current last element of weight_comu 
        rand_num = np.random.uniform(0,b)         # random foating-point number btw 0 and current max weight_comu
        
        indices = np.searchsorted(weight_comu,rand_num) # get indices of the number in weight_comu greater than rand_num
        parents_wo_elite[count,:] = population[indices, :]
        
    parents = np.concatenate((elite_population, parents_wo_elite), axis=0)  # Concatenate elite and parents_wo_elite to get all parents
    return parents


#Generate children and mutate with probability
def one_point_crossover(parents,elite_percent,mutation_probability,min_features, max_features):
    elite_num = int(round(((elite_percent*population.shape[0]) // 2) * 2))
    crossover_population = np.zeros((parents.shape[0],parents.shape[1]))
    crossover_population[0:elite_num,:] = parents[0:elite_num,:]
    
    for ii in range(int((parents.shape[0]-elite_num)/2)):
        n = 2*ii+elite_num                    # gives even number
        parents_couple = parents[n:n+2, :]    # comb of parents
        b2 = parents.shape[1]                 # num of features
        rand_n = np.random.randint(1, b2-1)   # generate rand number from 1 to num_of_features-1
        crossover_population[n,:] = np.concatenate([parents_couple[0, :rand_n], parents_couple[1, rand_n:]])
        crossover_population[n+1,:] = np.concatenate([parents_couple[1, :rand_n], parents_couple[0, rand_n:]])
        
    #check if every child has minimum/maximum number of features or all true values
    for kk in range(crossover_population.shape[0]):
        Sum = np.sum(crossover_population[kk,:])
        if Sum > max_features:
            # if the number of 1s is bigger than max number of features
            excess = int(Sum - max_features)
            indices = np.where(crossover_population[kk,:] == 1)[0]
            position1 = np.random.choice(indices, size=excess, replace=False)       
            crossover_population[kk, position1] = 0 # put 0s in random positions
        elif Sum < min_features:
            # if the number of 1s is smaller than min number of features
            missing = int(min_features - Sum)
            indices = np.where(crossover_population[kk,:] == 0)[0]
            position2 = np.random.choice(indices, size=missing, replace=False) 
            crossover_population[kk, position2] = 1 # put 1s in random positions

    # mutation
    child_row = crossover_population.shape[0]
    child_col = crossover_population.shape[1]
    num_mutations = round(child_row*child_col*mutation_probability)     
    for jj in range(num_mutations):
        ind_row = np.random.randint(0,child_row) # random number btw 0 and num of rows
        ind_col = np.random.randint(0,child_col) # random number btw 0 and num of colmns
        if (crossover_population[ind_row,ind_col] == 0 and 
            np.sum(crossover_population[ind_row,:]) < max_features):
            crossover_population[ind_row,ind_col] = 1
        elif (crossover_population[ind_row,ind_col] == 1 and 
              np.sum(crossover_population[ind_row,:]) >= min_features+1):
            crossover_population[ind_row,ind_col] = 0 
    
    return crossover_population


# Hyperparameters
num_features = data_predictors.shape[1]
min_features = 4            # minimal number of features in a subset of features
population_size = 8         # size of population (number of instances)
max_iterations = 8          # maximum number of iterations
elite_percent = 0.4         # percentage of elite population which doesn't mutate
mutation_probability = 0.2  # percentage of total genes that mutate
max_features = num_features # maximum number of features in a subset of features


# Main loop - gen 0
#1&2 generate population
population = generate_random_individuals(population_size, num_features, min_features, max_features)   
#3&4 train model
F1 = np.zeros(population_size);   #Array of F1 per chromosome
predictor_names = data_predictors.columns #All input features
response_name = target.name   #store label

for i in range(population_size):
    predictor_names_i = predictor_names[population[i,:]==1]
    F1_i = train_model(x_train,x_test,y_train,y_test,predictor_names_i)
    F1[i] = F1_i
gen = 0

best_acc_i = np.zeros(max_iterations)    
best_acc_i[gen] = max(F1)     # keep best F1 from 1st gen

# Track best features per iteration
best_features_per_iteration = np.zeros((max_iterations, num_features))
ind_max_acc_gen0 = np.argmax(F1)
best_features_per_iteration[gen, :] = population[ind_max_acc_gen0, :]

# Main loop - gen > 0
while gen < max_iterations-1:
    print('Begin iteration num {}/{}'.format(gen+2,max_iterations))
    gen += 1
    parents = choose_parents(population, F1, elite_percent)
    children = one_point_crossover(parents,elite_percent,mutation_probability,min_features,max_features)
    population = children
    #Evaluation
    for ind in range(population_size):
        predictor_names_ind = predictor_names[population[ind,:]==1]
        F1_ind = train_model(x_train,x_test,y_train,y_test,predictor_names_ind)
        F1[ind] = F1_ind
    best_acc_i[gen] = max(F1)
    
    # Track best features for this iteration
    ind_max_acc_gen = np.argmax(F1)
    best_features_per_iteration[gen, :] = population[ind_max_acc_gen, :]
    
ind_max_acc = np.argmax(F1)
best_features = population[ind_max_acc,:]

# Plots - Post-processing
best_features_names = predictor_names[best_features==1]

# Calculate last iteration selected for each feature
last_iteration_selected = np.zeros(num_features)
for feature_idx in range(num_features):
    selected_iterations = np.where(best_features_per_iteration[:, feature_idx] == 1)[0]
    if len(selected_iterations) > 0:
        last_iteration_selected[feature_idx] = selected_iterations[-1] + 1  # +1 for 1-based indexing
    else:
        last_iteration_selected[feature_idx] = 0  # Never selected

# Figure 1: Final Selected Features
plt.figure(figsize=(12, 6))
colors = ['#2ecc71' if best_features[i]==1 else '#e74c3c' for i in range(len(predictor_names))]
bars = plt.bar(range(len(predictor_names)), best_features, color=colors, edgecolor='black', linewidth=1.5, alpha=0.8)
plt.xlabel('Feature Name', fontsize=14, fontweight='bold', labelpad=10)
plt.ylabel('Selected (1) / Not Selected (0)', fontsize=14, fontweight='bold', labelpad=10)
plt.title(f'Final Selected Features (Total: {int(sum(best_features))} out of {len(predictor_names)})', 
          fontsize=16, fontweight='bold', pad=20)
plt.xticks(range(len(predictor_names)), predictor_names, rotation=45, ha='right', fontsize=11)
plt.yticks([0, 1], fontsize=12)
plt.grid(True, alpha=0.3, axis='y', linestyle='--')
plt.tight_layout(pad=2.0)
plt.show()

# Figure 2: Feature Selection Timeline (Heatmap)
plt.figure(figsize=(12, 8))
im = plt.imshow(best_features_per_iteration.T, aspect='auto', cmap='RdYlGn', interpolation='nearest')
plt.xlabel('Generation', fontsize=14, fontweight='bold', labelpad=10)
plt.ylabel('Feature Name', fontsize=14, fontweight='bold', labelpad=10)
plt.title('Feature Selection Timeline Across Generations', fontsize=16, fontweight='bold', pad=20)
plt.xticks(range(max_iterations), range(1, max_iterations + 1), fontsize=12)
plt.yticks(range(len(predictor_names)), predictor_names, fontsize=11)
cbar = plt.colorbar(im, pad=0.02)
cbar.set_label('Selected (1) / Not Selected (0)', rotation=270, labelpad=25, fontsize=12, fontweight='bold')
cbar.ax.tick_params(labelsize=11)
plt.tight_layout(pad=2.0)
plt.show()

# Figure 3: Last Generation Each Feature Was Selected
plt.figure(figsize=(12, 6))
colors_final = ['#2ecc71' if best_features[i]==1 else '#95a5a6' for i in range(len(predictor_names))]
bars = plt.bar(range(len(predictor_names)), last_iteration_selected, color=colors_final, 
               edgecolor='black', linewidth=1.5, alpha=0.8)
plt.xlabel('Feature Name', fontsize=14, fontweight='bold', labelpad=10)
plt.ylabel('Last Generation Selected', fontsize=14, fontweight='bold', labelpad=10)
plt.title('Last Generation Each Feature Was Selected', fontsize=16, fontweight='bold', pad=20)
plt.xticks(range(len(predictor_names)), predictor_names, rotation=45, ha='right', fontsize=11)
plt.yticks(range(max_iterations + 1), fontsize=12)
plt.grid(True, alpha=0.3, axis='y', linestyle='--')

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#2ecc71', edgecolor='black', label='In Final Selection'),
                   Patch(facecolor='#95a5a6', edgecolor='black', label='Not in Final Selection')]
plt.legend(handles=legend_elements, loc='upper left', fontsize=11, framealpha=0.9)
plt.tight_layout(pad=2.0)
plt.show()

# Print summary
print("\n" + "="*70)
print("GENETIC ALGORITHM FEATURE SELECTION SUMMARY")
print("="*70)
print(f"Best F1 Score: {max(best_acc_i):.4f} (achieved in Generation {np.argmax(best_acc_i) + 1})")
print(f"Number of Selected Features: {int(sum(best_features))} out of {len(predictor_names)}")
print(f"\nSelected Features:")
for i, feature_name in enumerate(best_features_names):
    feature_idx = list(predictor_names).index(feature_name)
    last_gen = int(last_iteration_selected[feature_idx])
    print(f"  {i+1}. {feature_name} (last selected in generation {last_gen})")
print("="*70)