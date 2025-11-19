import pandas as pd
import numpy as np
from preprocess import preprocess_nlp
df = pd.read_csv(r'igdd_mutation_dna_sample_1000.csv')

print(df.head())

# shape of dataframe
print(df.shape)

# number of rows and columns
print(df.size)

# column names
print(df.columns)

# data types of columns
print(df.dtypes)

# summary of dataframe
print(df.describe())

# summary of dataframe including non-numeric columns
print(df.info())

# is null value
print(df.isnull().sum())


preprocess_nlp(r'igdd_mutation_dna_sample_1000.csv')
