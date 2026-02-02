import pandas as pd
import csv
# Load the dataset
data = pd.read_csv('data.csv').values

# Initialize the specific hypothesis 's' with the first example (excluding the target)
s = data[0][:-1].copy()
# Initialize the general hypothesis 'g' with '?' placeholders
g = [["?"] * len(s) for _ in range(len(s))]

# Process each row in the dataset
for row in data:
    if row[-1] == "yes":
        # If the target is 'yes', update 's' to only keep matching attributes
        s = ['?' if s[j] != row[j] else s[j] for j in range(len(s))]
    else:
        # If the target is not 'yes', update general hypotheses 'g'
        for j in range(len(s)):
            if s[j] != row[j]:
                g[j][j] = s[j]  # Keep the specific attribute

# Filter general hypotheses to include only those containing '?'
g = [hyp for hyp in g if '?' in hyp][:2]

# Output the results
print("\nFinal Specific Hypothesis (s):", s)
print("\nFinal General Hypotheses (g):", g)
