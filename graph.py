import json
import matplotlib.pyplot as plt

# Load symptom_scores from the JSON file
with open('symptom_scores.json', 'r') as f:
    symptom_scores = json.load(f)

# Extract symptoms and their corresponding scores
symptoms = list(symptom_scores.keys())
scores = list(symptom_scores.values())

# Create a figure and axis object
plt.figure(figsize=(12, 6))

# Generate a list of colors for the bars
colors = plt.cm.tab20.colors  # Using a colormap with enough colors

# Plot the bar graph
bars = plt.bar(symptoms, scores, color=colors[:len(symptoms)])

# Rotate the x-axis labels for better readability
plt.xticks(rotation=90)

# Add labels and title
plt.xlabel('Symptoms')
plt.ylabel('T-Scores')
plt.title('Internalizing')

# Add grid lines for better readability
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Adjust layout to prevent clipping of tick labels
plt.tight_layout()

# Display the graph
plt.show()
