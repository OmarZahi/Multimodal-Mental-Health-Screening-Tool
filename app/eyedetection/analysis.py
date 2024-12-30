import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Data for Louise
model = np.array([60, 70, 40, 40, 0, 30, 0, 20, 50, 0, 0, 0, 50, 0, 0, 0, 0, 0, 0])
actual = np.array([60, 70, 0, 50, 0, 50, 0, 40, 30, 0, 0, 0, 50, 0, 0, 0, 0, 0, 0])

plt.figure(figsize=(8, 8))
sns.scatterplot(x=actual, y=model, s=100, color='blue', edgecolor='k')
plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--', label='Line of Equality')
plt.xlabel('Actual Values')
plt.ylabel('Model Predictions')
plt.title('Louise: Model Predictions vs Actual Values')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
