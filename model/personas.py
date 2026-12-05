import pandas as pd

# persona parameter table
personas = pd.DataFrame([
    [1, "4A", 0.65, 1, 1, 0, 1, 0],
    [2, "4A", 0.65, 1, 1, 0, 1, 1],
    [3, "4B", 0.65, 1, 1, 0, 1, 0],
    [4, "4B", 0.65, 1, 1, 0, 1, 1],
    [5, "4C", 0.65, 1, 1, 0, 1, 0],
    [6, "4C", 0.65, 1, 1, 0, 1, 1]
], columns=[
    "persona", "hair_type", "humidity",
    "M", "P", "D", "B", "Y"
])