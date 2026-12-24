import pandas as pd

fake = pd.read_csv("Datasets/Fake.csv")
true = pd.read_csv("Datasets/True.csv")

fake = fake[['text']].head(200)
true = true[['text']].head(200)

fake.to_csv("Datasets/Fake.csv", index=False)
true.to_csv("Datasets/True.csv", index=False)

print("Dataset reduced successfully.")