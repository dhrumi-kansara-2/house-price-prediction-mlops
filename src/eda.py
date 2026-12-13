import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing

data=fetch_california_housing(as_frame=True)
df=data.frame

#checking the distribution of each column
df.hist(bins=50, figsize=(14,10))
plt.tight_layout()
plt.savefig("data/histograms.png")
print("Saved histograms")

#capped prices
print("Rows with capped price", (df["MedHouseVal"]>=5.0).sum())