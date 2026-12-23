import pandas as pd
df=pd.read_csv("ai_models.csv")
print(df.head(5))
print(df.shape)
print(df.columns)
print(df.describe())
print(df.isna().sum())

avg = df["Accuracy"].mean()
df["Accuracy"] = df["Accuracy"].fillna(avg)
print(df.duplicated().sum())
df = df.drop_duplicates()

print(df[["Model", "Accuracy"]])
high_accuracy = df[df["Accuracy"] > 90]
print(high_accuracy)
print(df[df["Company"] == "Google"])
print(df[(df["Accuracy"] > 90) &
   (df["Latency"] < 130)])
df = df.sort_values("Accuracy", ascending=False)
print(df)

df["Speed"] = 1000 / df["Latency"]

df = df.rename(columns={ "Cost" : "Price"})

g = df.groupby("Company")
print(g["Accuracy"].mean())
print(g["Latency"].min())
print(g["Model"].count())


companies = pd.DataFrame({
    "Company": ["Google", "OpenAI", "Meta"],
    "Country": ["USA", "USA", "USA"]
})
result = pd.merge(df, companies,
    on="Company", how="left")

result.to_csv("ai_models_cleaned.csv", index=False)

