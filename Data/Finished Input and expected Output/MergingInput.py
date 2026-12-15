import pandas as pd


df_1 = pd.read_csv("C:/Users/mauri/OneDrive/Dokumente/Python/MLRL/StrompreisAI/calendar_data.csv")
df_1.index = pd.to_datetime(df_1["Unnamed: 0"])
del df_1["Unnamed: 0"]
df_2 = pd.read_csv("C:/Users/mauri/OneDrive/Dokumente/Python/MLRL/StrompreisAI/Elektirzitätsbilanz.csv")
df_2.index = pd.to_datetime(df_2["Unnamed: 0"])
del df_2["Unnamed: 0"]
df_3 = pd.read_csv("C:/Users/mauri/OneDrive/Dokumente/Python/MLRL/StrompreisAI/expected_output.csv")
df_3.index = pd.to_datetime(df_3["Date"])
del df_3["Date"]
df_4 = pd.read_csv("C:/Users/mauri/OneDrive/Dokumente/Python/MLRL/StrompreisAI/Gasprices_Euro_Normalisiert.csv")
df_4.index = pd.to_datetime(df_4["date"])
del df_4["date"]
df_5 = pd.read_csv("C:/Users/mauri/OneDrive/Dokumente/Python/MLRL/StrompreisAI/input_price.csv")
df_5.index = pd.to_datetime(df_5["Date"])
del df_5["Date"]
df_6 = pd.read_csv("C:/Users/mauri/OneDrive/Dokumente/Python/MLRL/StrompreisAI/Input_Weatherdata.csv")
df_6.index = pd.to_datetime(df_6["date"])
df_6.index = pd.to_datetime(df_6.index).tz_localize(None)
del df_6["date"]
df_7 = pd.read_csv("C:/Users/mauri/OneDrive/Dokumente/Python/MLRL/StrompreisAI/Normalized Data Stausee.csv")
df_7.index = pd.to_datetime(df_7["Datum"])
del df_7["Datum"]

expected_output = df_3
liste = [df_1,df_2,df_4,df_5,df_6,df_7]

length_input = 0
for df in liste:
    print(df.shape, type(df.index), df.index[0], df.index[-1])
    length_input += len(df.columns)
print(length_input)

# Start 8.1.2015 Finish 19.11.2026

input = pd.concat(liste, axis=1, join='inner')

with pd.option_context(
    'display.max_columns', None,
    'display.width', None
):
    print(input.shape, input.head)

input.to_csv("C:/Users/mauri/OneDrive/Dokumente/Python/MLRL/StrompreisAI/InputStrompreisAI.csv")