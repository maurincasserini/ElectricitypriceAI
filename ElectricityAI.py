import pandas as pd
import torch, torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import sys

dataset = pd.read_csv("C:/Users/mauri/OneDrive/Dokumente/Python/MLRL/StrompreisAI/InputStrompreisAI.csv", index_col=0)


# 1. Kalenderdaten
calendar = [
    "mon", "tue", "wed", "thu", "fri", "sat", "sun",
    "season_sin", "season_cos"
]

# 2. Aktuelle Energieproduktion und Stromflüsse
energy_current = [
    "Erzeugung_Windkraft_GWh",
    "Erzeugung_Photovoltaik_GWh",
    "Landeserzeugung_GWh",
    "Verbrauch_Speicherpumpen_GWh",
    "Erzeugung_netto_GWh",
    "Einfuhr_GWh",
    "Ausfuhr_GWh",
    "Landesverbrauch_GWh",
    "Verluste_GWh",
    "Endverbrauch_GWh"
]

# 3. Energieproduktion und Stromflüsse des Vorjahres
energy_previousyear = [
    "Erzeugung_Windkraft_GWh_previousyear",
    "Erzeugung_Photovoltaik_GWh_previousyear",
    "Landeserzeugung_GWh_previousyear",
    "Verbrauch_Speicherpumpen_GWh_previousyear",
    "Erzeugung_netto_GWh_previousyear",
    "Einfuhr_GWh_previousyear",
    "Ausfuhr_GWh_previousyear",
    "Landesverbrauch_GWh_previousyear",
    "Verluste_GWh_previousyear",
    "Endverbrauch_GWh_previousyear"
]

# 4. Veränderungen gegenüber dem Vorjahr
energy_previousyear_delta = [
    "Erzeugung_Windkraft_GWh_previousyear_delta",
    "Erzeugung_Photovoltaik_GWh_previousyear_delta",
    "Landeserzeugung_GWh_previousyear_delta",
    "Verbrauch_Speicherpumpen_GWh_previousyear_delta",
    "Erzeugung_netto_GWh_previousyear_delta",
    "Einfuhr_GWh_previousyear_delta",
    "Ausfuhr_GWh_previousyear_delta",
    "Landesverbrauch_GWh_previousyear_delta",
    "Verluste_GWh_previousyear_delta",
    "Endverbrauch_GWh_previousyear_delta"
]

# 5. Gaspreise
gas = [
    "Gasprices_Euro"
]

# 6. Historische Strompreise (48 Stunden)
historical_prices = [str(i) for i in range(48)]

# 7. Durchschnittstemperaturen
temperature = [
    "temperature_2m_mean_CH",
    "temperature_2m_mean_CH_CH",
    "temperature_2m_mean_DE",
    "temperature_2m_mean_CH_DE",
    "temperature_2m_mean_FR",
    "temperature_2m_mean_CH_FR",
    "temperature_2m_mean_IT",
    "temperature_2m_mean_CH_IT"
]

# 8. Schnee
snow = [
    "snow_depth_CH",
    "snow_depth_CH_change_from_previous_week"
]

# 9. Niederschlag
precipitation = [
    "precipitation_sum_CH",
    *[f"precipitation_sum_CH_previousday_{i}" for i in range(1, 7)],
    "precipitation_sum_CH_15day_average",
    "precipitation_sum_CH_30day_average"
]

# 10. Wetterprognose Schweiz
weather_CH = [
    f"{feature}_CH_{hour}"
    for hour in [0, 3, 6, 9, 12, 15, 18, 21]
    for feature in ["shortwave_radiation", "wind_speed_100m"]
]

# 11. Wetterprognose Deutschland
weather_DE = [
    f"{feature}_DE_{hour}"
    for hour in [0, 3, 6, 9, 12, 15, 18, 21]
    for feature in ["shortwave_radiation", "wind_speed_100m"]
]

# 12. Wetterprognose Frankreich
weather_FR = [
    f"{feature}_FR_{hour}"
    for hour in [0, 3, 6, 9, 12, 15, 18, 21]
    for feature in ["shortwave_radiation", "wind_speed_100m"]
]

# 13. Wetterprognose Italien
weather_IT = [
    f"{feature}_IT_{hour}"
    for hour in [0, 3, 6, 9, 12, 15, 18, 21]
    for feature in ["shortwave_radiation", "wind_speed_100m"]
]

# 14. Schweizer Stauseen
reservoirs = [
    "TotalCH_max_speicherinhalt_gwh"
]

# Kombinationen für Experimente


model_1 = dataset[historical_prices + reservoirs]

model_2 = dataset[historical_prices + gas]

model_3 = dataset[historical_prices + gas + reservoirs]

model_4 = dataset[historical_prices + energy_current + reservoirs]

model_5 = dataset[historical_prices + weather_CH]

model_6 = dataset[historical_prices + weather_DE]

model_7 = dataset[historical_prices + weather_FR]

model_8 = dataset[historical_prices + weather_IT]

model_9 = dataset[historical_prices + weather_CH + weather_DE + weather_FR + weather_IT]

model_10 = dataset[historical_prices + weather_CH + weather_DE + weather_FR + weather_IT + reservoirs]

model_11 = dataset[historical_prices + temperature + snow + precipitation]

model_12 = dataset[historical_prices + temperature + snow + precipitation + reservoirs]

model_13 = dataset[historical_prices + energy_current + gas + reservoirs]

model_14 = dataset[historical_prices + energy_current + energy_previousyear + energy_previousyear_delta + gas + reservoirs]

model_15 = dataset[historical_prices + calendar + energy_current + energy_previousyear + energy_previousyear_delta + gas + temperature + snow + precipitation + weather_CH + weather_DE + weather_FR + weather_IT + reservoirs]

models = [
    model_1,
    model_2,
    model_3,
    model_4,
    model_5,
    model_6,
    model_7,
    model_8,
    model_9,
    model_10,
    model_11,
    model_12,
    model_13,
    model_14,
    model_15
]

expected_output = pd.read_csv("C:/Users/mauri/OneDrive/Dokumente/Python/MLRL/StrompreisAI/expected_output.csv", index_col=0)


epoch_list = [0, 10, 20, 30, 50, 100, 200, 500]
for index_model, model in enumerate(models):
    input = dataset[-180:]
    test_df = dataset[:-180]

    class Agent(nn.Module):
        def __init__(self, input_size=len(input.columns), hidden_size=64, #hidden_size2=32,
                     output_size=len(expected_output.columns)):
            super(Agent, self).__init__()

            self.layer1 = nn.Linear(input_size, hidden_size)
            #self.layer3 = nn.Linear(hidden_size, hidden_size2)
            self.layer2 = nn.Linear(hidden_size, output_size)

            self.relu = nn.ReLU()

        def forward(self, x):
            x = self.relu(self.layer1(x))
            #x = self.relu(self.layer3(x))
            x = self.layer2(x)
            return x

    Model = Agent()
    meansquared = nn.MSELoss()

    optimizer = optim.Adam(Model.parameters())
    plotting_df = pd.DataFrame(columns=range(24))
    for epoch in range(101):
        for row in input.itertuples():
            index = row[0]
            optimizer.zero_grad()  # 1. Reset
            output = Model(torch.tensor(row[1:], dtype=torch.float32))
            expected_output_now = torch.tensor(expected_output.loc[index], dtype=torch.float32)
            loss = meansquared(output, expected_output_now)
            loss.backward()  # 2. Berechne Gradienten
            optimizer.step()  # 3. Update Gewichte


        if epoch in epoch_list:
            Model.eval()
            with torch.no_grad():
                pred = Model(torch.tensor(test_df.values, dtype=torch.float32)) * 86.11 + 88.9

            true = torch.tensor(expected_output.loc[test_df.index].values, dtype=torch.float32) * 86.11 + 88.9
            train_true = torch.tensor(expected_output.loc[input.index].values, dtype=torch.float32) * 86.11 + 88.9

            if epoch == 0:
                # Baseline: einfach den Stundendurchschnitt aus dem Training raten
                mae_base = (train_true.mean(dim=0) - true).abs().mean(dim=0)
                plotting_df.loc["Baseline"] = mae_base

            err = pred - true
            mae = err.abs().mean(dim=0)
            plotting_df.loc[epoch] = mae.numpy()

            torch.save(Model.state_dict(), f'ElectricityAI_{epoch}_Model_{index_model+1}.pth')
            Model.train()
            plotting_df.T.plot()
            if epoch == 100:
                with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", None):
                    print(plotting_df)
                plt.savefig(f"MAE_Model_{index_model+1}.png", dpi=300, bbox_inches="tight")