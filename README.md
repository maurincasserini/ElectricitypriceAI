# Swiss Electricity Price Prediction using Machine Learning

*A machine learning project exploring the prediction of Swiss electricity prices on an hourly basis for the following day.*

## 1. Overview

The objective of this project was to investigate whether a Multilayer Perceptron (MLP) could predict Swiss electricity prices for the following 24 hours using historical prices and additional energy and weather data.

We experimented with 15 different input configurations, varying the available data to investigate which factors contributed to more accurate predictions.

The project did not achieve sufficient accuracy for reliable real-time predictions. However, the experiments demonstrated that statistical learning could identify useful relationships in the data and significantly outperform our baseline.

## 2. Motivation & Learning Objectives

The motivation behind this project was to find out whether I could use relatively simple data and statistical learning to predict a real-world market.

Rather than solving a standardized problem with predefined datasets and instructions, I wanted to experience the process of developing a machine learning solution from scratch.

My main objectives were:

- Learning how to find and collect relevant data from different sources.
- Understanding how to work with incomplete, inconsistent and imperfect real-world datasets.
- Developing hypotheses about which variables influence electricity prices.
- Testing these hypotheses through different model configurations.
- Learning how to iteratively improve, train and evaluate machine learning models.

## 3. Theoretical Background

The price at which electricity is traded in Switzerland depends on a large number of factors, including:

- Natural gas prices.
- The availability of French nuclear power plants.
- Hydroelectric reservoir levels in Switzerland.
- Weather conditions affecting renewable energy production (like Windpower in northern Germany) and energy usage.
- In general: electricity production and consumption in Switzerland and neighbouring countries.

The underlying factors are numerous but not unlimited. The goal was to identify and collect the most relevant available data and use supervised regression with a Multilayer Perceptron (MLP) to produce useful predictions.

Ultimately, we were unable to achieve the prediction accuracy necessary for practical real-time use.

## 4. Data & Input Variables

The dataset combines historical electricity prices with several additional data sources.

The following categories of data were collected and processed:

- **Historical electricity prices:** Hourly Swiss wholesale electricity prices, including prices from the previous day and the corresponding weekday of the previous week.
- **Calendar data:** Weekday indicators and seasonal information represented by sine and cosine functions.
- **Energy production and consumption:** Swiss electricity generation from wind and photovoltaic energy, total generation, net generation, imports, exports, pumped-storage consumption, electricity consumption and related statistics.
- **Previous-year energy data:** Corresponding energy statistics from the previous year, including differences compared to the current year.
- **Gas prices:** European natural gas prices in EUR.
- **Reservoir levels:** Swiss hydroelectric reservoir storage levels.
- **Temperature:** Average daily temperatures in Switzerland, Germany, France and Italy.
- **Snow and precipitation:** Snow depth, changes in snow depth, daily precipitation and historical precipitation averages.
- **Weather data:** Solar radiation and wind speed at different times of the day in Switzerland, Germany, France and Italy.

### Data Sources

| Dataset | Source |
|---|---|
| Swiss electricity balance | [Swiss Federal Office of Energy (BFE)](https://www.bfe-ogd.ch/ogd35/ogd35_schweizerische_elektrizitaetsbilanz_monatswerte.csv) |
| European gas prices | [FRED – European Union Natural Gas Price](https://fred.stlouisfed.org/series/PNGASEUUSDM) |
| Historical electricity prices | [Ember – European Wholesale Electricity Price Data](https://files.ember-energy.org/public-downloads/price/outputs/european_wholesale_electricity_price_data_hourly.zip) |
| Swiss reservoir levels | [Swiss Federal Office of Energy (BFE)](https://www.uvek-gis.admin.ch/BFE/ogd/17/ogd17_fuellungsgrad_speicherseen.csv) |
| Weather data | [Open-Meteo](https://open-meteo.com/) |

## 5. Model Variations & Experiments

We tested 15 different input configurations to investigate the influence of additional data on prediction accuracy.

| Model | Input variables |
|---|---|
| 1 | Historical prices + reservoirs |
| 2 | Historical prices + gas prices |
| 3 | Historical prices + gas prices + reservoirs |
| 4 | Historical prices + current energy data + reservoirs |
| 5 | Historical prices + Swiss weather data |
| 6 | Historical prices + German weather data |
| 7 | Historical prices + French weather data |
| 8 | Historical prices + Italian weather data |
| 9 | Historical prices + weather data from CH, DE, FR and IT |
| 10 | Historical prices + weather data from all four countries + reservoirs |
| 11 | Historical prices + temperature + snow + precipitation |
| 12 | Historical prices + temperature + snow + precipitation + reservoirs |
| 13 | Historical prices + current energy data + gas prices + reservoirs |
| 14 | Historical prices + current energy data + previous-year energy data + previous-year differences + gas prices + reservoirs |
| 15 | Historical prices + calendar + all available energy, gas, weather and reservoir data |

### Model Architecture

All 15 model configurations were initially tested using the same basic architecture to make their results comparable.

The final architecture used:

- One hidden layer
- 64 neurons in the hidden layer
- 24 output neurons (one for each hour of the following day)

We also experimented with larger networks and multiple hidden layers. However, these configurations generally produced worse results. Therefore, we retained the simpler architecture.

### Training

The models were trained using different numbers of iterations over the training dataset, depending on the experiment.

The number of training iterations was also varied when evaluating the final model configurations.

## 6. Results

### Best Performing Configuration

The best results were achieved by combining two different models depending on the prediction hour:

- **Model 14:** Used for predictions from 16:00 to 06:00, trained with 20 iterations over the training data.
- **Model 15:** Used for the remaining hours, trained with one iteration over the training data.

This combination achieved an average Mean Absolute Error (MAE) of **35.63**.

### Best Individual Model

The best-performing individual model was Model 4:

- Historical electricity prices
- Current energy data
- Reservoir levels
- 10 training iterations

It achieved an average MAE of **46.52**.

### Interpretation of Results

The experiments showed that additional input data can improve prediction accuracy compared to using historical prices alone.

However, this improvement was not consistent across all configurations. In most configurations, adding more input variables did not improve the results and most of the time reduced prediction accuracy. 

The best results were achieved through a combination of different input configurations for different prediction hours rather than relying on a single model for the entire day.

The models performed considerably better than the baseline used for comparison. Nevertheless, the remaining prediction errors were too large for reliable real-time predictions.

### Practical Use

The models are not intended for real-time electricity price predictions due to their limited accuracy.

However, the collected and processed data may still be interesting for other users and further research. The repository allows users to work with the available dataset, investigate the different input variables and train the models independently.

The origin of the data is documented in the Data Sources section.

In particular:
- Model 4 can be run using only the historic electricity price data and the python script for calender data.
- The models can also be trained using the complete available dataset instead of the restricted training and testing periods used in the experiments.

## 7. Limitations & Future Improvements

Several limitations remain:

- **Prediction accuracy:** The achieved MAE is not sufficiently low for reliable real-time electricity price predictions.
- **Input data:** Additional data did not consistently improve the predictions. Better-quality or more relevant data could potentially lead to better results.
- **Test data**: The test data started right after the training data. A gap might have worsened performance.
- **Model architecture:** The project exclusively focused on MLPs. Other machine learning approaches would most likely be more suitable for this type of time-series prediction.
- **Training:** Different training configurations and architectures were explored, but the optimal setup has not necessarily been found.

Potential future improvements include:

1. Investigating alternative model architectures instead of exclusively using MLPs.
2. Finding additional and potentially more relevant data sources.
3. Exploring different approaches to time-series forecasting.
4. Further investigating which input variables actually contribute to prediction accuracy.
5. Use the later training data disproportionately to give renewables a stronger presence in the model.

## 8. Technologies & Tools

- Python
- PyTorch
- Pandas
- NumPy
- Matplotlib

## 9. Project Structure

```text
StrompreisAI/
|
+--- Data/
|    |
|    +--- Raw_Preprossesed_and_Origin_Data.zip
|    |
|    +--- Finished Input and expected Output/
|    |    |   expected_output.csv
|    |    |   InputStrompreisAI.csv
|    |    |   MergingInput.py
|    |
|    +--- MAE of Models over Trainingfrequency/
|         |   model_messwerte.csv
|         |
|         +--- Important 3 plotted/
|              |   MAE_Model_14.png
|              |   MAE_Model_15.png
|              |   MAE_Model_4.png
|
+--- PTH Models/
|    |   ElectricityAI_0_Model_15.pth
|    |   ElectricityAI_10_Model_4.pth
|    |   ElectricityAI_20_Model_14.pth
|
+--- ElectricityAI.py
```

### Main Files

- **ElectricityAI.py:** Main script for training and running the electricity price prediction models.
- **Data/:** Contains the raw data, processed datasets, expected outputs and experiment results.
- **PTH Models/:** Contains the saved PyTorch model weights for the three selected models.
- **model_messwerte.csv:** Contains the recorded MAE measurements from the different model experiments.
- **Important 3 plotted/:** Contains visualizations of the three selected models.

## 10. Key Learnings

The project provided practical experience in several areas of machine learning and data science.

The most important things I learned were:

- **Data collection:** Finding relevant datasets from different sources and understanding how to work with real-world data.
- **Data processing:** Cleaning, combining and transforming datasets into different formats suitable for machine learning.
- **Model development:** Building and training neural networks with PyTorch.
- **Experimentation:** Quickly creating, training and evaluating models with different input configurations and sizes.
- **Evaluation:** Comparing model performance and investigating which changes actually improve prediction accuracy.

## 11. References

All external datasets and their original sources are listed in Section 4.

## Autoren
Dieses Projekt wurde gemeinsam entwickelt von:
- **Maurin Casserini** – [@maurincasserini](https://github.com/maurincasserini)
- **Tobias Jenni** – [@tobiasjenni13-star](https://github.com/tobiasjenni13-star)
