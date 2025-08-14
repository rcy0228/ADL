# Readme: LSTM vs DistilBERT for Sentiment on Yelp Reviews

### 📌 Project Overview
This project compares two deep learning models — LSTM with GloVe embeddings and DistilBERT — for sentiment classification on Yelp reviews. The goal is to classify reviews into three categories: positive, neutral, 
and negative, and analyze model performance across different review types.


### 🧰 Dependencies
Install the following Python packages before running the code:

  ```
   pip install tensorflow transformers datasets evaluate lime shap seaborn matplotlib scikit-learn pandas numpy wget
  ```

If using GPU acceleration:

```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 📁 File Structure
- `Final_adl.pdf`: Main training and evaluation code for both models
- `Final_ADL_Further_Analysis.pdf`: Post-training analysis and visualization
- `test_predictions_with_preds.csv`: Saved predictions for both models
- `model_lstm.keras`: Saved LSTM model
- `distilbert_model/`: Saved DistilBERT model and tokenizer
- `model_comparison_summary.csv`: Final metrics comparison

### 💾 Model Saving & Loading Strategy
To reduce GPU load and avoid retraining on large datasets, both models — LSTM and DistilBERT — have been saved using Keras-compatible formats:
- LSTM model is saved as `model_lstm.keras`
- DistilBERT model is saved in the `distilbert_model/` directory using `transformers'` Keras integration
This allows you to skip training and directly load the models for evaluation and analysis:

```
# Load LSTM model
from tensorflow.keras.models import load_model
model_lstm = load_model("model_lstm.keras")

# Load DistilBERT model
from transformers import TFDistilBertForSequenceClassification, DistilBertTokenizerFast
model_bert = TFDistilBertForSequenceClassification.from_pretrained("distilbert_model")
tokenizer_bert = DistilBertTokenizerFast.from_pretrained("distilbert_model")
```

This setup is especially useful given the massive size of the Yelp dataset, which can strain GPU memory during training. 
By saving the models post-training, you can jump straight into:
- Generating predictions
- Running comparative analysis
- Visualizing attention and LIME outputs
- Evaluating performance across review types

### 🚀 How to Run the Code
1. Load and Preprocess Yelp Dataset
- Automatically downloads and maps Yelp star ratings to sentiment labels.
- Cleans text and tokenizes for both LSTM and BERT pipelines.

2. Train LSTM Model (Optional)
```
model_lstm = lstm_build(...)
model_lstm.fit(...)
model_lstm.save("model_lstm.keras")
```
- Uses GloVe embeddings.
- Saves best model using callbacks.


3. Train DistilBERT Model (Optional)

```
trainer = Trainer(...)
trainer.train()
trainer.save_model("distilbert_model")
tokenizer_bert.save_pretrained("distilbert_model")
```
- Fine-tunes Hugging Face’s DistilBERT.
- Saves model and tokenizer.

  >**Note:** 💡 You can skip Steps 2 and 3 if you're using the saved models.

4. Evaluate Models

```
model_lstm = load_model("model_lstm.keras")
probs_lstm = model_lstm.predict(X_test)

preds_bert = trainer.predict(hf_test).predictions.argmax(axis=-1)
```

- Generates classification reports and confusion matrices

5. Run Further Analysis
Open `Final_ADL_Further_Analysis.ipynb` to:
- Compare accuracy, precision, recall, F1 scores
- Visualize performance by review length
- Generate LIME explanations and attention maps
- Save final comparison to `model_comparison_summary.csv`

### 📊 Outputs
- Classification reports for both models
- Confusion matrices
- Attention heatmaps (DistilBERT)
- LIME word importance visualizations
- t-SNE plots of embeddings
- Performance breakdown by review length
- Final CSVs with predictions and metrics

### 💡 Notes:
- GPU acceleration is recommended for training DistilBERT.
- Ensure `glove.6B.100d.txt` is downloaded for LSTM embedding matrix.
- You can customize review length bins and LIME samples for deeper insights.



