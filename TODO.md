- [x] Update fake.py: change model_path to 'fine_tuned_model' without './'
- [x] Add suspicious phrases for immortality claims in fake.py
- [x] Run fine_tune_bert.py to train and save the model
- [x] Test the fake news detection with the example (added LIAR dataset evaluation to fake.py)

## Explanation of fine_tune_bert.py in Simple Terms

This script fine-tunes a pre-trained BERT model for fake news detection using the LIAR dataset. Here's a breakdown:

1. **Loading the Dataset**: It loads the LIAR dataset from CSV files (train.tsv, test.tsv, valid.tsv) with specific column names. The dataset contains statements labeled as true or false.

2. **Label Mapping**: Converts text labels (like 'pants-fire', 'false') to integers (0-5) for the model.

3. **Model and Tokenizer**: Uses a pre-trained BERT model ('pranavn10/fake-news-detection-english-tiny-bert') and its tokenizer to process text.

4. **Tokenization**: Converts statements into tokens that the model can understand, padding/truncating to 512 tokens.

5. **Training Setup**: Defines training arguments like epochs, batch size, and output directory.

6. **Trainer**: Uses Hugging Face's Trainer to train the model on the train set and evaluate on validation.

7. **Training and Saving**: Trains the model, then saves it to './fine_tuned_model' for later use.

The script essentially teaches the model to classify news statements as fake or real based on the dataset.
