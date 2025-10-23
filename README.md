# KoBERT Text Summarizer

This project is a text summarizer for Korean text, built using the KoBERT transformer model. The project has been refactored to provide a more robust and scalable structure.

## Project Structure

```
.
├── data/
│   └── korean/
│       ├── train.xlsx
│       └── valid.pkl
├── src/
│   ├── config/
│   │   ├── config.json
│   │   └── config.py
│   ├── models/
│   │   ├── data_loader.py
│   │   ├── model_builder.py
│   │   ├── neural_models.py
│   │   └── trainer.py
│   ├── pre_process/
│   │   └── data_parser.py
│   ├── utils/
│   │   └── logging_config.py
│   └── main.py
├── logging.json
├── requirements.txt
└── README.md
```

## Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd <repository-name>
   ```

2. **Install dependencies:**
   It is recommended to use a virtual environment.
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   pip install -r requirements.txt
   ```

## Usage

The main entry point for the application is `src/main.py`. You can either train the model or run summarization on new data. The mode can be configured in `src/config/config.json`.

### Configuration

All hyperparameters and settings are located in `src/config/config.json`. You can modify this file to change the behavior of the application.

- `mode`: Set to `"train"` for training or `"summarization"` for summarization.
- `dir_name`: The directory where your data is located.
- `train_file`: The name of the training data file.
- `valid_file`: The name of the validation data file.
- `chk_point`: The directory to save model checkpoints.

### Training

To train the model, set the `mode` to `"train"` in `src/config/config.json` and run:

```bash
python src/main.py
```

### Summarization

To run summarization, set the `mode` to `"summarization"` in `src/config/config.json` and run:

```bash
python src/main.py
```

The summarized text will be saved to `result.xlsx` in the data directory.
