# Predict2Win: Next-Event Prediction in Football Matches Using Deep Learning

**Felix Hofer, Antreas Vasileiou, Julian Wuth**

Project for the Deep Learning course of the Behavioural Data Science Master at the University of Amsterdam (2025).

Given the last 30 events of a football match (pass, duel, shot, ...), which event comes next? This project treats match events like words in a sentence and compares a **transformer** and a **bidirectional LSTM** on that task, against a single-layer network and a majority-class baseline.

Everything lives in one notebook: [`DLiP_DescentIntoMadness_project.ipynb`](DLiP_DescentIntoMadness_project.ipynb).

## Main results

All models were trained on the same split and evaluated on the same held-out test matches, using the checkpoint with the lowest validation loss.

| Model | Test accuracy | Test loss |
|---|---|---|
| Chance (14 classes) | 0.071 | – |
| Majority class (always `PASS`) | 0.547 | – |
| Single-layer network | 0.655 | 1.125 |
| Transformer | 0.697 | 0.924 |
| **LSTM** | **0.699** | **0.920** |
| Transformer, class-weighted loss | 0.343 | 1.730 |

<img src="figures/test_accuracy.png" alt="Test set accuracy per model" width="420">

- **Both deep models beat the baselines.** The transformer and LSTM reach about 70% accuracy, 15 percentage points above always predicting `PASS` and 4 points above the single-layer network.
- **Transformer and LSTM are practically tied.** The 0.2-point difference comes from a single training run each.
- **The models lean heavily on the majority class.** The row-normalised confusion matrices (true next event in rows, prediction in columns) show `PASS` predicted for most true events. Only a few classes, such as `CLEARANCE`, `DUEL`, `BALL_OUT` and `GOALKEEPER`, are regularly predicted as themselves.

| Single layer | Transformer | LSTM |
|---|---|---|
| ![Confusion matrix, single layer](figures/confusion_single_layer.png) | ![Confusion matrix, transformer](figures/confusion_transformer.png) | ![Confusion matrix, LSTM](figures/confusion_lstm.png) |

- **A class-weighted loss trades accuracy for rare-event recall.** Retraining the transformer with inverse-frequency class weights puts most of the probability mass on the diagonal: rare events such as `CARD`, `GOALKEEPER` and `FOUL_COMMITTED` are now mostly recognised. Overall accuracy drops to 34%, because the model almost stops predicting `PASS`, which makes up 55% of the test labels.

<img src="figures/confusion_transformer_weighted.png" alt="Confusion matrix, transformer with weighted loss" width="460">

## Data

The data are the open Wyscout event data of [Pappalardo et al. (2019)](https://doi.org/10.1038/s41597-019-0247-7), loaded and normalised with [kloppy](https://kloppy.pysport.org/): 1,941 matches from the top five European leagues, the 2018 FIFA World Cup and the UEFA European Championship.

| | |
|---|---|
| Rows (events incl. match boundary tokens) | 3,279,178 |
| Matches | 1,941 |
| Teams / players | 143 / 3,030 |
| Event classes | 15 |

Event classes: `<BOM>` and `<EOM>` (beginning and end of match tokens), `BALL_OUT`, `CARD`, `CLEARANCE`, `DUEL`, `FOUL_COMMITTED`, `GENERIC`, `GOAL`, `GOALKEEPER`, `INTERCEPTION`, `MISCONTROL`, `PASS`, `RECOVERY`, `SHOT`. Shots that result in a goal are relabelled as `GOAL`.

Each event is described by nine features:

- **Categorical:** event type, team ID, player ID
- **Continuous:** x and y pitch coordinates, change in x and y since the previous event, seconds since kick-off, seconds since the previous event (all standardised with training-set statistics)

The models see a sliding window of 30 consecutive events and predict the event that follows. Windows never cross match boundaries. The split is by whole match: 67.5% training, 22.5% validation, 10% test.

## Models

| Model | Architecture |
|---|---|
| Single layer | One linear layer on the flattened window (one-hot categorical features plus continuous features), 10% input dropout |
| Transformer | Event (8-d), team (16-d) and player (32-d) embeddings concatenated with the continuous features, projected to 64 dimensions, plus learned positional embeddings. One encoder block (4 heads, feed-forward dimension 128, 10% dropout). The last position feeds a two-layer classification head. |
| LSTM | Same embeddings, input projection and classification head as the transformer, with a one-layer bidirectional LSTM (hidden size 64) in place of the encoder block |

Training uses cross-entropy loss, AdamW (learning rate 1e-3), batch size 128, mixed precision, and `ReduceLROnPlateau` (factor 0.1, patience 2). Training stops once the learning rate falls below 1e-7, which happened after 20 epochs for the transformer and 21 for the LSTM (about 3 minutes per epoch on a GPU). The single-layer model was trained for 5 epochs and overfitted after the first.

## Running the notebook

The notebook is self-contained and was last run on a Kaggle GPU. Its first cells install the dependencies and download the preprocessed data from GitHub, so opening it in Kaggle or Colab and running the cells in order is enough.

To run it locally:

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook DLiP_DescentIntoMadness_project.ipynb
```

Notes:

- Set `project_path` near the top of the notebook to choose where data is saved (default: the current working directory).
- Building the dataset from the raw Wyscout files with kloppy takes about 14 minutes. To skip this, run the `download_zip` cell and continue from section 2.1, which loads the prepared `wyscout_data.zip` from this repository.
- Hyperparameters are set globally in section 2.2.
- Checkpoints and training histories are written to `checkpoints/` and `histories/` after every epoch, and training can be resumed from a checkpoint.

## Repository contents

| Path | Description |
|---|---|
| `DLiP_DescentIntoMadness_project.ipynb` | The full project: preprocessing, models, training, results and discussion, including outputs |
| `wyscout_data.zip` | Preprocessed Wyscout events: a pickled dictionary of match ID to event DataFrame |
| `requirements.txt` | Python dependencies |
| `figures/` | Result plots exported from the notebook outputs |

## Limitations and next steps

- The models mostly learn the majority class; fewer, coarser event classes or more data may help.
- Richer inputs, such as the positions of all players, could carry more signal than event data alone.
- Ideas for follow-up work: pre-train on the full event vocabulary and fine-tune on collapsed classes with a weighted loss, or generate whole match continuations by predicting events autoregressively until `<EOM>`.

## References

- Pappalardo, L., Cintia, P., Rossi, A., Massucco, E., Ferragina, P., Pedreschi, D., & Giannotti, F. (2019). A public data set of spatio-temporal match events in soccer competitions. *Scientific Data, 6*(1), 236. https://doi.org/10.1038/s41597-019-0247-7
- Simpson, I., Beal, R. J., Locke, D., & Norman, T. J. (2022). Seq2Event: Learning the language of soccer using transformer-based match event prediction. *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, 3898–3908. https://doi.org/10.1145/3534678.3539138
- Vaswani, A., et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems, 30*.

The approach was inspired by Simpson et al. (2022); see the notebook for the full reference list and the disclaimer on AI assistance.
