# Transformer Chatbot

A conversational chatbot built around a **Transformer encoder-decoder
implemented from scratch** in TensorFlow/Keras — custom multi-head attention,
positional encoding, and masking, no pre-built `transformers` library.

## What's in this repo

- **`chatbot.ipynb`** — the actual transformer implementation: data
  preprocessing, custom `PositionalEncoding`, `MultiHeadAttentionLayer`,
  `EncoderLayer`/`DecoderLayer`, padding/look-ahead masks, training loop, and
  an inference function (`decode_sequence`) that generates replies token by
  token from the trained model.
- **`model/transformer_model/transformer_weights.h5`** — saved weights from
  training the transformer on the dialogue dataset.
- **`Datasets/`** — the training data:
  - `dialogs.txt` — raw conversational exchanges
  - `input_texts.txt` / `label_texts.txt` — the same dialogues, preprocessed
    and wrapped with `[sos]`/`[eos]` tokens for the transformer
- **`main.py`** — a `response()` helper that calls the Gemini API. The
  notebook's `chat()` function uses this for the live chat loop, separately
  from the from-scratch transformer above.

## Why two response paths?

The core of this project — and the part worth looking at — is the transformer
built from scratch in the notebook (`decode_sequence`, using the trained
weights in `model/`). `main.py` is a lightweight Gemini-API-based fallback
used for the interactive `chat()` loop at the end of the notebook, since the
from-scratch model was trained on a fairly small dataset. Swap `chat_response()`
in for `response()` in the `chat()` function to talk to the transformer
directly instead.

## Running it

**Notebook (recommended — this is where the transformer lives):**
```bash
pip install -r requirements.txt
jupyter notebook chatbot.ipynb
```
Run the cells in order to load the dataset, build the model, and load the
trained weights, then use `decode_sequence(...)` to generate a reply, or run
the `chat()` cell for an interactive loop.

**Gemini-based chat only:**
```bash
pip install -r requirements.txt
cp .env.example .env   # add your own Gemini API key
export GEMINI_API_KEY=your_key_here
python -c "from main import response; print(response('hi, how are you?'))"
```
Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey).

## Tech stack

- TensorFlow / Keras (custom Transformer architecture)
- NumPy, Pandas
- Google Gemini API (`gemini-1.5-flash`) for the fallback chat loop

## Dataset

Beginner-friendly conversational dataset formatted for transformer training:
sequential dialogue pairs, pre-tokenized with `[sos]`/`[eos]` markers so they
plug directly into encoder/decoder input pipelines.

## Notes

- `transformer_weights.h5` is a trained checkpoint, included so you can run
  inference without retraining.
- No API keys are stored in this repo — set `GEMINI_API_KEY` as an
  environment variable before using the Gemini-based path.

## License

MIT
