
# Multilingual Dialogue Generator – Application Guide

## 1. Application Overview

The Multilingual Dialogue Generator is an interactive NLP application
that generates conversational responses in English and Spanish.

It uses three deep learning models:
- GRU with attention
- Custom Transformer implemented in PyTorch
- Fine-tuned multilingual T5 (mT5)

The application allows users to generate responses and compare
the outputs of different models.

## 2. Supported Languages

The application supports:
- English
- Spanish

Users should select the intended response language before
submitting their conversation.

## 3. Dialogue Generator

The Dialogue Generator provides the following features:

### Entering a message
Users can enter a question or conversation context
in the text input area.

### Selecting a language
Users can select English or Spanish.

### Selecting a model
Users can select:
- GRU
- Transformer
- mT5
- Compare all models

### Generating a response
After entering a message and selecting a model,
the user clicks Generate Response.

The application sends the input to the selected trained model
and displays its generated response.

### Comparing models
The comparison option runs the same input through
the available models and displays their responses
side by side.

## 4. Model Descriptions

### GRU with Attention
The GRU model uses an encoder-decoder architecture.
Attention allows the decoder to focus on relevant
parts of the encoded input.

### Custom Transformer
The Transformer uses encoder and decoder blocks,
multi-head attention, positional embeddings,
and feed-forward neural networks.

Its architecture is implemented from scratch in PyTorch.

### mT5
mT5 is a pretrained multilingual text-to-text Transformer.
It is fine-tuned on the English and Spanish dialogue dataset.

## 5. Evaluation

The models are evaluated using:

- BLEU: Measures similarity between generated and reference text.
- chrF: Measures character n-gram similarity.
- Distinct-1: Measures unigram diversity.
- Distinct-2: Measures bigram diversity.
- Language accuracy: Measures whether the response is in
  the requested language.

These metrics should be considered together with
qualitative inspection of generated responses.

## 6. Application Help Chatbot

The application includes a documentation-based chatbot.

Users can ask questions about:
- Application functionality
- Supported languages
- Model architectures
- How to generate responses
- How to compare model outputs
- Evaluation metrics

The chatbot retrieves relevant passages from the
application documentation before generating an answer.

Its answers should be grounded in retrieved documentation.
If the documentation does not contain the answer,
the chatbot should indicate that the information is unavailable.
