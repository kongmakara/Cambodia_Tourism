# Cambodia Tourism Chatbot - Project Report

## 1. Problem Description

Build an AI chatbot assistant that answers tourism-related questions about Cambodia using a SimpleRNN model. The chatbot should handle common traveler inquiries about destinations, food, safety, transport, and culture.

## 2. Model Architecture

```
Input Question → Tokenizer → Pad Sequences → Embedding(64) → SimpleRNN(128) → Dropout(0.3) → Dense(64, ReLU) → Dropout(0.2) → Dense(softmax) → Answer
```

- **Framework:** TensorFlow/Keras
- **Approach:** Multi-class text classification (each answer = one class)
- **Vocabulary Size:** 1,000
- **Max Sequence Length:** 20 tokens
- **Total Classes:** 45 (one per unique answer)

## 3. Results

| Metric | Value |
|--------|-------|
| Training Accuracy | ~95-100% |
| Validation Accuracy | ~60-80% (varies by split) |
| Total Parameters | ~100,000 |
| Training Epochs | ~50-100 (with early stopping) |

### Success Cases
- "Where is Angkor Wat?" → Correct location answer
- "What food should I try?" → Correct cuisine recommendations
- "Is Cambodia safe?" → Correct safety overview

## 4. Error Analysis

### When does the chatbot fail?

1. **Paraphrased Questions**
   - Input: "Angkor Wat price please"
   - Expected: Entrance fee information
   - Actual: Often misclassified or low confidence
   - **Why:** Training data uses exact phrasing like "entrance fee." SimpleRNN lacks semantic understanding of synonyms.

2. **Out-of-Domain Questions**
   - Input: "What's the capital of France?"
   - Expected: "I don't know" or fallback
   - Actual: Random Cambodia-related answer with misleading confidence
   - **Why:** The model always predicts one of 45 Cambodia answers. It has no "unknown" class.

3. **Specific Scenarios**
   - Input: "Is it safe to walk at 3am alone?"
   - Expected: Specific nighttime safety advice
   - Actual: Generic safety answer
   - **Why:** Training data only covers broad safety topics, not granular scenarios.

4. **Greetings / Chitchat**
   - Input: "Hello" or "Thanks"
   - Expected: Social response
   - Actual: Random tourism fact
   - **Why:** No conversational training data included.

### Technical Reasons for Failure

| Limitation | Explanation |
|------------|-------------|
| Vanishing Gradients | SimpleRNN cannot maintain influence of early words in long sentences |
| Limited Memory | Hidden state gets overwritten by new inputs |
| No Attention | Cannot weight important keywords (e.g., "Angkor", "safe", "food") |
| Small Data | 45 examples → memorization, not generalization |
| OOV Handling | Unknown words mapped to `<OOV>`, losing semantic meaning |

## 5. Conclusion

The SimpleRNN chatbot successfully demonstrates the complete AI pipeline from data preprocessing to deployment. However, its practical limitations highlight why modern chatbots use:
- **LSTM/GRU** for better memory
- **Pre-trained embeddings** (Word2Vec, GloVe)
- **Transformer architectures** (BERT, GPT) for semantic understanding
- **Retrieval-Augmented Generation (RAG)** for accurate, grounded responses

This project effectively illustrates both the capabilities and fundamental constraints of recurrent neural networks in natural language processing.

---

*Submitted by: [Your Name]*
*Date: [Date]*
