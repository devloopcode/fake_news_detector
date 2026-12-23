# Glossary

One-line definitions of every NLP/ML term used in the project, alphabetical.
New terms are added at each step (the step number is in brackets).

| Term | Definition |
|------|------------|
| **Ablation** [7] | Removing part of a model or its input (here, a group of features), retraining, and measuring the drop, to see how much the model relies on it. |
| **Attention** [8] | The transformer mechanism where each token weighs every other token to build its representation in context. |
| **Baseline model** [5] | A simple reference model. A new model is only worth its complexity if it clearly beats the baseline. |
| **Bigram / n-gram** [5] | A sequence of n consecutive tokens: `new york` is a bigram (n = 2). |
| **Boilerplate** [2] | Text repeated across many documents by the publishing system (datelines, photo credits, sign-offs), not by the story. |
| **Bootstrap interval** [10] | Resample the evaluation set with replacement many times and recompute the metric; the middle 95% of results is a 95% interval. |
| **Character n-gram** [1] | A sequence of n consecutive characters, e.g. `"ing"` is a character 3-gram. |
| **Checkpoint** [8] | A saved snapshot of a model during training (weights, optimizer, progress), used to resume after an interruption. |
| **Class balance** [1] | How many examples each label has. Strong imbalance makes accuracy misleading. |
| **Cluster bootstrap** [10] | A bootstrap that resamples whole groups (here, near-duplicate stories) instead of single rows, because rows in a group aren't independent. |
| **Config file** [0] | A file (here YAML) that holds settings such as paths, seed and hyperparameters, so code does not hard-code them. |
| **Conflicting duplicate** [1] | The same text appearing with different labels: a sign of label noise. |
| **Confusion matrix** [5] | A table of true vs predicted classes: correct predictions on the diagonal, the two kinds of error off it. |
| **Contribution (of a feature)** [7] | In a linear model, weight × feature value for one example. The contributions plus the bias add up exactly to the score. |
| **Corpus** [1] | A collection of texts used for analysis or training. |
| **Counterfactual test** [7] | Changing one thing in an input (e.g. removing `!`) and checking whether the prediction changes. |
| **Coverage (of a pattern)** [2] | The number or share of documents in which a pattern appears. |
| **Cross-source validation** [6] | Validating on articles from sources the model was not trained on, to estimate how well it transfers to new outlets. |
| **Data leakage** [0] | When information that would not be available in real use (or that reveals the answer) sneaks into training, so scores look better than they really are. Studied in step 2. |
| **Datasheet (for a dataset)** [1] | A document describing a dataset's origin, labels, collection process and known biases. |
| **Dateline** [2] | The place/agency line at the start of a news article, e.g. `WASHINGTON (Reuters) -`. |
| **De-leaking** [3] | Removing source fingerprints (tags, credits, sign-offs) from text so the model can't use them to guess the label. |
| **Decision value** [9] | A linear SVM's raw output, `bias + Σ weight × feature value`. Its sign gives the class; it is not a probability. |
| **Distribution shift** [4] | When the data a model sees in use differs from its training data (e.g. articles from new websites). |
| **Document** [1] | One text in a corpus (here, one article). |
| **Dummy classifier** [5] | A model that ignores the input (always the most frequent class, or random guesses). It gives the floor any real model must beat. |
| **EDA (Exploratory Data Analysis)** [1] | Inspecting data with counts, tables and charts before modelling. |
| **Epoch** [8] | One full pass over the training data. |
| **Error slice** [7] | A subset of the data (a source, a length range) on which errors are counted separately, to find where a model fails. |
| **Exact duplicate** [1] | A text that appears more than once, character for character. |
| **F1 score** [5] | The harmonic mean of precision and recall: high only when both are high. |
| **Fine-tuning** [8] | Continuing to train a pretrained model on a specific labelled task, usually with a small learning rate. |
| **Grouped split** [4] | A split that assigns whole groups of related rows to one side, so related rows never appear in both train and test. |
| **Held-out set** [4] | Data kept out of training to measure performance (validation or test). |
| **Hyperparameter** [6] | A setting chosen before training (e.g. `alpha`, n-gram range), as opposed to the weights the model learns. |
| **Jaccard similarity** [2] | Size of the intersection of two sets divided by the size of their union (0 = nothing shared, 1 = identical). |
| **Label noise** [2] | Labels that are wrong or inconsistent for some examples. |
| **Language identification** [1] | Automatically detecting which language a text is written in. |
| **Lemmatization** [3] | Reducing a word to its dictionary form using a vocabulary: `running` → `run`, `geese` → `goose`. |
| **Linear SVM** [6] | A linear classifier that places the boundary with the widest margin between classes. Gives scores, not probabilities. |
| **Log scale** [1] | An axis where each step multiplies the value (1, 10, 100…), for heavy-tailed data. |
| **Logistic regression** [5] | A linear model that adds up one weight per feature and turns the sum into a probability with the sigmoid function. |
| **Lowercasing** [3] | Converting text to lower case so `Trump`, `TRUMP` and `trump` count as one word. |
| **LSH (Locality-Sensitive Hashing)** [2] | Hashing that puts similar items in the same bucket, so near-duplicates are found without comparing every pair. |
| **Macro-F1** [4] | The average of the F1 scores of each class, so the smaller class counts as much as the larger one. |
| **Margin (SVM)** [9] | The zone score between −1 and +1. Training pushes examples beyond it, so articles that land inside are the uncertain ones. |
| **MinHash** [2] | A short signature of a set whose matching positions estimate the Jaccard similarity between two sets. |
| **Mixed precision (fp16)** [8] | Training with most computations in 16-bit floats: faster on GPUs, with negligible loss of accuracy. |
| **Model card** [9] | A short file describing a saved model: what it was trained on, its settings, scores and limits. |
| **Model selection** [6] | Comparing configurations on validation data and choosing one, without using the test set. |
| **Naive Bayes (complement)** [6] | A fast probabilistic classifier that treats words as independent; the complement variant is tuned for text. |
| **Near-duplicate** [1] | Texts that are almost identical (e.g. same article, different headline). |
| **Normalization (text)** [3] | Making equivalent text look the same: case, quotes, numbers, punctuation, whitespace. |
| **Overfitting** [5] | When a model fits its training data much better than new data, because it memorized details that don't generalize. |
| **Paired comparison** [10] | Comparing two models on the same resampled articles, so the difference isn't blurred by which articles happen to be hard. |
| **Parquet** [3] | A compressed, column-based file format. It keeps column types and loads much faster than CSV. |
| **Pre-registration** [10] | Writing down the evaluation plan before seeing the results, so nothing can be chosen from them. |
| **Precision** [5] | Of the articles predicted as a class, the share that really belong to it. |
| **Pretraining** [8] | Training a model on a large general corpus (e.g. predicting masked words) before adapting it to a task. |
| **Purity (of a pattern)** [2] | Among documents containing a pattern, the share that belong to its majority class. |
| **Random seed** [0] | A starting number for a random number generator. The same seed gives the same "random" sequence, which makes results reproducible. |
| **Recall** [5] | Of the articles that really belong to a class, the share the model found. |
| **Redundant features** [7] | Different features carrying the same information, so removing some of them barely changes the model. |
| **Regular expression (regex)** [3] | A pattern language for finding text, e.g. `\(Reuters\)` matches the literal `(Reuters)`. |
| **Regularization** [5] | A penalty on large weights that keeps a model simpler, to reduce overfitting. In scikit-learn 1.10 its strength is `alpha` (= 1/C). |
| **Reproducibility** [0] | Being able to rerun the project and get exactly the same numbers. |
| **ROC-AUC** [5] | The probability that the model scores a random positive example higher than a random negative one (0.5 = chance, 1 = perfect ranking). |
| **Selection bias (optimistic validation)** [6] | After trying many settings, the best validation score is a bit too high, because the winner was partly chosen by luck. |
| **SHAP / LIME** [7] | Tools that estimate each feature's contribution to a prediction for models that are not linear. |
| **Shingle** [2] | An overlapping sequence of k words (or characters) from a text, used to compare texts as sets. |
| **Shortcut / spurious feature** [1] | A pattern that predicts the label in this dataset but is not what we want the model to learn (e.g. `(Reuters)`). |
| **Smoke test** [0] | A minimal test that checks the basics work (the package imports, libraries are installed) before testing real logic. |
| **Source-based labelling** [2] | Giving every article the label of the website it came from, instead of checking each article. |
| **Source-disjoint split** [2] | A train/test split where no source (website) appears in more than one split. |
| **Stemming** [3] | Cutting word endings by rules, without a dictionary: `studies` → `studi`. Cruder than lemmatization. |
| **Stopwords** [3] | Very frequent function words (`the`, `and`, `of`) that are often removed before bag-of-words models. |
| **Stratified split** [4] | A split that keeps the same class proportions in every part. |
| **Subword tokenization (BPE)** [8] | Splitting text into pieces from a fixed vocabulary: common words stay whole, rare words are split into parts. |
| **Test set** [0] | Data held back until the very end and used once to estimate real-world performance. Never used for choosing models. |
| **TF-IDF** [5] | Term frequency × inverse document frequency: a word's weight grows with its count in the article and shrinks the more articles contain it. |
| **Token** [1] | The basic unit of text a model processes, usually a word or sub-word. |
| **Training/serving skew** [9] | When inputs at prediction time are processed differently from the training data, so scores are silently wrong. |
| **Transformer** [8] | A neural network architecture built on attention layers that reads all tokens of a text together. |
| **Truncation** [8] | Cutting an input to the model's maximum length (here, 256 tokens). |
| **Union-find** [2] | A data structure that merges items into groups: if A~B and B~C, then A, B and C end up in one group. |
| **Validation set** [0] | Data used to compare models and choose settings. It is separate from training data and from the test set. |
| **Virtual environment** [0] | An isolated Python installation per project, so its package versions don't clash with other projects. |
| **Vocabulary** [3] | The set of distinct tokens in a corpus. Its size drives the number of features in a bag-of-words model. |
| **WordNet** [3] | A large English dictionary of words and their relations, used by NLTK's lemmatizer. |
