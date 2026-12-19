# Glossary

One-line definitions of every NLP/ML term used in the project, alphabetical.
New terms are added at each step (the step number is in brackets).

| Term | Definition |
|------|------------|
| **Character n-gram** [1] | A sequence of n consecutive characters, e.g. `"ing"` is a character 3-gram. |
| **Class balance** [1] | How many examples each label has. Strong imbalance makes accuracy misleading. |
| **Config file** [0] | A file (here YAML) that holds settings such as paths, seed and hyperparameters, so code does not hard-code them. |
| **Conflicting duplicate** [1] | The same text appearing with different labels: a sign of label noise. |
| **Corpus** [1] | A collection of texts used for analysis or training. |
| **Data leakage** [0] | When information that would not be available in real use (or that reveals the answer) sneaks into training, so scores look better than they really are. Studied in step 2. |
| **Datasheet (for a dataset)** [1] | A document describing a dataset's origin, labels, collection process and known biases. |
| **Document** [1] | One text in a corpus (here, one article). |
| **EDA (Exploratory Data Analysis)** [1] | Inspecting data with counts, tables and charts before modelling. |
| **Exact duplicate** [1] | A text that appears more than once, character for character. |
| **Language identification** [1] | Automatically detecting which language a text is written in. |
| **Log scale** [1] | An axis where each step multiplies the value (1, 10, 100…), for heavy-tailed data. |
| **Near-duplicate** [1] | Texts that are almost identical (e.g. same article, different headline). |
| **Random seed** [0] | A starting number for a random number generator. The same seed gives the same "random" sequence, which makes results reproducible. |
| **Reproducibility** [0] | Being able to rerun the project and get exactly the same numbers. |
| **Shortcut / spurious feature** [1] | A pattern that predicts the label in this dataset but is not what we want the model to learn (e.g. `(Reuters)`). |
| **Smoke test** [0] | A minimal test that checks the basics work (the package imports, libraries are installed) before testing real logic. |
| **Test set** [0] | Data held back until the very end and used once to estimate real-world performance. Never used for choosing models. |
| **Token** [1] | The basic unit of text a model processes, usually a word or sub-word. |
| **Validation set** [0] | Data used to compare models and choose settings. It is separate from training data and from the test set. |
| **Virtual environment** [0] | An isolated Python installation per project, so its package versions don't clash with other projects. |
