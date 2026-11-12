# Final Project Instructions (CSC 5601 - 2-Person Group)
**CSC 5601: Theory of Machine Learning**  
**Instructor:** Yiyang (Ian) Wang  

---

## 1. Project Goal & Scope Summary
- **Section focus:** CSC 5601 combines theoretical investigation, implementation, and experimental evaluation.
- **Group Size:** **2 students**.
- **Scope:** Investigate and implement **1 machine learning model** beyond what has been covered in class (plus at least one baseline model for comparison).
- **Grading:** Graded out of **100 points** based on the CSC 5601 rubric (sound methodology and thoughtful analysis are emphasized over raw metric scores).

---

## 2. Deliverables & Submissions

1. **Final Presentation Slides:**
   - One set of slides per group submitted on Canvas.
   - Must include references and a brief statement of each member’s contributions.
   - Must clearly communicate both theoretical explanations and experimental findings.
   - Must be self-contained and understandable without a live presentation.
   - Place detailed calculations, derivations, extra tables, or supporting explanations in backup slides.
2. **Runnable Code / Notebook:**
   - Coherent, runnable workflow (scripts or Jupyter notebook).
   - Random seeds set where applicable for reproducibility.
   - Clearly attribute and cite any adapted code.
3. **Environment & Dependencies:**
   - Package versions, `requirements.txt`, or an environment file.
4. **README:**
   - Setup and run instructions.
   - Dataset source or explicit instructions on how to access/download the data.
   - Instructions on how to reproduce the reported results.
5. **In-Class Presentation (Possible):**
   - If held during Week 15 (announced in advance): 10 minutes total for 1 model, followed by questions.
   - Both members must speak and be prepared to explain their work.

---

## 3. Theory Requirements (for the Selected Model)
Use clear explanations, consistent notation, and visuals to help classmates understand the method.

### A. Purpose, Background, and Applications
- Name the model, explain its motivation, and briefly describe relevant background.
- Identify the task: classification, regression, clustering, dimensionality reduction, or another approved task. Explain inputs and outputs.
- Describe at least one concrete application: what data would be available, what the model produces, and why that output is useful.

### B. How the Model Works
- Explain model structure, major assumptions, and how it represents relationships in data.
- Walk through the learning/fitting procedure and explain how predictions/outputs are generated (using diagrams, pseudocode, or step-by-step descriptions).
- Present key mathematical equations, define symbols, and explain their meaning. Describe objective functions and optimization algorithms where applicable (or operational rules/criteria).
- Distinguish learned **parameters** from chosen **hyperparameters**. Explain how key hyperparameters affect flexibility, regularization, or behavior (or what is stored/estimated if no parameter vector is learned).
  *(A full mathematical convergence proof or lengthy derivation is not required).*

### C. Illustrative Example
- Provide a concrete example explaining how the model operates (e.g., small numerical walkthrough, annotated diagram, or step-by-step example with hypothetical inputs).
- Show inputs, main decision steps, and resulting output/effect.
- *Note:* You do not have to compute everything by hand or train a full model by hand, but generic high-level workflows without explaining the method's mechanics are insufficient. You may connect this illustration directly to your experiment. Cite any adapted diagrams/examples.

### D. Computational Cost and Practical Limitations
- Discuss computational complexity for training/fitting and prediction/transformation/assignment.
- Define quantities: observations $n$, features $d$, iterations $T$, etc.
- Provide justified Big-O notation where feasible and state assumptions. Explain dominant operations and memory demands when relevant.

### E. Strengths, Weaknesses, and Comparisons
- Explain when the model shines and where it struggles (connect to bias/variance, overfitting, sensitivity to data/hyperparameters, interpretability, scalability).
- Compare your chosen model directly with at least one related method covered in class. Avoid unsupported claims that one model is strictly superior.

---

## 4. Implementation & Experimental Requirements

### A. What “Implementation” Means
- You **may use established libraries** (such as `scikit-learn`, PyTorch, etc.). Coding from scratch is **not required**.
- Your group must author and understand the complete end-to-end workflow: data loading, preprocessing, model fitting, hyperparameter tuning, evaluation, and interpretation. Simply calling a library function without thoughtful explanation is not sufficient.

### B. Dataset & Experimental Design
- Use a suitable public dataset (e.g., UCI ML Repository, Kaggle).
- Cite the data source, describe sample size $n$, number of features $d$, target variable, class balance/distribution, and data limitations.
- Explain data preparation: cleaning, missing values, encoding, and scaling. Prevent **data leakage** (fit all preprocessing transformers strictly on training folds/data).
- **Supervised Learning:** Use a justified train/validation/test split or cross-validation within training/development data, holding out the test set until model/hyperparameter choices are finalized. Respect temporal, group, or subject structure.
- **Unsupervised Learning:** Justify an evaluation design appropriate to clustering/dimensionality reduction (do not invent an artificial supervised label).

### C. Baseline & Hyperparameter Study
- **Include at least one relevant baseline model** (e.g., Logistic Regression for classification, Ridge/Linear Regression for regression, or $k$-means for clustering). The baseline does not count as the investigated model and only needs a brief explanation.
- Compare the investigated model fairly against the baseline using the same data partitions and identical evaluation criteria.
- Identify principal hyperparameters, justify their search ranges, and conduct a **sensitivity study** showing how at least one important hyperparameter impacts performance.

### D. Results and Interpretation
- Report appropriate metrics along with at least one informative table and figure.
  - *Classification:* Report metrics considering class balance and error types (precision, recall, F1, ROC-AUC, confusion matrix), not just raw accuracy.
  - *Regression:* Explain the choice of error metrics (MSE, MAE, $R^2$, etc.).
  - *Unsupervised:* Provide both quantitative validation metrics and qualitative interpretation.
- Compare findings against the baseline, link results back to theoretical expectations, acknowledge uncertainties/limitations, and draw conclusions backed by empirical evidence.

---

## 5. Potential Investigation Topics (Examples)
Choose a focused model, algorithm, or method that your group can implement within the available time and resources:

- **Extensions of Decision Trees & Ensembles:** Oblique decision trees, Extra Trees, Gradient-Boosted Trees, XGBoost, CatBoost, LightGBM, or Stacking.
- **Extensions of Linear Models & SVMs:** Ridge Regression, Lasso, Elastic Net, Support Vector Regression (SVR), or One-Class SVM.
- **Semi-Supervised Learning:** Self-training with pseudo-labels, Label Propagation, or Label Spreading.
- **Few-Shot & Metric Learning:** Siamese networks, Prototypical Networks, or Matching Networks.
- **Distribution Shift & Domain Adaptation:** Importance weighting for covariate shift, CORAL, or Domain-Adversarial Neural Networks (DANN).
- **Reinforcement Learning:** Tabular Q-learning, SARSA, Deep Q-Networks (DQN), or REINFORCE.

*(Avoid overly broad topics like "reinforcement learning" in general; specify the exact algorithm/model).*

---

## 6. CSC 5601 Grading Rubric (100 Points Total)

| Category | Points | Full-Credit Expectations |
| :--- | :---: | :--- |
| **Purpose, Task, and Applications** | 5 | Clearly explains the selected model’s purpose, task, motivation, and a concrete application. |
| **Mechanics and Illustrative Example** | 25 | Accurately explains assumptions, main steps, objectives/rules, and key equations. Distinguishes learned parameters from hyperparameters. Includes a meaningful numerical example, annotated diagram, or step-by-step walkthrough. |
| **Computational Cost** | 5 | Explains dominant computational costs using defined quantities and justified scaling or Big-O analysis. Addresses fitting and prediction/output generation. States assumptions. |
| **Implementation and Reproducibility** | 15 | Implements the model in a coherent, runnable workflow. Provides environment/dependency specifications, random seeds, clear run instructions, and cites any adapted code. |
| **Experimental Design and Tuning** | 15 | Justifies data preparation, evaluation protocol, baseline choice, and hyperparameter sensitivity study. Strictly avoids data leakage and ensures fair comparisons. |
| **Results and Interpretation** | 15 | Reports appropriate metrics and useful figures/tables. Compares results with baseline, connects findings to theory, and acknowledges uncertainty and limitations. |
| **Strengths, Limitations, and Comparisons** | 5 | Explains trade-offs with clear reasoning and makes sound comparisons with related methods learned in class. Avoids unsupported generalizations. |
| **Slide Quality and Clarity** | 10 | Slides are readable, well-organized, and understandable without a live presentation. Effectively communicates both theory and empirical findings. Backup slides used for supporting details. |
| **Sources and Contribution Statement** | 5 | Includes citations/references for theory, data, figures, and code. Clearly identifies each member's contributions. |
| **Total** | **100** | |

### Performance Levels
- **Excellent (90–100%):** Accurate, complete, clear, and well justified, with only minor gaps.
- **Proficient (70–89%):** Mostly correct and understandable, with some missing detail or limited justification.
- **Developing (40–69%):** Substantial omissions, weak explanations, or errors that limit understanding.
- **Insufficient (1–39%):** Minimal relevant content or major conceptual errors.
- **Missing (0%):** No relevant content provided.

---

## 7. Group Responsibility & Accountability
- Both group members are expected to contribute meaningfully and thoroughly understand both the **theoretical principles** and the **experimental implementation/code**.
- If in-class presentations are held, both members must participate.
- Individual scores may be adjusted based on member contributions. If a student makes no meaningful contribution based on available evidence, they will receive a **zero for the final project**.
