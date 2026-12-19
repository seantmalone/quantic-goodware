# Project Requirements: Machine Learning and AI Agent Project

> Source: Quantic project document (`docs/project-requirements.pdf`), extracted 2026-12-18. The PDF is authoritative; this markdown is a working copy for reference and traceability.

Machine
Learning
and AI Agent
Project


## Project Overview
Build and evaluate machine learning (ML) models that classify software as malware or
goodware. Select a production model, then create and deploy an AI agent that uses that
ML model to classify individual records, classify batches, and evaluate predictions against
supplied labels, along with engaging in conversational exploration of ML model-
generated information. Implement automated testing and a CI/CD pipeline that permits
deployment only after tests pass with the agent plus ML model system deployed to a live
URL.
You will demonstrate the system via a recorded, narrated screen-share video explaining
the development, training and evaluation of the ML models and selection of the
production model and showing the deployed agent carrying out three tasks. During the
demo, the presenter must explain how the agent is correctly calling the agent’s exposed
tools, including the relevant tool names, tool-call arguments, and final response/
behavior.
You can complete this project either individually or as a group of no more than three
people. While you can fully hand code this project if you wish, you are strongly
encouraged to use leading AI code generation tools/agents such as Claude Code,
Codex, Cursor or Antigravity or leading models to assist in rapidly producing your
solution, being sure to describe in broad terms how you used them. You will be graded
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        2
on the quality and functionality of the agent-ML system and how well it meets the project
requirements; no given proportion of the code is required to be hand coded.

## Learning Outcomes
● Preprocess and analyze structured data while preventing data leakage.
● Train, tune, and compare ML models using cross-validation and a held-out test set.
● Package the selected model and its preprocessing for reproducible production inference.
● Build an AI model-based agent that selects and calls tools for prediction and evaluation.
● Evaluate agent tool use, numerical reporting, and handling of errors and follow-up
requests.
● Deploy the integrated agent system-ML model to a live URL using automated tests and
gated CI/CD, and communicate its results.


## Dataset and Scope
Use the supplied CSV dataset of approximately 50,000 instances and 27 input attributes
derived from Portable Executable (PE) files. The PE format is a very common executable
format used for .exe files on the Windows operating system. The target, Label (Column L
in the original dataset), uses 0 for goodware and 1 for malware. Verify the schema and
class mapping before training.
[Access the malware dataset](https://github.com/fabriciojoc/brazilian-malware-dataset)
Your task is known as machine learning-based static malware detection, referred to as
static as this is carried out based on features of the (static) executable (.exe) file, which
allows prediction of potential harmful software operation prior to running it—which is
desirable!
Inputs are feature records and CSV files; collecting, uploading, or executing actual
malware is not required. A prediction is a model assessment and does not establish that
software is safe to run.
An alternative predictive problem and dataset require advance faculty approval at
projects@quantic.edu. An approved alternative must still support single-record
prediction, batch prediction, labeled-data evaluation, and a deployed agent that uses the
trained production ML model.
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        3

## Model Development and Evaluation

### 1. Dataset & Problem Definition
● Confirm dataset and target variable. Define success metrics (primary: AUC,
secondary: accuracy).
● Ensure 20% test set is held out before data pre-processing or feature engineering
to prevent leakage.

### 2. Environment and Reproducibility
● Use Python and appropriate ML libraries, including scikit-learn and PyTorch. Use a
virtual environment e.g. venv or conda, and pin dependencies in requirements.txt
or environment.yml.
● Provide scripts such as train.py and eval.py to reproduce preprocessing, training,
and evaluation. Set and record random seeds for data splits and model training
where supported.
● Record the dataset version, feature schema, label mapping, and steps needed to
reproduce the selected production artifact.

### 3. Data Preparation and Evaluation Protocol
● Reserve a stratified 20% hold-out test set before preprocessing, feature selection,
or model tuning. Use the remaining 80% for development.
● Inspect the training data for distributions, missing values, class imbalance,
duplicates, and potential leakage. Document how you handle these issues;
prevent duplicate or related records from leaking across evaluation partitions
where applicable.
● Fit imputation, encoding, scaling, feature selection, and any other learned
transformations only on training folds. Apply those fitted transformations to the
corresponding validation folds. Explore feature selection or dimensionality
reduction and justify your final choice.
● Use stratified 10-fold cross-validation within the training set for model comparison
and hyperparameter tuning. State the search strategy and tuning scope.
● Use AUC as the primary selection metric and accuracy as the secondary metric.
Compute AUC from continuous scores or probabilities for the malware class, not
predicted class labels.

### 4. Required Models and Production Model Selection
● Train and evaluate four baseline models: Logistic Regression, Decision Tree,
Random Forest, and a PyTorch multilayer perceptron (MLP).
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        4
● Evaluate at least three additional high-performing models. These should include
both XGBoost and LightGBM, plus another gradient-boosted decision tree or
model from another model family.
● Report cross-validation AUC and accuracy as mean ± standard deviation for every
model. Describe the hyperparameters considered and the selected settings.
● Select the top-performing model using cross-validation AUC, with accuracy and
documented production considerations e.g. speed, efficiency etc., used to resolve
close results. Freeze the preprocessing, hyperparameters, and classification
threshold before final testing.
● Refit the chosen pipeline on the full training set and evaluate it on the untouched
held-out test set.
● Report AUC, accuracy, and a confusion matrix with clearly identified class labels
for this test set. Do not use the test results to retune or reselect the model.

### 5. Production Artifact
Save the selected model together with its fitted preprocessing and feature schema.
Production inference must use the same transformations and class mapping as final
evaluation. Record the model version and classification threshold. Reusing the hold-out
file for a deployment demonstration is allowed after final evaluation; it must not become a
tuning dataset.

## AI Agent Development

### 6. Agent Responsibilities
Build one AI model-based agent that interprets a user request, selects the appropriate
tool, supplies validated arguments, and explains the returned results. The selected ML
model must produce every classification. The AI model must not substitute its own
malware judgment or invent predictions, metrics, or feature explanations.
Expose the following three callable tools: Single Record Prediction Tool, Batch Prediction
Tool, and Labeled Data Evaluation Tool, using these names or equivalent names. Tool
implementations may call Python functions or hosted API endpoints. A particular agent
framework, MCP server, retrieval system, or multi-agent architecture is not strictly
required.

### Tools

### Single Record Prediction Tool
Accept one complete feature record and return its predicted class, model version, and
decision score or probability where supported. Validate feature names, types, and
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        5
permitted missing values against the saved schema. Exclude Label from model inputs.
Provide a pre-filled example so graders need not enter all features manually.

### Batch Prediction Tool
Accept a CSV upload by a server-side file reference, apply the production pipeline, and
return predictions linked to stable row identifiers. Provide a view or downloadable result
containing each row’s prediction and a summary of malware and goodware counts.
Define and report how invalid rows are handled; do not silently drop them.

### Labeled Data Evaluation Tool
Accept a CSV containing the required features and true Label values. Use the production
model to compute AUC, accuracy, and a confusion matrix. Return sample counts, class
mapping, confusion matrix, and metric results in structured form. If labels are missing,
request a labeled file; if only one true class is present, explain that AUC is undefined and
report the other applicable metrics.

### Agent Conversation and Evidence Requirements
● Support at least the agent tasks 1) classify one record, 2) classify a batch, and 3)
evaluate a labeled batch with conditional prediction. Ask for clarification when the
requested task or input is ambiguous.
● For the “evaluate a labeled batch and conditional prediction” task specifically:
Accept a labeled CSV and an unlabeled record. Call the Labeled Data Evaluation
Tool and report its results. If accuracy meets (greater than or equal to) a user-
specified minimum accuracy, for example 98%, call the Single Record Prediction
Tool for the unlabeled record. Otherwise, explain that no prediction was made
because the evaluation accuracy criterion was not met. The AI model must use the
evaluation tool’s returned accuracy to decide whether to call the Single Record
Prediction Tool. Show this sequence in the activity record. If evaluation fails or
accuracy is unavailable, do not proceed with prediction.
● Support follow-up questions about the current results, such as the number of false
negatives or other applicable exploratory questions that may also require tool
calls, where supported by the available tools. Retain or retrieve the relevant result
object within the user session.
● Use code to calculate counts and metrics. Do not send an entire CSV to the AI
model for numerical computation; pass file references and bounded tool
summaries.
● Keep predictions distinct from true labels. Explain false positives and false
negatives correctly, and do not describe uncalibrated probabilities or scores as
calibrated confidence.
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        6
● Only explain why a particular prediction occurred if a supporting model
explanation tool is implemented. Otherwise state that the available output does
not establish feature-level causes.
● Show a concise activity record identifying tools called and relevant results. Internal
model reasoning or hidden chain-of-thought is neither required nor requested.

## Deployment and Automated Testing

### 7. Production Deployment
● Build a Flask-based application with a conversational/chat interface and CSV
upload support. The interface must provide access to all three agent tools and
display or link to their results.
● Deploy the agent and production model to a hosted environment with a shareable
public URL. Use a hosting service with free-tier hosting such as Render, Railway or
other; document any hosting or service limitations you encounter.
● The grader must be able to use the live agent without supplying a personal API
key. Configure credentials as server-side secrets; never commit keys to the
repository or expose them in the browser.
● Validate upload type, schema, and size. Treat uploaded content as data, not
instructions. Restrict the agent to the project tools; arbitrary shell execution and
execution of uploaded files are outside scope.
● Set reasonable request, upload, and agent tool-call limits. Handle AI model or tool
timeouts and failures with clear messages. Keep uploaded data and results
isolated between user sessions.
● Provide a /health endpoint and record tool activity and errors without logging
credentials. Document how the selected model is loaded and how the application
starts.

### 8. Gated CI/CD
Implement a pipeline such as GitHub Actions. Run automated tests on pull requests
before merging and/or on pushes to main. Deployment must occur only after the
required tests pass for the commit being deployed. Disable any hosting auto-deploy path
that bypasses this gate. Run a post-deployment smoke test against /health and report its
outcome.

### 9. Automated Tests
● Unit tests: preprocessing and schema validation, the model wrapper, class
mapping, and metric calculations against known expected results.
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        7
● Integration tests: the /predict endpoint or equivalent model route, batch
prediction, labeled evaluation, and an agent request through the application
boundary.
● Agent tests: use controlled or mocked AI model responses to verify tool dispatch,
argument validation, result handling, and failure behavior deterministically in CI.
● Include tests for malformed or missing features, missing labels, a single-class
evaluation file, and a tool failure. Verify that the agent does not report a successful
result after a failed tool call.

### 10. Agent Evaluation with the Actual AI Model
Separately from mocked CI tests, run and document at least eight scenarios with the
deployed agent and actual configured AI model: single prediction; batch prediction;
labeled evaluation with accuracy determining whether the single record prediction tool is
called (test both the prediction-permitted and prediction-withheld outcomes); a false-
negative follow-up; invalid input; missing labels; single-class evaluation; and a tool or
service failure. A controlled fault may be used for the failure scenario.
For each scenario, record the request, expected behavior, tools actually called, observed
result, and pass/fail judgment. Check numerical statements against tool outputs. Report
the scenario pass rate, failure patterns, AI model, and evaluation date.

## Submission and Presentation Guidelines

### Submission Package
Each student or group must submit two links: a link to their presentation and a link to
their GitHub repo. For a group, please ensure only ONE member submits on behalf of the
group.

Your submission must include both:
1) a link to your recorded, narrated demo presentation (a link to a Google Drive video file),
and
2) a link to your GitHub repository (either individual’s repository or for a group, the
group’s shared repository). You must add quantic-grader as a collaborator to your repo
through Settings > Collaborators > Add people. Include the following in the repository:
● All application, agent, tool, ML model training, and evaluation source code;
automated tests; and CI/CD configuration.
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        8
● README.md with environment setup, reproducible training and evaluation
commands, application startup instructions, and sample requests. Include an
environment-variable template containing no secrets.
● deployed.md with the live application URL, and any expected startup delay.
● evaluation-and-design.md with data preparation decisions, the cross-validation
results table, final hold-out metric results, production-model justification, agent
and overall architecture, tool schemas, AI model choice, and operational
limitations.
● agent-evaluation.md with the required scenarios, expected and actual outcomes,
tool-call evidence, numerical checks, and summarized findings.
● ai-tooling.md briefly describing the AI coding or software-engineering tools used,
how they were used, and what worked well or poorly. These development tools
are of course distinct from the AI model used by the deployed agent.
● The model artifact or reproducible retrieval/build instructions, pinned
dependencies, and small sample CSVs for prediction and labeled evaluation. Do
not include executable malware or credentials.

### Recorded, Narrated Demonstration
Provide an 8–10 minute, narrated, screen-share presentation. For groups, all group
members must speak and appear on camera. You do not need to show identification for
this project demonstration. Explain your ML model training, evaluation and results
including naming the selected production model, and demonstrate the deployed system
at its public URL. Include a narration of the following during your presentation:
● Concise description of ML model training approach including mentioning all
models trained
● AUC and accuracy of top three performing models and bottom two performing
models based on 10-fold cross-validation
● Selected production model and its AUC and accuracy on the hold-out test set
● Describe the overall agent-ML model system architecture
● Demo:
○ A single-record classification and the agent’s model-tool call with follow-up
questions.
○ A batch CSV classification and access to per-record results with follow-up
questions.
○ A labeled CSV evaluation with AUC, accuracy, and the confusion matrix,
followed by either a single-record prediction or an explanation that
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        9
prediction was withheld, according to the specified accuracy threshold,
followed by a question about false negatives.
○ At least one invalid-input or error-handling case.
● A concise explanation of agent evaluation results.
● Demo automated tests and demo evidence that the CI/CD pipeline gates
deployment on successful tests, plus the post-deployment smoke-test result.

### AI Assistance and Academic Integrity
You may hand-code the project or use AI code-generation tools and AI-enabled IDEs. No
minimum proportion must be hand-coded. You are responsible for understanding,
validating, and explaining the submitted solution. Document AI assistance and cite
external sources; do not submit another person’s project as your own.

### How to Submit
Use Submit Project on your dashboard. For group projects, only one member should
submit on behalf of the group. Direct project questions to projects@quantic.edu. Late
submissions carry no score penalty, but grading may be delayed.


## Plagiarism Policy
Here at Quantic, we believe that learning is best accomplished by doing. This ethos
underpinned the design of our active learning platform, and it likewise informs our
approach to the completion of projects and presentations for our degree programs. We
expect that all of our graduates will be able to deploy the concepts and skills they have
learned over the course of their degree, whether in the workplace or in pursuit of
personal goals, and so it is in our students' best interest that these assignments be
completed solely through their own efforts with academic integrity.
Quantic takes academic integrity very seriously. We define plagiarism as “Knowingly
representing the work of others as one's own, engaging in any acts of plagiarism, or
referencing the works of others without appropriate citation”. This includes both misusing
or not using proper citations for the works referenced, and submitting someone else's
work as your own. When in doubt, cite! You can also find more about our plagiarism
policy here. Use of AI tools is permitted for the development of the agentic system in this
project, but students must describe their use of AI tooling in ai-tooling.md and remain
responsible for the correctness, security, and academic integrity of the submitted work.
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        10


## Project Rubric
Scores range from 0 to 5. A score of 2 or above is passing. Scores of 0 or 1 result in no
credit being given for the project and will require revision and resubmission.

### Minimum Passing Requirements
To receive a passing score, the submission must demonstrate a student-trained
malware/goodware ML model (or a faculty-approved alternative predictive model) and a
working hosted AI agent that actually calls that model and reports and interacts about its
returned prediction. Repository code, an accessible deployment, and demonstration
evidence must establish this integration. A conventional prediction form alone or an AI
model-only classification does not satisfy this requirement.
Score Description
5
Addresses ALL of the project requirements at an outstanding level, including:
● Meets all model requirements: four baselines plus at least three additional
models; correct stratified CV, leakage controls, model selection, and final
test evaluation. Model training results are narrated during the
presentation. Results and production artifacts are reproducible.
● The narrated screen-share demo contains all required presentation
elements.
● All three agent tasks work correctly. The agent selects appropriate tools,
supports follow-up questions, reports results faithfully, and handles invalid
inputs and service failures.
● The hosted application is usable, with single-record examples, CSV
upload, per-record batch results, labeled metrics, and appropriate secret
and session handling.
● CI/CD demonstrably blocks deployment when tests fail. Meaningful unit,
integration, agent, and post-deployment tests are present.
● Agent evaluation covers all required scenarios with evidence and
analysis. The agent correctly carries out conditional tool selection as per
the evaluation-and-conditional-prediction task. Submission files and a
clear 8–10 minute demonstration cover both ML and agent behavior.
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        11
Score Description
4
Addresses MOST of the project requirements at a very good level, including:
● All required models are evaluated and the core ML protocol is sound;
only minor reporting or reproducibility gaps remain.
● The narrated screen-share demo contains almost all required
presentation elements.
● All three agent tasks and deployment work, with minor limitations in
follow-ups, validation, or presentation. Predictions and metrics remain
grounded in tool results.
● Deployment is gated by tests, with limited gaps in test coverage or
operational handling. Actual-LLM evaluation and documentation cover
most requirements.
● The demonstration clearly establishes the deployed model-agent
integration and most required workflows.
3
Addresses SOME of the project requirements at a good level, including:
● Four baseline models are trained, but additional-model coverage, tuning,
or evaluation reporting is incomplete. Some reproducibility gaps remain.
● The narrated screen-share demo is missing a number of required
presentation elements.
● The deployed agent correctly carries out the single-record prediction
task, and at least one of batch prediction task or labeled evaluation-plus-
conditional prediction task works. Other tool use, follow-up, or validation
requirements are incomplete.
● CI/CD or automated testing is incomplete. Agent evaluation provides
some actual-LLM evidence but lacks required scenarios or analysis.
● The repository and demonstration establish a working core solution,
although substantial requirements remain unmet.
2
Addresses FEW of the project requirements at a passable level, including:
● Meets every minimum passing requirement. At least several ML models
have been trained and evaluated, but required model breadth, CV, or
reporting is substantially incomplete.
● The narrated screen-share demo is missing a significant number of
required presentation elements.
 Machine Learning and AI Agent Project

 © 2026 Quantic Holdings, Inc. All rights reserved.      6/23/21                                        12
Score Description
● A hosted agent demonstrably invokes the trained model for a valid single-
record prediction task and accurately reports the returned prediction.
Batch prediction and labeled evaluation-plus-conditional prediction may
be incomplete or absent.
● Reproducibility, automated tests, CI/CD, agent evaluation, and
documentation have major gaps.
● Repository and demonstration evidence are sufficient to verify the
working deployed model-agent integration.
1
Addresses the project but MOST requirements are missing:
The submission addresses the project but does not meet the minimum
passing requirements, or provides insufficient evidence to verify them.
Examples include no usable hosted agent, an agent that never invokes the
student-trained ML predictive model, AI model-generated classifications
without ML model inference, or only a conventional ML web form. Most other
requirements may also be missing or incorrect.
0
No Valid Submission
The student did not complete the assignment, plagiarized all or part of the
assignment, or completely failed to address the project requirements.
