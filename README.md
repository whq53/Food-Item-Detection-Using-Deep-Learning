<div align="center">

# 🍽️ Food Item Detection Using Deep Learning

**An image-classification project that recognizes food categories using TensorFlow and transfer learning with EfficientNetB0.**

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)
![Model](https://img.shields.io/badge/Model-EfficientNetB0-green)
![Dataset](https://img.shields.io/badge/Dataset-Food--101-purple)
![Status](https://img.shields.io/badge/Status-Research%20Project-informational)

</div>

---

## 📌 Table of Contents

- [About the Project](#-about-the-project)
- [Project Objectives](#-project-objectives)
- [How It Works](#-how-it-works)
- [Technology Stack](#-technology-stack)
- [Dataset](#-dataset)
- [Model and Training](#-model-and-training)
- [Recorded Results](#-recorded-results)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Making a Prediction](#-making-a-prediction)
- [Project Documents](#-project-documents)
- [Team](#-team)
- [Limitations and Notes](#-limitations-and-notes)
- [Future Improvements](#-future-improvements)
- [References](#-references)

## 🍴 About the Project

**Food Item Detection Using Deep Learning** is an academic computer-vision project developed to identify food categories from images. The project uses the **Food-101** dataset and a deep-learning workflow built with **TensorFlow/Keras**.

The notebook implements transfer learning with **EfficientNetB0**. It prepares and batches the image dataset, trains a feature-extraction model, fine-tunes the model, evaluates performance, saves model checkpoints, and predicts the class of an input image.

Potential application areas described in the project documents include restaurant operations and food-related analysis.

## 🎯 Project Objectives

- Identify and classify food images into food categories.
- Use transfer learning to build on a pre-trained image model.
- Prepare image data consistently for model training.
- Evaluate model performance using training and validation metrics.
- Save trained model weights and provide image prediction functionality.
- Explore how food-image recognition could support restaurant-related workflows.

## 🔄 How It Works

```mermaid
flowchart TD
    A[Food-101 Dataset] --> B[Load Training and Validation Splits]
    B --> C[Resize Images to 224 × 224]
    C --> D[Shuffle, Batch and Prefetch]
    D --> E[EfficientNetB0 Feature Extraction]
    E --> F[Train Classification Head]
    F --> G[Fine-Tune Model]
    G --> H[Evaluate Model]
    H --> I[Save Model / Checkpoints]
    I --> J[Input Food Image]
    J --> K[Preprocess Image]
    K --> L[Predict Food Class]
```

<details>
<summary><strong>View the main workflow stages</strong></summary>

1. **Dataset loading:** Load the Food-101 training and validation splits through TensorFlow Datasets.
2. **Preprocessing:** Resize images to 224 × 224 pixels and cast image tensors to `float32`.
3. **Input pipeline:** Shuffle the training data, batch it in groups of 32, and prefetch batches.
4. **Feature extraction:** Use EfficientNetB0 as a frozen feature extractor with a 101-class output layer.
5. **Fine-tuning:** Unfreeze the model for additional training with a lower learning rate.
6. **Prediction:** Resize a supplied image, pass it through the model, and display the predicted class.

</details>

## 🧰 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep-learning model and training |
| TensorFlow Datasets | Loading the Food-101 dataset |
| EfficientNetB0 | Pre-trained feature-extraction backbone |
| NumPy | Numerical operations |
| Matplotlib | Displaying sample images and predictions |
| TensorBoard | Training-log visualization |
| Google Colab / Google Drive | Notebook execution and model storage in the recorded workflow |

## 🥗 Dataset

The notebook loads **Food-101** using TensorFlow Datasets:

- Dataset identifier: `food101`
- Splits used: `train` and `validation`
- Number of food classes: **101**
- Image size used by the model: **224 × 224**
- Batch size: **32**

The notebook obtains class names from the dataset metadata. The dataset itself is downloaded by TensorFlow Datasets when the notebook is run; it is not included in this repository.

## 🧠 Model and Training

The notebook's main model workflow is:

- EfficientNetB0 with `include_top=False` as the base network.
- Frozen base-model layers during feature extraction.
- Global average pooling.
- A dense classification layer with 101 outputs and softmax activation.
- `sparse_categorical_crossentropy` loss.
- Adam optimizer.
- Mixed-precision policy (`mixed_float16`) during training.
- Model checkpointing and TensorBoard logging.
- Fine-tuning with a lower learning rate, plus early stopping and learning-rate-reduction callbacks.

**Input shape:** `224 × 224 × 3`  
**Recorded model parameter count:** approximately 4.18 million.

## 📊 Recorded Results

The following values are taken from the saved notebook outputs. They are included to distinguish actual recorded notebook metrics from the higher accuracy statement in the research paper.

| Training stage / measurement | Recorded accuracy |
|---|---:|
| Feature-extraction training, epoch 1 | 58.10% |
| Feature-extraction training, epoch 2 | 68.89% |
| Feature-extraction training, epoch 3 | 72.50% |
| Feature-extraction evaluation on the notebook's validation pipeline | **72.55%** |
| Fine-tuning, epoch 1 training / validation | 75.19% / 77.33% |
| Fine-tuning, epoch 2 training / validation | 83.92% / 78.36% |
| Fine-tuning, epoch 3 training / validation | 90.44% / 78.89% |
| Fine-tuning, epoch 4 training / validation | 94.91% / 78.39% |
| Fine-tuning, epoch 5 training / validation | 99.16% / **80.46%** |

> **Important:** The research report states an accuracy above 96%, but the notebook outputs available in this project show a feature-extraction evaluation accuracy of 72.55% and a highest recorded fine-tuning validation accuracy of 80.46%. The notebook does not show a final evaluation of the fine-tuned model on a separate held-out test set. These figures should not be presented as equivalent measurements. The high training accuracy alongside lower validation accuracy may indicate overfitting; further testing and validation are recommended.

## 📁 Repository Structure

After creating your GitHub repository, arrange the files like this:

```text
Food-Item-Detection-Using-Deep-Learning/
│
├── README.md
├── Food_Vision_Big_Data_1_(1).ipynb
├── Food_item_report.pdf
├── Food Detection Proposal.pdf
└── Food_ITEM_Detection.pptx
```

The notebook is the executable workflow. The PDF report, proposal, and PowerPoint presentation provide the project's written and presentation documentation.

## 🚀 Getting Started

### 1. Clone the repository

Replace `YOUR_GITHUB_USERNAME` with your GitHub username:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/Food-Item-Detection-Using-Deep-Learning.git
cd Food-Item-Detection-Using-Deep-Learning
```

### 2. Open the notebook

You can open the `.ipynb` notebook in:

- [Google Colab](https://colab.research.google.com/)
- Jupyter Notebook / JupyterLab
- Visual Studio Code with the Jupyter extension

### 3. Install dependencies (local environment)

```bash
pip install tensorflow tensorflow-datasets numpy matplotlib
```

The notebook also downloads a `helper_functions.py` file from the TensorFlow Deep Learning course repository. If you run the notebook locally, make sure that download step succeeds or provide the helper file yourself.

### 4. Run the notebook

Run the cells from top to bottom. The notebook downloads Food-101 through TensorFlow Datasets and trains the model. Training can require substantial compute time and is faster with a compatible GPU.

<details>
<summary><strong>Google Colab notes</strong></summary>

The saved notebook contains Google Colab / Google Drive paths for saving trained models. If you use Colab, mount Google Drive before running cells that read or write under `/content/drive/MyDrive/`. If you run locally, change those paths to directories on your computer.

</details>

## 🖼️ Making a Prediction

The notebook defines a function named `predict_the_image(model, path)`. It reads an image, resizes it to 224 × 224, runs model prediction, and displays the predicted class.

Example from the notebook:

```python
predict_the_image(loaded_gs_model, "/path/to/your/food_image.jpg")
```

`loaded_gs_model` must already be loaded or trained, and the image path must point to an image accessible in your runtime.

## 📚 Project Documents

| File | Description |
|---|---|
| `Food Detection Proposal.pdf` | Initial project proposal, objectives, methodology, milestones, and references |
| `Food_item_report.pdf` | Research report describing the project, methodology, literature review, and conclusions |
| `Food_ITEM_Detection.pptx` | Project presentation covering the overview, problem, objectives, methodology, timeline, and conclusion |
| `Food_Vision_Big_Data_1_(1).ipynb` | Notebook containing the dataset pipeline, model training, fine-tuning, evaluation, and prediction code |

## 👥 Team

**Supervisor:** Engr. Muhammad Waqar Hassan

| Team member | Student ID |
|---|---|
| Syeda Baneen Zahra Ali | BIET-F21-027 |
| Syeda Noor-E-Sehar Ali | BIET-F21-051 |
| Fiza Rashid | BIET-F21-063 |
| Aroob Amir | BIET-F21-065 |

**Department:** Information Engineering Technology  
**Institution:** Superior University, Lahore, Pakistan  
**Project proposal date:** October 2023

## ⚠️ Limitations and Notes

- The repository contains the notebook and project documents; it does not include a ready-to-use trained model file.
- The notebook's model-saving paths point to Google Drive and may need to be changed for local execution.
- The prediction function expects a compatible trained model and an accessible image file.
- The recorded notebook metrics do not verify the report's claim of greater than 96% accuracy.
- The notebook's validation split is used during training and feature-extraction evaluation. A separate final test-set evaluation should be performed before making strong performance claims.
- This is an academic image-classification project; it is not a production-ready food recognition or nutritional analysis service.

## 🔮 Future Improvements

- Evaluate the fine-tuned model on a separate held-out test set.
- Add precision, recall, F1-score, and a confusion matrix.
- Investigate overfitting with regularization, augmentation, and training adjustments.
- Build a simple web interface for uploading an image and viewing predictions.
- Export and document a reproducible model artifact.
- Explore lightweight deployment and incremental learning, as discussed in the project report.

## 📖 References

The project documents cite work on Food-101, residual learning, transfer learning, and food-image recognition, including:

1. Bossard, L., Guillaumin, M., & Van Gool, L. (2014). *Food-101 – Mining Discriminative Components with Random Forests*. ECCV.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
3. Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). *How Transferable Are Features in Deep Neural Networks?* NeurIPS.
4. Akhi, A. B., Akter, F., Khatun, T., & Uddin, M. S. (2022). *Recognition and Classification of Fast Food Images*.

---

<div align="center">

**Food Item Detection Using Deep Learning**  
*Superior University · Information Engineering Technology*

</div>
