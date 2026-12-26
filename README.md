# Traffic sign recognition

A Streamlit app that finds traffic signs in road photos and videos, then assigns each one to one of the 43 GTSRB classes. OpenCV proposes the regions, a small CNN extracts features, and an SVM picks the class.

On the 12,630 cropped signs in the GTSRB test set, the classifier reaches **97.59% accuracy** and a macro-F1 of **0.96**.

![Road scene. A green box marks the left speed limit sign and two red boxes mark rejected regions. The matching sign on the right has no box.](docs/images/detection.jpg)

*Detector output on a GTSDB scene. It keeps the left sign and rejects two false regions, but misses the sign on the right.*

## How it works

1. **Find candidates.** CLAHE evens out the lighting, then HSV thresholds pick out red, blue and yellow regions.
2. **Filter them.** Regions with the wrong aspect ratio, too little solid area or too much blur are dropped.
3. **Sign or not?** An RBF SVM on 324 HOG features screens each remaining region. Non-maximum suppression removes overlapping boxes.
4. **Which sign?** A CNN turns each 32 × 32 crop into 256 features. A linear SVM assigns the class.

## Results

| Step | Test data | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| Sign classifier (CNN + SVM) | 12,630 GTSRB test images | 97.59% | 0.96 |
| Sign / not-sign filter (HOG + SVM) | 512 held-out GTSDB crops | 99.80% | 1.00 |

Both rows measure cropped images. I have not measured the full pipeline on whole scenes, where a sign missed in step 1 never reaches the classifier.

The weakest classes are pedestrians (0.50 recall), double curve (0.72) and ice/snow (0.75). In these test images the triangle is clear, but the symbol inside it is not:

| | | | |
| :---: | :---: | :---: | :---: |
| ![Pedestrians sign](docs/images/error-pedestrian-children.png) | ![Pedestrians sign](docs/images/error-pedestrian-right-of-way.png) | ![Double curve sign](docs/images/error-double-curve-caution.png) | ![Ice/snow sign](docs/images/error-ice-slippery.png) |
| Pedestrians, read as children crossing | Pedestrians, read as right-of-way | Double curve, read as general caution | Ice/snow, read as slippery road |

## Run the app

The trained models are not in this repository, so you need to train them first.

1. Install the dependencies (Python 3.10 or newer).

   ```bash
   git clone https://github.com/dangminhtai/NhanDienBienBao.git
   cd NhanDienBienBao
   pip install -r requirements.txt
   ```

2. Run the two notebooks in Google Colab. They download the datasets from Kaggle and save the models to Google Drive.

   | Notebook | Files it saves |
   | --- | --- |
   | `GTSRB_(SVM_+_CNN).ipynb` | `cnn_feature_extractor.h5`, `svm_scaler.pkl`, `final_hybrid_svm.pkl` |
   | `GTSDB_(Hog_+_HSV).ipynb` | `detect_model.pkl` |

   The second notebook does not save its scaler. Add this line after the cell that saves `detect_model.pkl`:

   ```python
   joblib.dump(scaler, '/content/drive/MyDrive/gtsrb_dataset/detect_scaler.pkl')
   ```

3. Copy all five files into `streamlit/models/`, then start the app.

   ```bash
   streamlit run streamlit/app.py
   ```

The app has four modes: a single cropped sign, a full scene, a video and a folder of images. Its interface is in Vietnamese.

## Code

- `streamlit/src/detector.py`: candidate search, filters and non-maximum suppression
- `streamlit/src/model_handler.py`: model loading and classification
- `streamlit/views/`: one file per app mode
- `streamlit/components/anatomy/`: step-by-step view of what the CNN and SVM compute

This is a university project. It has not been tested for use in real vehicles.
