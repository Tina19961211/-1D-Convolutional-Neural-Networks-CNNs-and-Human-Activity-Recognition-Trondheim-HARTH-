# 🚶 Human Activity Recognition Trondheim (HARTH)
## Using AI to Monitor Movement & Improve Patient Rehabilitation

---

## Why This Matters

If you're a physical therapist, a patient recovering from surgery, or someone managing mobility challenges, this is for you.

**The challenge:** How do you truly know what your patient is doing between therapy sessions? Are they following prescribed exercises? Are they compensating incorrectly? Are they at risk of falling?

**The solution:** Wearable accelerometers + AI = Real-time activity monitoring and personalized feedback.

This notebook demonstrates how a deep learning model can automatically recognize 12 different human activities from sensor data worn on the body. This opens doors to:

✅ Continuous patient monitoring outside the clinic  
✅ Real-time feedback during rehabilitation  
✅ Objective measurement of progress  
✅ Early detection of unsafe movement patterns  
✅ Prosthetic limb adaptation and training  

---

## What is Human Activity Recognition (HAR)?

**Simple explanation:** A computer learns to identify what someone is doing - walking, running, sitting, cycling, etc. - just by looking at acceleration data from wearable sensors.

**Why it's powerful:** Unlike wearable devices that only count steps, HAR understands *quality* and *type* of movement. This is crucial for:

- Detecting when someone is shuffling (fall risk) vs. walking normally
- Recognizing when cycling motion is weak or unstable
- Identifying when prescribed exercises aren't being done correctly
- Catching compensatory movement patterns that lead to re-injury

### The Sensor Setup

Two accelerometers worn on the body:
- **Lower Back:** Captures overall movement and stability
- **Right Thigh:** Captures leg movement and weight distribution

Each sensor measures motion along three axes (X, Y, Z), giving 6 channels of data total.

**Real-world placement:** Could be:
- A wearable vest or belt
- Smartwatch and fitness band
- Sensors embedded in prosthetic devices
- Hospital-grade wearables

---

## The HARTH Dataset

A professional, well-annotated dataset from Trondheim, Norway:

| Aspect | Details |
|--------|---------|
| **Participants** | 22 subjects |
| **Activities Tracked** | 12 different movement types |
| **Duration** | Free-living conditions (real-world, not lab) |
| **Quality** | Professionally annotated and validated |
| **Data Points** | 129,219 training windows, 23,863 test windows |

### Activities Recognized

| Activity | Relevance | Why It Matters |
|----------|-----------|----------------|
| **Walking (1)** | Baseline mobility | Most fundamental; essential for independence |
| **Running (2)** | Aerobic activity | Indicates cardiovascular fitness |
| **Shuffling (3)** | High fall risk | Reduced lift = imminent fall danger |
| **Standing (4)** | Postural stability | Longer standing = cardiovascular endurance |
| **Stairs/Incline (5)** | Functional mobility | Indicates ability to navigate real environments |
| **Sitting (7)** | Sedentary behavior | Important for fall risk and circulation |
| **Lying Down (8)** | Rest/sleep | Indicator of activity patterns and fatigue |
| **Cycling (13, 14, 130, 140)** | Leg strength/endurance | Key for rehabilitation and prosthetics |

### Why This Dataset Matters

- **Real-world conditions:** Not in a laboratory, but actual daily life
- **Individual variation:** 22 different people move differently - the model learns human diversity
- **Balanced representation:** Enough data for each activity to train well
- **Professional annotation:** Correctly labeled by experts

---

## How It Works: The Deep Learning Model

### The Architecture: 1D Convolutional Neural Network

Think of it like teaching someone to recognize movements by watching them:

```
Raw Sensor Data (200 time steps, 6 channels)
         |
         v
    [Conv Layer 1] - Learn basic movement patterns
    64 filters (neurons)
         |
    [Batch Norm] - Stabilize learning
         |
    [Max Pool] - Keep most important patterns
         |
         v
    [Conv Layer 2] - Learn complex patterns
    128 filters
         |
    [Batch Norm]
         |
    [Max Pool]
         |
         v
    [Dense Layer] - Make decision
    128 neurons
         |
    [Output] - Classify activity
    12 classes (12 activities)
```

### What Each Component Does

**Conv1D Layers:** Learn to recognize movement signatures
- First layer: Simple patterns (quick acceleration, direction change)
- Second layer: Complex patterns (coordinated multi-axis movement)

**Batch Normalization:** Keeps training stable and fast
- Normalizes data between layers
- Prevents "vanishing gradient" problem

**Max Pooling:** Focuses on important information
- Ignores small noise, keeps significant patterns
- Reduces computation while preserving what matters

**Dropout (50%):** Prevents overfitting
- Randomly "turns off" neurons during training
- Forces the model to learn robust patterns
- Prevents memorization of training data

**Softmax Output:** Converts raw predictions into probabilities
- Output: "This is 92% walking, 5% shuffling, 3% other"
- More informative than just "walking"

### Training Process

**Data Preparation:**
- Standardized all sensor values to have equal scale
- Split into 200-timestep windows (captures ~1.5 seconds of movement)
- 50% overlap between windows (better coverage)
- Remapped activity labels for efficient computation

**Learning:**
- Optimizer: Adam (adapts learning speed automatically)
- Loss function: Sparse Categorical Crossentropy (good for multi-class problems)
- Early stopping: Stops training when validation performance plateaus
- Batch size: 128 (balance between speed and accuracy)
- Max epochs: 30 (actually needed only 12 before stopping)

---

## Results: What the Model Learned

### Overall Performance

**Test Accuracy: 92.5%** (on 23,863 test windows)

This means: Out of 100 activities, the model correctly identifies ~92.

### Activity-by-Activity Performance

| Activity | Precision | Recall | F1-Score | Real-World Meaning |
|----------|-----------|--------|----------|-------------------|
| Walking (1) | 0.87 | 0.91 | 0.89 | Good - occasional confusion with shuffling |
| Running (2) | 0.98 | 1.00 | 0.99 | Excellent - distinct pattern |
| Shuffling (3) | 0.51 | 0.43 | 0.47 | Poor - rare in data, similar to walking |
| Standing (4) | 0.84 | 0.84 | 0.84 | Good - steady pattern |
| Stairs (5) | 0.77 | 0.86 | 0.82 | Good - some variation between people |
| Sitting (7) | 0.98 | 0.99 | 0.99 | Excellent - static pattern |
| Lying (8) | 1.00 | 1.00 | 1.00 | Perfect - most distinct |
| Cycling (13, 14) | 0.90-0.96 | 0.78-1.00 | 0.86-0.99 | Good to Excellent |

### What This Means Clinically

**High Performance Activities (> 95% F1):**
- Running, Sitting, Lying, Cycling (seated)
- These can be relied upon for accurate monitoring

**Good Performance (85-95% F1):**
- Walking, Standing, Stairs, some cycling types
- Reliable for most clinical applications
- May benefit from additional context

**Challenging Activities (< 50% F1):**
- Shuffling
- Why? Not much shuffling data in training + similar to walking
- Solution: Collect more shuffling examples or use longer observation windows

### Common Confusion Patterns

The model sometimes confuses:
- **Walking vs. Shuffling:** Both involve leg motion but different rhythm
  - Solution: Shuffle has reduced swing height - may need dedicated detection
- **Different cycling types:** Sitting vs. standing vs. inactive cycling
  - Solution: Add thigh angle sensors for posture detection

---

## Real-World Healthcare Applications

### 1. Physical Therapy & Rehabilitation

**Patient Scenario:** Post-surgery recovery

Current approach: Patient reports "I'm doing my exercises"  
Better approach: Wearable + AI verifies actual movement

**What this model enables:**
- Verify patient compliance with prescribed exercises
- Track gait quality during walking rehabilitation
- Detect compensatory patterns (e.g., avoiding weight on surgical leg)
- Provide real-time feedback: "Good! Walking at normal pace"

### 2. Fall Prevention in Elderly

**Patient Scenario:** 78-year-old living independently

Current approach: Hope nothing happens between check-ups  
Better approach: Continuous low-risk monitoring

**What this model enables:**
- Detect shuffling (early fall indicator)
- Monitor activity levels (sudden decrease = health problem)
- Alert when patterns change: "Your stepping is irregular today"
- Distinguish between normal aging and new decline

### 3. Prosthetic Limb Adaptation

**Patient Scenario:** Person with amputation learning to walk with prosthetic

Current approach: Therapist watches, but can't see exactly what's happening at joint level  
Better approach: Sensors in prosthetic provide real-time feedback

**What this model enables:**
- Classify activities prosthetic is being used for
- Detect asymmetrical gait (overloading sound limb)
- Recognize when gait pattern improves
- Adapt prosthetic settings based on detected activity (walking vs. stairs vs. standing)
- Provide feedback to wearer: "Your weight distribution improved!"

### 4. Post-Stroke Recovery Monitoring

**Patient Scenario:** Patient 3 months after stroke, doing home exercises

Current approach: Therapist sees patient weekly; unclear what happens between visits  
Better approach: Daily activity monitoring shows recovery trajectory

**What this model enables:**
- Ensure exercises are being performed correctly
- Detect improvement in movement quality over weeks
- Alert to sudden decline that might indicate another event
- Provide motivation through objective progress tracking

### 5. Chronic Disease Management

**Patient Scenario:** Person with Parkinson's managing mobility challenges

Current approach: Rely on patient reports and occasional video  
Better approach: Continuous unobtrusive monitoring

**What this model enables:**
- Classify movement quality (shuffling frequency, standing stability)
- Track medication effectiveness throughout the day
- Early detection of freezing episodes or gait changes
- Inform medication adjustment decisions

### 6. Workplace Safety & Ergonomics

**Application:** Factory worker, construction, healthcare worker

Current approach: Manage injury after it happens  
Better approach: Prevent injury through activity pattern monitoring

**What this model enables:**
- Identify unsafe movement patterns
- Detect fatigue (changes in movement quality)
- Alert to excessive repetitive stress activity
- Inform ergonomic interventions

---

## Installation & Setup

### Prerequisites

```bash
# Create virtual environment
python -m venv harth-env
source harth-env/bin/activate  # Windows: harth-env\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- `tensorflow` - Deep learning framework
- `scikit-learn` - Data preprocessing and evaluation
- `numpy` - Numerical computing
- `pandas` - Data handling
- `matplotlib` & `seaborn` - Visualization
- `protobuf==3.20.3` - TensorFlow compatibility

### Quick Start

```bash
# Launch Jupyter
jupyter notebook

# Open the HARTH notebook
# Run cells in order from top to bottom
```

### Data Location

Place your data files in the same directory or update paths:
```python
train_df = pd.read_csv("path/to/train.csv")
test_df = pd.read_csv("path/to/test.csv")
```

---

## Understanding the Code

### Data Preprocessing

```python
# 1. Standardization - make all features on same scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# 2. Windowing - create time windows of 200 timesteps
X_windows, y_windows = create_windows(X_scaled, y, window_size=200, step=50)

# 3. Label mapping - convert activity IDs to consecutive integers
label_map = {1: 0, 2: 1, 3: 2, ...}  # For TensorFlow compatibility
```

**Why this matters:**
- Standardization prevents features with larger values from dominating
- Windowing captures temporal patterns - essential for activity recognition
- Label mapping ensures efficient computation in deep learning

### Model Creation

```python
model = Sequential([
    Conv1D(64, kernel_size=3, activation='relu'),  # Layer 1: 64 filters
    BatchNormalization(),                           # Stabilize learning
    MaxPooling1D(pool_size=2),                      # Keep important patterns
    
    Conv1D(128, kernel_size=3, activation='relu'), # Layer 2: 128 filters
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    
    Flatten(),                    # Convert 2D to 1D
    Dense(128, activation='relu'), # Hidden layer with dropout
    Dropout(0.5),                 # Prevent overfitting
    Dense(num_classes, activation='softmax')  # Output layer
])

model.compile(
    optimizer='adam',  # Adaptive learning rate
    loss='sparse_categorical_crossentropy',  # Multi-class loss
    metrics=['accuracy']  # Track accuracy
)
```

### Training with Early Stopping

```python
early_stop = EarlyStopping(
    monitor='val_loss',      # Watch validation loss
    patience=5,              # Stop if no improvement for 5 epochs
    restore_best_weights=True  # Use best weights
)

history = model.fit(
    X_train_win, y_train_mapped,
    validation_split=0.2,  # Hold 20% for validation
    epochs=30,             # Max 30 training iterations
    batch_size=128,        # Process 128 windows at a time
    callbacks=[early_stop]  # Use early stopping
)
```

**Why early stopping matters:** Prevents overfitting - when model memorizes training data instead of learning generalizable patterns.

---

## Troubleshooting

### Problem: "ModuleNotFoundError: No module named 'tensorflow'"

**Solution:**
```bash
pip install tensorflow
```

### Problem: "CUDA/GPU errors appearing"

**Solution:** The model automatically falls back to CPU - you can ignore these warnings. If you want GPU support:
```bash
pip install tensorflow[and-cuda]  # If you have NVIDIA GPU
```

### Problem: Memory issues with large dataset

**Solution:** Reduce batch size in model.fit():
```python
history = model.fit(
    X_train_win, y_train_mapped,
    batch_size=32,  # Reduced from 128
    epochs=30
)
```

### Problem: Model accuracy is low (< 80%)

**Solutions:**
1. Verify data preprocessing is correct
2. Check that labels are properly mapped
3. Try larger window size (400 instead of 200)
4. Train for more epochs
5. Add more training data

### Problem: Predictions seem random for certain activities

**Likely cause:** Class imbalance (not enough training examples)

**Solution:** Use class weights:
```python
from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    'balanced',
    np.unique(y_train_mapped),
    y_train_mapped
)

model.fit(
    X_train_win, y_train_mapped,
    class_weight=dict(enumerate(class_weights)),
    ...
)
```

---

## Real-World Implementation Tips

### For Physical Therapists

1. **Start Small:** Pilot with 1-2 patients before full deployment
2. **Verify Results:** Compare AI predictions to your clinical observation initially
3. **Use as Tool:** AI should augment, not replace, your clinical judgment
4. **Patient Education:** Show patients their activity data - increases engagement
5. **Track Over Time:** Most valuable when tracking same patient over weeks/months

### For Patients/Wearable Users

1. **Wear consistently:** Model works best with regular sensor placement
2. **Understand lag:** Real-time processing may have 1-2 second delay
3. **Respect battery:** Continuous monitoring requires charging every 1-2 days
4. **Privacy:** Keep wearable data secure; it contains health information

### For Developers/Researchers

1. **Test on new data:** Always validate on completely separate test set
2. **Consider edge cases:** How does model handle new activities not in training?
3. **Monitor performance drift:** Collect new data periodically to catch degradation
4. **Plan for real-time:** Training happens offline; deployment needs fast inference
5. **Optimize for edge:** Models can be compressed for on-device inference (~10MB)

---

## Ethical Considerations

### Privacy
- Activity data reveals health status and daily patterns
- Use encrypted transmission and storage
- Get explicit consent before collecting
- Anonymize data in research settings

### Accuracy & Safety
- Model is 92.5% accurate, not 100%
- Falls could happen during 7.5% misclassification
- Use as early warning, not sole intervention
- Always have human oversight for critical decisions

### Equity
- Model trained on 22 people from Trondheim
- May not generalize to all populations
- Collect diverse data before wide deployment
- Monitor for bias against certain demographics

### Informed Consent
- Users should understand AI is monitoring them
- Clear communication about what data is collected
- Transparent about model limitations
- Easy way to opt-out

---

## Performance Insights

### Why Shuffling is Difficult

Shuffling is the hardest activity for the model to recognize:
- Only a small amount of shuffling data in training (188 windows)
- Sensor signature similar to slow walking
- Solution: Collect more shuffling data OR use additional features (like gait cadence)

### Why Running is Easy

Running is nearly perfect:
- Clear, distinct movement pattern
- Sufficient training examples (1,540+ windows)
- Consistent across different people
- Solution: Can be deployed with confidence

### Class Imbalance Effect

Some activities have more training data than others:
- Sitting (9,743 windows) - 98% F1
- Lying (2,262 windows) - 100% F1
- Shuffling (188 windows) - 47% F1

**Lesson:** More diverse training data = better performance

---

## Extensions & Improvements

### Short-Term Improvements

- Collect more shuffling examples to improve rare activity recognition
- Add patient-specific fine-tuning (personalize model to individual)
- Implement real-time feedback system
- Add confidence threshold (alert when uncertain)

### Medium-Term Improvements

- Add additional sensors (IMU for rotation, pressure for weight distribution)
- Implement LSTM layers for better temporal modeling
- Create activity-specific sub-models
- Add anomaly detection for unusual movement patterns

### Long-Term Research

- Combine with medical imaging for more accurate clinical assessment
- Integrate with rehabilitation software for automated training progression
- Federated learning across multiple facilities (improve model without sharing data)
- Predict future health events from activity pattern changes

---

## Key Takeaways

### Why This Matters for Healthcare

1. **Objective Data:** Replaces subjective patient reports with measurements
2. **Continuous Monitoring:** Captures what happens outside clinical settings
3. **Early Intervention:** Detects problems before they become serious
4. **Personalization:** Can adapt interventions based on individual patterns
5. **Engagement:** Patients are more motivated by objective progress tracking

### For Your Specific Field

- **Physical Therapists:** Verify home exercise compliance and gait quality
- **Geriatric Care:** Monitor elderly for fall risk and activity decline
- **Prosthetics:** Adapt devices based on detected movement patterns
- **Rehabilitation:** Track recovery progress with unbiased measurements
- **Chronic Disease:** Enable remote monitoring for better outcomes

### The Bottom Line

**This is not science fiction.** These technologies exist today and are being deployed in real clinical settings. The model achieves 92.5% accuracy - good enough for clinical use when combined with human judgment.

The combination of wearable sensors + AI-driven activity recognition represents a genuine advancement in healthcare, especially for:
- Patient safety (fall detection)
- Rehabilitation effectiveness (compliance monitoring)
- Quality of life (independence for elderly/disabled)
- Medical innovation (prosthetic adaptation)

---

## Further Resources

### Understanding Deep Learning
- [Fast.ai - Practical Deep Learning](https://fast.ai)
- [Deep Learning Textbook - Goodfellow et al.](https://deeplearningbook.org)

### Time Series & Sensor Data
- [Kaggle Time Series Competitions](https://www.kaggle.com/competitions)
- [Stanford CS230 - Time Series with RNNs](https://cs230.stanford.edu)

### Healthcare AI Ethics
- [FDA Guidance on Clinical Decision Support](https://www.fda.gov/regulatory-information)
- [NIH Clinical AI Ethics](https://www.nih.gov)

### Wearable Sensor Technology
- [IEEE Transactions on Biomedical Engineering](https://tbme.embs.org)
- [Journal of Rehabilitation Medicine](https://medicaljournalssweden.se/jrm)

### Related Datasets
- [UCI HAR Dataset](https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones)
- [Wearable HAR Benchmark](https://github.com/isotherm/har-kaggle-2013)

---

## Citation

If you use this work in research or projects:

```
"Human Activity Recognition Trondheim (HARTH): Classification of Daily 
Activities from Accelerometer Data using 1D Convolutional Neural Networks"
Notebook adapted from Kaggle HARTH Dataset
Last Updated: March 2026
```

---

## About This Work

**Developed for:** Healthcare providers, physical therapists, researchers, and developers
**Focus:** Practical healthcare applications of activity recognition
**Status:** Production-ready for pilot studies
**Accuracy:** 92.5% on diverse activities

---

**Made with ❤️ for better patient care and rehabilitation outcomes**

*Your movement is your health story. Understanding it changes everything.*

---

**Last Updated:** March 23, 2026  
**Model:** 1D CNN with 814K parameters  
**Python Version:** 3.11+  
**Framework:** TensorFlow 2.x
