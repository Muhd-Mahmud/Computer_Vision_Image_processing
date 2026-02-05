**# Image Processing Laboratory** 



**A comprehensive desktop application for learning and implementing fundamental image processing techniques. Built with Python, OpenCV, and Tkinter for educational purposes in computer vision and digital image processing courses.**



**!\[Python](https://img.shields.io/badge/Python-3.7+-blue.svg)**

**!\[OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)**

**!\[License](https://img.shields.io/badge/License-MIT-yellow.svg)**



**##  Table of Contents**



**- \[About The Project](#about-the-project)**

**- \[Features](#features)**

**- \[Laboratory Curriculum](#laboratory-curriculum)**

**- \[Installation](#installation)**

**- \[Usage](#usage)**

**- \[Technical Details](#technical-details)**

**- \[Challenges \& Solutions](#challenges--solutions)**

**- \[Learning Outcomes](#learning-outcomes)**

**- \[Screenshots](#screenshots)**

**- \[Contributing](#contributing)**

**- \[License](#license)**

**- \[Contact](#contact)**



**## About The Project**



**This Image Processing Laboratory is an educational tool designed for university-level computer vision and digital image processing courses. It provides hands-on experience with fundamental image processing algorithms through an intuitive graphical interface.**



**### What is This Lab About?**



**The laboratory focuses on \*\*practical implementation of image processing theory\*\*, bridging the gap between theoretical knowledge and real-world applications. Students progressively build a complete image processing application through structured laboratory sessions, implementing algorithms covered in lectures.**



**### Key Objectives:**



**- \*\*Hands-on Learning\*\*: Implement theoretical concepts in code**

**- \*\*Visual Feedback\*\*: Immediate side-by-side comparison of results**

**- \*\*Progressive Development\*\*: Build complexity across multiple lab sessions**

**- \*\*Algorithm Understanding\*\*: Deep dive into gradient methods, power transformations, and spatial filtering**

**- \*\*Real-world Application\*\*: Work with actual images to understand practical challenges**



**##  Features**



**### Core Functionality**



**- \*\*Professional GUI Interface\*\***

  **- Side-by-side image comparison (original vs processed)**

  **- Real-time parameter adjustment with live preview**

  **- Dedicated controls panel for easy access**

  **- Comprehensive operation logging**

  **- Interactive histogram display**



**### Image Transformations**



**- \*\*Point Operations\*\***

  **- Negative transformation**

  **- Brightness and contrast adjustment**

  **- Gamma correction (γ-correction)**

  **- Power law transformation (Lab 2)**

  **- Logarithmic transformation**



**- \*\*Sharpening Techniques\*\* (Lab 3)**

  **- Gradient-based sharpening:**

    **- Sobel operator**

    **- Prewitt operator**

    **- Roberts operator**

  **- Laplacian sharpening**

  **- Unsharp masking**



**### Spatial Filters**



**- Median filter (noise reduction)**

**- Gaussian blur (smoothing)**

**- Sharpen filter**

**- Canny edge detection**

**- Binary thresholding**



**### Morphological Operations**



**- Erosion**

**- Dilation**

**- Opening**

**- Closing**



**### Analysis Tools**



**- RGB/Grayscale histogram generation**

**- Statistical analysis (mean, median, std dev, entropy)**

**- Feature detection (corners, edges, contours)**



**##  Laboratory Curriculum**



**The project follows a progressive laboratory structure:**



**### \*\*Lab 1: Foundation\*\***

**\*\*Topic\*\*: Basic Image Operations and Negative Transformation**



**\*\*Objectives\*\*:**

**- Create GUI infrastructure**

**- Implement file I/O operations**

**- Apply negative transformation: `s = L - 1 - r`**



**\*\*Learning Outcomes\*\*:**

**- Understanding pixel-level operations**

**- GUI development with Tkinter**

**- Image data representation**



**---**



**### \*\*Lab 2: Power Law Transformation (Степенное преобразование)\*\***

**\*\*Topic\*\*: Contrast Enhancement using Power Law**



**\*\*Objectives\*\*:**

**- Implement power law transformation: `s = c × r^γ`**

**- Enhance image contrast through subjective parameter selection**

**- Understand the effect of γ values on image appearance**



**\*\*Mathematical Foundation\*\*:**

**```**

**s = c × r^γ**



**Where:**

**- s: output intensity**

**- r: input intensity (normalized to \[0,1])**

**- c: scaling constant**

**- γ: power parameter**

  **- γ < 1: Expands dark regions (brightens)**

  **- γ = 1: Linear (no change)**

  **- γ > 1: Compresses dark regions (darkens)**

**```**



**\*\*Learning Outcomes\*\*:**

**- Nonlinear intensity transformations**

**- Contrast manipulation**

**- Subjective quality assessment**

**- Parameter optimization**



**---**



**### \*\*Lab 3: Gradient Sharpening\*\***

**\*\*Topic\*\*: Image Sharpening using Gradient Methods**



**\*\*Objectives\*\*:**

**- Implement gradient operators (Sobel, Prewitt, Roberts)**

**- Enhance image contrast using spatial derivatives**

**- Compare different gradient computation methods**



**\*\*Mathematical Foundation\*\*:**



**\*\*Sobel Operator\*\*:**

**```**

**Gx = \[-1  0  1]      Gy = \[-1 -2 -1]**

     **\[-2  0  2]           \[ 0  0  0]**

     **\[-1  0  1]           \[ 1  2  1]**



**Gradient Magnitude: G = √(Gx² + Gy²)**

**```**



**\*\*Prewitt Operator\*\*:**

**```**

**Gx = \[-1  0  1]      Gy = \[-1 -1 -1]**

     **\[-1  0  1]           \[ 0  0  0]**

     **\[-1  0  1]           \[ 1  1  1]**

**```**



**\*\*Roberts Operator\*\*:**

**```**

**Gx = \[ 1  0]         Gy = \[ 0  1]**

     **\[ 0 -1]              \[-1  0]**

**```**



**\*\*Sharpening Formula\*\*:**

**```**

**Sharpened = Original + α × Gradient**

**```**



**\*\*Learning Outcomes\*\*:**

**- Spatial derivative computation**

**- Edge detection fundamentals**

**- Convolution operations**

**- Gradient magnitude calculation**

**- Sharpening vs edge detection trade-offs**



**---**



**##  Installation**



**### Prerequisites**



**- Python 3.7 or higher**

**- pip package manager**



**### Step-by-Step Installation**



**1. \*\*Clone the repository\*\***

**```bash**

**git clone https://github.com/yourusername/image-processing-lab.git**

**cd image-processing-lab**

**```**



**2. \*\*Create virtual environment\*\* (recommended)**

**```bash**

**python -m venv venv**



**# Windows**

**venv\\Scripts\\activate**



**# Linux/Mac**

**source venv/bin/activate**

**```**



**3. \*\*Install dependencies\*\***

**```bash**

**pip install -r requirements.txt**

**```**



**Or install manually:**

**```bash**

**pip install pillow opencv-python numpy matplotlib**

**```**



**4. \*\*Run the application\*\***

**```bash**

**python image\_processing\_lab.py**

**```**



**### Requirements File**



**Create a `requirements.txt` file:**

**```**

**pillow>=9.0.0**

**opencv-python>=4.5.0**

**numpy>=1.21.0**

**matplotlib>=3.4.0**

**```**



**##  Usage**



**### Basic Workflow**



**1. \*\*Launch the application\*\***

   **```bash**

   **python image\_processing\_lab.py**

   **```**



**2. \*\*Load an image\*\***

   **- Click `File → Open Image` or press `Ctrl+O`**

   **- Select an image file (PNG, JPG, BMP, TIFF)**



**3. \*\*Apply transformations\*\***

   **- Select operation from menu**

   **- Adjust parameters using sliders**

   **- Preview changes in real-time**

   **- Click "Apply" to finalize**



**4. \*\*Save results\*\***

   **- Click `File → Save Image` or press `Ctrl+S`**

   **- Choose output format and location**



**### Example Operations**



**\*\*Lab 2 - Power Law Transformation:\*\***

**```**

**1. Load image**

**2. Transform → Power Law Transform**

**3. Adjust γ slider (try 0.4 for darkening, 2.5 for brightening)**

**4. Adjust c slider for scaling**

**5. Try presets for quick comparison**

**6. Apply when satisfied**

**```**



**\*\*Lab 3 - Gradient Sharpening:\*\***

**```**

**1. Load image**

**2. Transform → Sharpen → Gradient (Sobel)**

**3. Set strength (1.0-1.5 for photos)**

**4. Choose display mode (Sharpened, Gradient, Enhanced)**

**5. Compare with original in side-by-side view**

**6. Apply sharpening**

**```**



**##  Technical Details**



**### Architecture**



**```**

**ImageProcessingLab (Main Class)**

**│**

**├── GUI Components**

**│   ├── Menu Bar (File, Transform, Filters, Morphology, Analysis)**

**│   ├── Image Display (Original \& Processed)**

**│   ├── Controls Panel (Dynamic parameter adjustment)**

**│   ├── Operation Log**

**│   └── Histogram Display**

**│**

**├── Image Processing Modules**

**│   ├── Point Operations (negative, brightness, gamma, power law)**

**│   ├── Gradient Operators (Sobel, Prewitt, Roberts)**

**│   ├── Spatial Filters (median, Gaussian, sharpen)**

**│   ├── Morphological Operations (erosion, dilation, etc.)**

**│   └── Analysis Tools (histogram, statistics, features)**

**│**

**└── Utilities**

    **├── Image I/O**

    **├── Display Management**

    **├── Logging System**

    **└── Parameter Controls**

**```**



**### Technology Stack**



**- \*\*GUI Framework\*\*: Tkinter (Python standard library)**

**- \*\*Image Processing\*\*: OpenCV (cv2)**

**- \*\*Image Manipulation\*\*: PIL/Pillow**

**- \*\*Numerical Computing\*\*: NumPy**

**- \*\*Visualization\*\*: Matplotlib**



**### Algorithm Implementations**



**\*\*Power Law Transformation\*\* (Lab 2):**

**```python**

**# Normalize to \[0,1]**

**img\_normalized = img\_array / 255.0**



**# Apply power law**

**transformed = c \* np.power(img\_normalized, gamma)**



**# Scale back to \[0,255]**

**result = np.clip(transformed, 0, 1) \* 255**

**```**



**\*\*Gradient Sharpening\*\* (Lab 3):**

**```python**

**# Compute gradients**

**grad\_x = cv2.Sobel(gray, cv2.CV\_64F, 1, 0, ksize=3)**

**grad\_y = cv2.Sobel(gray, cv2.CV\_64F, 0, 1, ksize=3)**



**# Compute magnitude**

**gradient\_magnitude = np.sqrt(grad\_x\*\*2 + grad\_y\*\*2)**



**# Add to original for sharpening**

**sharpened = cv2.addWeighted(original, 1.0, gradient, strength, 0)**

**```**



**##  Challenges \& Solutions**



**### Challenge 1: Real-time Preview Performance**

**\*\*Problem\*\*: Lag when adjusting sliders with large images**



**\*\*Solution\*\*:** 

**- Implemented efficient update mechanisms**

**- Used OpenCV for fast image processing**

**- Optimized display with proper image scaling**

**- Added debouncing for slider events**



**### Challenge 2: Side-by-Side Comparison**

**\*\*Problem\*\*: Controls overlapping images, hidden by taskbar**



**\*\*Solution\*\*:**

**- Redesigned layout with three-column grid**

**- Dedicated scrollable controls panel on right**

**- Responsive canvas sizing**

**- Better space utilization**



**### Challenge 3: Gradient Operator Implementation**

**\*\*Problem\*\*: Multiple gradient operators with different kernels**



**\*\*Solution\*\*:**

**- Created unified gradient interface**

**- Implemented factory pattern for operator selection**

**- Added multiple display modes (sharpened, gradient only, enhanced edges)**

**- Provided preset values for quick experimentation**



**### Challenge 4: Parameter Selection**

**\*\*Problem\*\*: Students unsure about optimal parameter values**



**\*\*Solution\*\*:**

**- Added preset buttons for common scenarios**

**- Real-time preview for immediate feedback**

**- Informative tooltips and descriptions**

**- Automatic contrast calculation and logging**



**### Challenge 5: Cross-Platform Compatibility**

**\*\*Problem\*\*: Different behavior on Windows, Mac, Linux**



**\*\*Solution\*\*:**

**- Used tkinter (cross-platform)**

**- Avoided platform-specific file paths**

**- Tested on multiple operating systems**

**- Clear installation instructions per platform**



**##  Learning Outcomes**



**### Technical Skills**



**✅ \*\*Image Processing Fundamentals\*\***

**- Understanding pixel-level operations**

**- Spatial domain transformations**

**- Frequency domain concepts**

**- Gradient computation**



**✅ \*\*Programming Skills\*\***

**- Python programming**

**- GUI development with Tkinter**

**- Object-oriented design**

**- Event-driven programming**



**✅ \*\*Computer Vision Concepts\*\***

**- Edge detection**

**- Image enhancement**

**- Feature extraction**

**- Morphological operations**



**### Practical Skills**



**✅ \*\*Algorithm Implementation\*\***

**- Translating mathematical formulas to code**

**- Optimizing for performance**

**- Debugging complex systems**



**✅ \*\*Software Development\*\***

**- Version control with Git**

**- Code organization**

**- Documentation**

**- Testing and validation**



**✅ \*\*Problem-Solving\*\***

**- Parameter tuning**

**- Quality assessment**

**- Trade-off analysis**

**- Algorithm comparison**



**### Academic Benefits**



 **\*\*Reinforces Theory\*\***

**- Hands-on experience with lecture concepts**

**- Visual understanding of transformations**

**- Immediate feedback on algorithm behavior**



 **\*\*Research Skills\*\***

**- Experimentation methodology**

**- Comparative analysis**

**- Documentation of results**

**- Scientific reporting**



 **\*\*Professional Development\*\***

**- Portfolio-ready project**

**- Real-world application experience**

**- Teamwork (if collaborative)**

**- Presentation skills**



**##  Screenshots**



**### Main Interface**

**```**



**```**



**### Lab 2: Power Law Transformation**

**- Side-by-side comparison showing contrast enhancement**

**- γ and c parameter controls**

**- Preset buttons for quick testing**

**- Contrast change percentage in log**



**### Lab 3: Gradient Sharpening**

**- Original image with detected edges highlighted**

**- Three gradient operators (Sobel, Prewitt, Roberts)**

**- Strength adjustment slider**

**- Multiple display modes**



**##  Contributing**



**Contributions are welcome! This is an educational project, so improvements to:**



**- Algorithm implementations**

**- User interface**

**- Documentation**

**- Additional laboratory exercises**

**- Bug fixes**



**### How to Contribute**



**1. Fork the repository**

**2. Create a feature branch (`git checkout -b feature/AmazingFeature`)**

**3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)**

**4. Push to the branch (`git push origin feature/AmazingFeature`)**

**5. Open a Pull Request**



**### Contribution Guidelines**



**- Follow PEP 8 style guide**

**- Add docstrings to functions**

**- Update README if adding features**

**- Test on multiple platforms if possible**

**- Include comments for complex algorithms**



**## License**



**This project is licensed under the MIT License - see the \[LICENSE](LICENSE) file for details.**



**##  Contact**



**\*\*Project Maintainer\*\*: Muhammed Mahmud Yahman**



**- Email: mahmudmuhammed811@gmail.com**

**- GitHub: Muhd-Mahmud- LinkedIn: Mahmud Muhammed (http://linkedin.com/in/mahmud-muhammed)**



**\*\*Institution\*\*: \Belgorod State National Research Institute**  

**\*\*Course\*\*: Computer Vision \& Digital Image Processing**  

**\*\*Academic Year\*\*: 2024-2025**



**##  Acknowledgments**



**- Course instructor and teaching assistants**

**- OpenCV community for excellent documentation**

**- Python community for powerful libraries**

**- Fellow students for testing and feedback**

**- Academic papers and textbooks referenced:**

  **- Gonzalez \& Woods - "Digital Image Processing"**

  **- Szeliski - "Computer Vision: Algorithms and Applications"**



**## 📊 Project Status**



**- ✅ Lab 1: Basic Operations (Complete)**

**- ✅ Lab 2: Power Law Transformation (Complete)**

**- ✅ Lab 3: Gradient Sharpening (Complete)**

**- 🔄 Lab 4: \[Next topic] (Planned)**

**- 🔄 Lab 5: \[Next topic] (Planned)**



**## 🎯 Future Enhancements**



**- \[ ] Histogram equalization**

**- \[ ] Fourier transform visualization**

**- \[ ] Advanced morphological operations**

**- \[ ] Color space transformations**

**- \[ ] Batch processing capability**

**- \[ ] Save/load processing pipelines**

**- \[ ] Export results as PDF report**

**- \[ ] Video processing support**



**---**



**\*\*Made  for Computer Vision Education\*\***



**\*If you found this project helpful, please consider giving it a like on GitHub!\***

