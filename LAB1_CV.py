"""
Image Processing Laboratory
A professional GUI application for computer vision and digital image processing
Supports all operations from the lab curriculum flowchart

Requirements:
pip install pillow opencv-python numpy matplotlib
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk, ImageEnhance, ImageOps
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
from datetime import datetime


class ImageProcessingLab:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Processing Laboratory")
        self.root.geometry("1600x900")
        self.root.configure(bg='#f5f5f5')

        # Variables to store images
        self.original_image = None
        self.processed_image = None
        self.original_cv_image = None
        self.processed_cv_image = None
        self.original_photo = None
        self.processed_photo = None

        # Setup the GUI
        self.setup_styles()
        self.create_menu()
        self.create_gui()
        self.add_log("Application initialized successfully")
        self.add_log("Ready to process images")
        self.add_log("Load an image from File menu to begin")

    def setup_styles(self):
        """Configure the visual styles for the application"""
        style = ttk.Style()
        style.theme_use('clam')

        # Configure colors
        self.colors = {
            'primary': '#2c3e50',
            'secondary': '#34495e',
            'accent': '#3498db',
            'success': '#27ae60',
            'warning': '#f39c12',
            'danger': '#e74c3c',
            'light': '#ecf0f1',
            'white': '#ffffff',
            'text': '#2c3e50',
            'text_light': '#7f8c8d'
        }

    def create_menu(self):
        """Create the main menu bar"""
        menubar = tk.Menu(self.root, bg=self.colors['white'], fg=self.colors['text'])
        self.root.config(menu=menubar)

        # File Menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Open Image", command=self.open_image, accelerator="Ctrl+O")
        file_menu.add_command(label="Save Image", command=self.save_image, accelerator="Ctrl+S")
        file_menu.add_separator()
        file_menu.add_command(label="Export Results", command=self.export_results)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)

        # Transform Menu
        transform_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Transform", menu=transform_menu)
        transform_menu.add_command(label="Negative", command=self.apply_negative)
        transform_menu.add_command(label="Brightness/Contrast", command=self.show_brightness_controls)
        transform_menu.add_command(label="Gamma Correction", command=self.show_gamma_controls)
        transform_menu.add_command(label="Power Law Transform", command=self.show_power_law_controls)
        transform_menu.add_command(label="Logarithmic Transform", command=self.apply_logarithmic)

        # Sharpen submenu (Lab 3)
        sharpen_menu = tk.Menu(transform_menu, tearoff=0)
        transform_menu.add_cascade(label="Sharpen", menu=sharpen_menu)
        sharpen_menu.add_command(label="Gradient (Sobel)", command=lambda: self.show_gradient_controls('sobel'))
        sharpen_menu.add_command(label="Gradient (Prewitt)", command=lambda: self.show_gradient_controls('prewitt'))
        sharpen_menu.add_command(label="Gradient (Roberts)", command=lambda: self.show_gradient_controls('roberts'))
        sharpen_menu.add_command(label="Laplacian", command=self.show_laplacian_controls)
        sharpen_menu.add_command(label="Unsharp Masking", command=self.show_unsharp_controls)

        # Filters Menu
        filters_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Filters", menu=filters_menu)
        filters_menu.add_command(label="Median Filter", command=self.apply_median_filter)
        filters_menu.add_command(label="Gaussian Blur", command=self.apply_gaussian_blur)
        filters_menu.add_command(label="Sharpen", command=self.apply_sharpen)
        filters_menu.add_command(label="Edge Detection", command=self.apply_edge_detection)
        filters_menu.add_command(label="Threshold", command=self.show_threshold_controls)

        # Morphology Menu
        morph_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Morphology", menu=morph_menu)
        morph_menu.add_command(label="Erosion", command=lambda: self.apply_morphology('erosion'))
        morph_menu.add_command(label="Dilation", command=lambda: self.apply_morphology('dilation'))
        morph_menu.add_command(label="Opening", command=lambda: self.apply_morphology('opening'))
        morph_menu.add_command(label="Closing", command=lambda: self.apply_morphology('closing'))

        # Analysis Menu
        analysis_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Analysis", menu=analysis_menu)
        analysis_menu.add_command(label="Show Histogram", command=self.show_histogram)
        analysis_menu.add_command(label="Calculate Statistics", command=self.calculate_statistics)
        analysis_menu.add_command(label="Detect Features", command=self.detect_features)

        # Keyboard shortcuts
        self.root.bind('<Control-o>', lambda e: self.open_image())
        self.root.bind('<Control-s>', lambda e: self.save_image())

    def create_gui(self):
        """Create the main GUI layout"""
        # Main container with padding
        main_container = tk.Frame(self.root, bg='#f5f5f5')
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Header
        header_frame = tk.Frame(main_container, bg=self.colors['primary'], height=80)
        header_frame.pack(fill=tk.X, pady=(0, 20))
        header_frame.pack_propagate(False)

        title_label = tk.Label(header_frame,
                               text="Image Processing Laboratory",
                               font=('Segoe UI', 28, 'bold'),
                               fg=self.colors['white'],
                               bg=self.colors['primary'])
        title_label.pack(expand=True)

        # Content area with three columns
        content_frame = tk.Frame(main_container, bg='#f5f5f5')
        content_frame.pack(fill=tk.BOTH, expand=True)

        # Configure grid weights for responsive layout
        content_frame.grid_columnconfigure(0, weight=2)
        content_frame.grid_columnconfigure(1, weight=2)
        content_frame.grid_columnconfigure(2, weight=1)
        content_frame.grid_rowconfigure(0, weight=1)

        # Left panel - Original Image
        left_panel = tk.Frame(content_frame, bg=self.colors['white'], relief='solid', bd=1)
        left_panel.grid(row=0, column=0, sticky='nsew', padx=(0, 10))

        left_header = tk.Frame(left_panel, bg=self.colors['primary'], height=50)
        left_header.pack(fill=tk.X)
        left_header.pack_propagate(False)

        tk.Label(left_header,
                 text="Original Image",
                 font=('Segoe UI', 14, 'bold'),
                 fg=self.colors['white'],
                 bg=self.colors['primary']).pack(pady=15)

        # Image display area
        self.original_image_frame = tk.Frame(left_panel, bg='#f8f9fa', relief='sunken', bd=2)
        self.original_image_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        self.original_canvas = tk.Canvas(self.original_image_frame, bg='#f8f9fa', highlightthickness=0)
        self.original_canvas.pack(fill=tk.BOTH, expand=True)

        self.original_placeholder = self.original_canvas.create_text(
            250, 250,
            text="No image loaded\n\nFile → Open Image to begin",
            font=('Segoe UI', 12),
            fill=self.colors['text_light'],
            justify='center'
        )

        # Image info label
        self.original_info_label = tk.Label(left_panel, text="", font=('Segoe UI', 9),
                                            fg=self.colors['text_light'], bg=self.colors['white'])
        self.original_info_label.pack(pady=(0, 10))

        # Right panel - Processed Image
        right_panel = tk.Frame(content_frame, bg=self.colors['white'], relief='solid', bd=1)
        right_panel.grid(row=0, column=1, sticky='nsew', padx=(10, 10))

        right_header = tk.Frame(right_panel, bg=self.colors['accent'], height=50)
        right_header.pack(fill=tk.X)
        right_header.pack_propagate(False)

        tk.Label(right_header,
                 text="Processed Image",
                 font=('Segoe UI', 14, 'bold'),
                 fg=self.colors['white'],
                 bg=self.colors['accent']).pack(pady=15)

        # Image display area
        self.processed_image_frame = tk.Frame(right_panel, bg='#f8f9fa', relief='sunken', bd=2)
        self.processed_image_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        self.processed_canvas = tk.Canvas(self.processed_image_frame, bg='#f8f9fa', highlightthickness=0)
        self.processed_canvas.pack(fill=tk.BOTH, expand=True)

        self.processed_placeholder = self.processed_canvas.create_text(
            250, 250,
            text="Processed image will appear here",
            font=('Segoe UI', 12),
            fill=self.colors['text_light'],
            justify='center'
        )

        # Image info label
        self.processed_info_label = tk.Label(right_panel, text="", font=('Segoe UI', 9),
                                             fg=self.colors['text_light'], bg=self.colors['white'])
        self.processed_info_label.pack(pady=(0, 10))

        # Controls panel (right side - third column)
        controls_container = tk.Frame(content_frame, bg=self.colors['white'], relief='solid', bd=1)
        controls_container.grid(row=0, column=2, sticky='nsew', padx=(10, 0))

        controls_header = tk.Frame(controls_container, bg=self.colors['warning'], height=50)
        controls_header.pack(fill=tk.X)
        controls_header.pack_propagate(False)

        tk.Label(controls_header,
                 text="Controls",
                 font=('Segoe UI', 14, 'bold'),
                 fg=self.colors['white'],
                 bg=self.colors['warning']).pack(pady=15)

        # Scrollable controls frame
        controls_canvas = tk.Canvas(controls_container, bg=self.colors['white'], highlightthickness=0)
        controls_scrollbar = tk.Scrollbar(controls_container, orient="vertical", command=controls_canvas.yview)

        self.controls_frame = tk.Frame(controls_canvas, bg=self.colors['white'])

        self.controls_frame.bind(
            "<Configure>",
            lambda e: controls_canvas.configure(scrollregion=controls_canvas.bbox("all"))
        )

        controls_canvas.create_window((0, 0), window=self.controls_frame, anchor="nw")
        controls_canvas.configure(yscrollcommand=controls_scrollbar.set)

        controls_canvas.pack(side="left", fill="both", expand=True)
        controls_scrollbar.pack(side="right", fill="y")

        # Default message in controls
        self.controls_placeholder = tk.Label(self.controls_frame,
                                             text="Select a transform operation\nfrom the menu to see controls",
                                             font=('Segoe UI', 11),
                                             fg=self.colors['text_light'],
                                             bg=self.colors['white'],
                                             pady=50)
        self.controls_placeholder.pack(expand=True)

        # Bottom panel - Log and Histogram
        bottom_container = tk.Frame(main_container, bg='#f5f5f5')
        bottom_container.pack(fill=tk.BOTH, pady=(20, 0))

        # Configure grid for bottom container
        bottom_container.grid_columnconfigure(0, weight=2)
        bottom_container.grid_columnconfigure(1, weight=1)
        bottom_container.grid_rowconfigure(0, weight=1)

        # Log panel
        log_panel = tk.Frame(bottom_container, bg=self.colors['white'], relief='solid', bd=1)
        log_panel.grid(row=0, column=0, sticky='nsew', padx=(0, 10))

        log_header = tk.Frame(log_panel, bg=self.colors['secondary'], height=40)
        log_header.pack(fill=tk.X)
        log_header.pack_propagate(False)

        tk.Label(log_header,
                 text="Operation Log",
                 font=('Segoe UI', 12, 'bold'),
                 fg=self.colors['white'],
                 bg=self.colors['secondary']).pack(pady=10, padx=15, anchor='w')

        self.log_text = scrolledtext.ScrolledText(log_panel,
                                                  height=10,
                                                  bg='#ffffff',
                                                  fg=self.colors['text'],
                                                  font=('Consolas', 9),
                                                  wrap=tk.WORD,
                                                  relief='flat')
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Histogram panel
        self.histogram_panel = tk.Frame(bottom_container, bg=self.colors['white'], relief='solid', bd=1)
        self.histogram_panel.grid(row=0, column=1, sticky='nsew', padx=(10, 0))

        hist_header = tk.Frame(self.histogram_panel, bg=self.colors['secondary'], height=40)
        hist_header.pack(fill=tk.X)
        hist_header.pack_propagate(False)

        tk.Label(hist_header,
                 text="Histogram",
                 font=('Segoe UI', 12, 'bold'),
                 fg=self.colors['white'],
                 bg=self.colors['secondary']).pack(pady=10, padx=15, anchor='w')

        self.histogram_frame = tk.Frame(self.histogram_panel, bg=self.colors['white'])
        self.histogram_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Placeholder for histogram
        hist_placeholder = tk.Label(self.histogram_frame,
                                    text="Histogram will appear here\n\nAnalysis → Show Histogram",
                                    font=('Segoe UI', 10),
                                    fg=self.colors['text_light'],
                                    bg=self.colors['white'])
        hist_placeholder.pack(expand=True)

    def add_log(self, message):
        """Add a message to the operation log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}\n"
        self.log_text.insert(tk.END, log_entry)
        self.log_text.see(tk.END)
        self.root.update()

    def open_image(self):
        """Open and load an image file"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.gif"),
                ("All files", "*.*")
            ]
        )

        if file_path:
            try:
                # Load image with PIL
                self.original_image = Image.open(file_path)

                # Load image with OpenCV for processing
                self.original_cv_image = cv2.imread(file_path)

                # Display the image
                self.display_image(self.original_image, self.original_canvas, 'original')

                file_size = os.path.getsize(file_path) / 1024  # KB
                filename = os.path.basename(file_path)

                # Update info label
                info_text = f"{self.original_image.size[0]} × {self.original_image.size[1]} pixels | {file_size:.1f} KB"
                self.original_info_label.config(text=info_text)

                self.add_log(f"Image loaded: {filename}")
                self.add_log(
                    f"Size: {self.original_image.size[0]}×{self.original_image.size[1]} pixels, {file_size:.1f}KB")

            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")
                self.add_log(f"ERROR: Failed to load image - {str(e)}")

    def display_image(self, image, canvas, image_type):
        """Display an image in the specified canvas widget"""
        if image:
            # Get canvas dimensions
            canvas.update()
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()

            # Use minimum dimensions if canvas not yet rendered
            if canvas_width < 100:
                canvas_width = 500
            if canvas_height < 100:
                canvas_height = 400

            # Calculate display size while maintaining aspect ratio
            img_width, img_height = image.size
            ratio = min(canvas_width / img_width, canvas_height / img_height)
            new_width = int(img_width * ratio * 0.95)  # 95% to add padding
            new_height = int(img_height * ratio * 0.95)

            # Resize image for display
            image_copy = image.copy()
            image_copy = image_copy.resize((new_width, new_height), Image.Resampling.LANCZOS)

            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(image_copy)

            # Clear canvas and display image
            canvas.delete('all')

            # Center the image
            x = canvas_width // 2
            y = canvas_height // 2
            canvas.create_image(x, y, image=photo, anchor='center')

            # Keep a reference to prevent garbage collection
            if image_type == 'original':
                self.original_photo = photo
            else:
                self.processed_photo = photo

    def apply_negative(self):
        """Apply negative transformation"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.add_log("Applying negative transformation...")

        try:
            # Apply negative using PIL
            self.processed_image = ImageOps.invert(self.original_image.convert('RGB'))

            # Update processed image in OpenCV format
            self.processed_cv_image = cv2.cvtColor(np.array(self.processed_image), cv2.COLOR_RGB2BGR)

            # Display processed image
            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            # Update info
            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

            self.add_log("Negative transformation completed successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply negative: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def show_brightness_controls(self):
        """Show brightness/contrast controls"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.add_log("Brightness/Contrast controls activated")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Title
        tk.Label(controls_inner, text="Brightness & Contrast",
                 font=('Segoe UI', 12, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 20))

        # Brightness control
        tk.Label(controls_inner, text="Brightness:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        bright_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        bright_frame.pack(fill=tk.X, pady=5)

        self.brightness_var = tk.DoubleVar(value=1.0)
        brightness_scale = tk.Scale(bright_frame, from_=0.1, to=3.0, resolution=0.1,
                                    orient=tk.HORIZONTAL, variable=self.brightness_var,
                                    command=self.update_brightness_contrast)
        brightness_scale.pack(fill=tk.X)

        tk.Label(bright_frame, textvariable=self.brightness_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Contrast control
        tk.Label(controls_inner, text="Contrast:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(15, 0))

        contrast_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        contrast_frame.pack(fill=tk.X, pady=5)

        self.contrast_var = tk.DoubleVar(value=1.0)
        contrast_scale = tk.Scale(contrast_frame, from_=0.1, to=3.0, resolution=0.1,
                                  orient=tk.HORIZONTAL, variable=self.contrast_var,
                                  command=self.update_brightness_contrast)
        contrast_scale.pack(fill=tk.X)

        tk.Label(contrast_frame, textvariable=self.contrast_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=20, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_brightness_contrast)
        apply_btn.pack(fill=tk.X, pady=2)

        reset_btn = tk.Button(btn_frame, text="Reset",
                              bg=self.colors['warning'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=lambda: [self.brightness_var.set(1.0), self.contrast_var.set(1.0)])
        reset_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

    def update_brightness_contrast(self, val=None):
        """Real-time preview of brightness/contrast changes"""
        if self.original_image and hasattr(self, 'brightness_var') and hasattr(self, 'contrast_var'):
            try:
                brightness = self.brightness_var.get()
                contrast = self.contrast_var.get()

                # Apply brightness and contrast
                enhancer_brightness = ImageEnhance.Brightness(self.original_image)
                temp_image = enhancer_brightness.enhance(brightness)

                enhancer_contrast = ImageEnhance.Contrast(temp_image)
                preview_image = enhancer_contrast.enhance(contrast)

                # Display preview
                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Preview error: {e}")

    def apply_brightness_contrast(self):
        """Apply brightness and contrast changes"""
        if hasattr(self, 'brightness_var') and hasattr(self, 'contrast_var'):
            brightness = self.brightness_var.get()
            contrast = self.contrast_var.get()

            self.add_log(f"Applying brightness: {brightness:.2f}, contrast: {contrast:.2f}")

            try:
                # Apply brightness and contrast
                enhancer_brightness = ImageEnhance.Brightness(self.original_image)
                temp_image = enhancer_brightness.enhance(brightness)

                enhancer_contrast = ImageEnhance.Contrast(temp_image)
                self.processed_image = enhancer_contrast.enhance(contrast)

                # Update processed image in OpenCV format
                self.processed_cv_image = cv2.cvtColor(np.array(self.processed_image), cv2.COLOR_RGB2BGR)

                # Display processed image
                self.display_image(self.processed_image, self.processed_canvas, 'processed')

                # Update info
                info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
                self.processed_info_label.config(text=info_text)

                self.add_log("Brightness/contrast adjustment completed successfully")

            except Exception as e:
                messagebox.showerror("Error", f"Failed to apply brightness/contrast: {str(e)}")
                self.add_log(f"ERROR: {str(e)}")

    def show_gamma_controls(self):
        """Show gamma correction controls"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.add_log("Gamma correction controls activated")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Title
        tk.Label(controls_inner, text="Gamma Correction",
                 font=('Segoe UI', 12, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 20))

        # Gamma control
        tk.Label(controls_inner, text="Gamma Value (γ):", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        gamma_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        gamma_frame.pack(fill=tk.X, pady=5)

        self.gamma_var = tk.DoubleVar(value=1.0)
        gamma_scale = tk.Scale(gamma_frame, from_=0.1, to=3.0, resolution=0.1,
                               orient=tk.HORIZONTAL, variable=self.gamma_var,
                               command=self.update_gamma)
        gamma_scale.pack(fill=tk.X)

        tk.Label(gamma_frame, textvariable=self.gamma_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Info
        info_frame = tk.Frame(controls_inner, bg='#e8f4f8', relief='solid', bd=1)
        info_frame.pack(fill=tk.X, pady=15)
        info_label = tk.Label(info_frame,
                              text="γ < 1.0: Brightens\nγ = 1.0: No change\nγ > 1.0: Darkens",
                              bg='#e8f4f8', font=('Segoe UI', 9), fg=self.colors['text'],
                              justify='left')
        info_label.pack(pady=10, padx=10)

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=20, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_gamma_correction)
        apply_btn.pack(fill=tk.X, pady=2)

        reset_btn = tk.Button(btn_frame, text="Reset",
                              bg=self.colors['warning'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=lambda: self.gamma_var.set(1.0))
        reset_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

    def update_gamma(self, val=None):
        """Real-time gamma correction preview"""
        if self.original_image and hasattr(self, 'gamma_var'):
            try:
                gamma = self.gamma_var.get()

                # Convert PIL to numpy array
                img_array = np.array(self.original_image)

                # Apply gamma correction
                gamma_corrected = np.power(img_array / 255.0, 1.0 / gamma) * 255.0
                gamma_corrected = gamma_corrected.astype(np.uint8)

                # Convert back to PIL
                preview_image = Image.fromarray(gamma_corrected)

                # Display preview
                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Gamma preview error: {e}")

    def apply_gamma_correction(self):
        """Apply gamma correction"""
        if hasattr(self, 'gamma_var'):
            gamma = self.gamma_var.get()
            self.add_log(f"Applying gamma correction: γ = {gamma:.2f}")

            try:
                # Convert PIL to numpy array
                img_array = np.array(self.original_image)

                # Apply gamma correction
                gamma_corrected = np.power(img_array / 255.0, 1.0 / gamma) * 255.0
                gamma_corrected = gamma_corrected.astype(np.uint8)

                # Convert back to PIL
                self.processed_image = Image.fromarray(gamma_corrected)

                # Update processed image in OpenCV format
                self.processed_cv_image = cv2.cvtColor(np.array(self.processed_image), cv2.COLOR_RGB2BGR)

                # Display processed image
                self.display_image(self.processed_image, self.processed_canvas, 'processed')

                # Update info
                info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
                self.processed_info_label.config(text=info_text)

                self.add_log("Gamma correction completed successfully")

            except Exception as e:
                messagebox.showerror("Error", f"Failed to apply gamma correction: {str(e)}")
                self.add_log(f"ERROR: {str(e)}")

    def show_power_law_controls(self):
        """Show power law transformation controls (Lab 2)"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.add_log("Power Law transformation controls activated (Lab 2)")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Title
        tk.Label(controls_inner, text="Power Law Transform",
                 font=('Segoe UI', 11, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 5))

        tk.Label(controls_inner, text="(Степенное преобразование)",
                 font=('Segoe UI', 9),
                 fg=self.colors['text_light'], bg=self.colors['white']).pack(pady=(0, 15))

        # Power value control
        tk.Label(controls_inner, text="Power (γ):", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        power_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        power_frame.pack(fill=tk.X, pady=5)

        self.power_var = tk.DoubleVar(value=1.0)
        power_scale = tk.Scale(power_frame, from_=0.1, to=5.0, resolution=0.1,
                               orient=tk.HORIZONTAL, variable=self.power_var,
                               command=self.update_power_law)
        power_scale.pack(fill=tk.X)

        tk.Label(power_frame, textvariable=self.power_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Constant c control
        tk.Label(controls_inner, text="Constant (c):", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(10, 0))

        c_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        c_frame.pack(fill=tk.X, pady=5)

        self.c_var = tk.DoubleVar(value=1.0)
        c_scale = tk.Scale(c_frame, from_=0.1, to=2.0, resolution=0.1,
                           orient=tk.HORIZONTAL, variable=self.c_var,
                           command=self.update_power_law)
        c_scale.pack(fill=tk.X)

        tk.Label(c_frame, textvariable=self.c_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Info
        info_frame = tk.Frame(controls_inner, bg='#e8f4f8', relief='solid', bd=1)
        info_frame.pack(fill=tk.X, pady=10)
        info_label = tk.Label(info_frame,
                              text="s = c × r^γ\n\nγ < 1: Brightens\nγ = 1: Linear\nγ > 1: Darkens",
                              bg='#e8f4f8', font=('Segoe UI', 8), fg=self.colors['text'],
                              justify='left')
        info_label.pack(pady=8, padx=8)

        # Preset buttons frame
        tk.Label(controls_inner, text="Quick Presets:", bg=self.colors['white'],
                 font=('Segoe UI', 9, 'bold'), anchor='w').pack(fill=tk.X, pady=(10, 5))

        preset_container = tk.Frame(controls_inner, bg=self.colors['white'])
        preset_container.pack(fill=tk.X)

        presets = [
            ("γ=0.4", 0.4, 1.0),
            ("γ=0.7", 0.7, 1.0),
            ("γ=1.0", 1.0, 1.0),
            ("γ=1.5", 1.5, 1.0),
            ("γ=2.5", 2.5, 1.0),
            ("γ=3.0", 3.0, 1.0)
        ]

        for i, (name, gamma, c) in enumerate(presets):
            row = i // 2
            col = i % 2
            btn = tk.Button(preset_container, text=name,
                            bg='#ecf0f1', fg=self.colors['text'],
                            font=('Segoe UI', 8),
                            pady=5, relief='raised', cursor='hand2',
                            command=lambda g=gamma, cv=c: self.set_power_preset(g, cv))
            btn.grid(row=row, column=col, sticky='ew', padx=2, pady=2)

        preset_container.grid_columnconfigure(0, weight=1)
        preset_container.grid_columnconfigure(1, weight=1)

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=15, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_power_law)
        apply_btn.pack(fill=tk.X, pady=2)

        reset_btn = tk.Button(btn_frame, text="Reset",
                              bg=self.colors['warning'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=lambda: [self.power_var.set(1.0), self.c_var.set(1.0)])
        reset_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

        # Initial preview
        self.update_power_law()

    def set_power_preset(self, gamma, c):
        """Set preset values for power law transformation"""
        self.power_var.set(gamma)
        self.c_var.set(c)
        self.update_power_law()

    def update_power_law(self, val=None):
        """Real-time power law transformation preview"""
        if self.original_image and hasattr(self, 'power_var') and hasattr(self, 'c_var'):
            try:
                gamma = self.power_var.get()
                c = self.c_var.get()

                # Convert PIL to numpy array
                img_array = np.array(self.original_image).astype(np.float32)

                # Normalize to [0, 1]
                img_normalized = img_array / 255.0

                # Apply power law transformation: s = c * r^gamma
                power_transformed = c * np.power(img_normalized, gamma)

                # Clip values to [0, 1] and scale back to [0, 255]
                power_transformed = np.clip(power_transformed, 0, 1) * 255.0
                power_transformed = power_transformed.astype(np.uint8)

                # Convert back to PIL
                preview_image = Image.fromarray(power_transformed)

                # Display preview
                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Power law preview error: {e}")

    def apply_power_law(self):
        """Apply power law transformation (Lab 2)"""
        if hasattr(self, 'power_var') and hasattr(self, 'c_var'):
            gamma = self.power_var.get()
            c = self.c_var.get()

            self.add_log(f"Applying Power Law transformation: s = {c:.2f} × r^{gamma:.2f}")

            try:
                # Convert PIL to numpy array
                img_array = np.array(self.original_image).astype(np.float32)

                # Normalize to [0, 1]
                img_normalized = img_array / 255.0

                # Apply power law transformation: s = c * r^gamma
                power_transformed = c * np.power(img_normalized, gamma)

                # Clip values to [0, 1] and scale back to [0, 255]
                power_transformed = np.clip(power_transformed, 0, 1) * 255.0
                power_transformed = power_transformed.astype(np.uint8)

                # Convert back to PIL
                self.processed_image = Image.fromarray(power_transformed)

                # Update processed image in OpenCV format
                self.processed_cv_image = cv2.cvtColor(np.array(self.processed_image), cv2.COLOR_RGB2BGR)

                # Display processed image
                self.display_image(self.processed_image, self.processed_canvas, 'processed')

                # Update info
                info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
                self.processed_info_label.config(text=info_text)

                # Calculate and log contrast enhancement
                original_std = np.std(np.array(self.original_image))
                processed_std = np.std(power_transformed)
                contrast_change = ((processed_std - original_std) / original_std) * 100

                self.add_log(f"Contrast change: {contrast_change:+.2f}%")
                self.add_log("Power Law transformation completed successfully (Lab 2)")

            except Exception as e:
                messagebox.showerror("Error", f"Failed to apply power law transformation: {str(e)}")
                self.add_log(f"ERROR: {str(e)}")

    def apply_logarithmic(self):
        """Apply logarithmic transformation"""
        if self.original_cv_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.add_log("Applying logarithmic transformation...")

        try:
            # Convert to grayscale for logarithmic transformation
            if len(self.original_cv_image.shape) == 3:
                gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = self.original_cv_image

            # Apply logarithmic transformation
            c = 255 / np.log(1 + np.max(gray))
            log_transformed = c * np.log(1 + gray.astype(np.float32))
            log_transformed = log_transformed.astype(np.uint8)

            # Convert back to PIL
            self.processed_image = Image.fromarray(log_transformed)
            self.processed_cv_image = cv2.cvtColor(log_transformed, cv2.COLOR_GRAY2BGR)

            # Display processed image
            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            # Update info
            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

            self.add_log("Logarithmic transformation completed successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply logarithmic transformation: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def show_gradient_controls(self, gradient_type='sobel'):
        """Show gradient sharpening controls (Lab 3)"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.current_gradient_type = gradient_type
        self.add_log(f"Gradient sharpening controls activated: {gradient_type.upper()} (Lab 3)")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Title
        gradient_names = {
            'sobel': 'Sobel Gradient',
            'prewitt': 'Prewitt Gradient',
            'roberts': 'Roberts Gradient'
        }

        tk.Label(controls_inner, text="Gradient Sharpening",
                 font=('Segoe UI', 11, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 5))

        tk.Label(controls_inner, text=f"Method: {gradient_names.get(gradient_type, 'Gradient')}",
                 font=('Segoe UI', 9),
                 fg=self.colors['text_light'], bg=self.colors['white']).pack(pady=(0, 15))

        # Gradient strength control
        tk.Label(controls_inner, text="Sharpening Strength:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        strength_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        strength_frame.pack(fill=tk.X, pady=5)

        self.gradient_strength_var = tk.DoubleVar(value=1.0)
        strength_scale = tk.Scale(strength_frame, from_=0.0, to=3.0, resolution=0.1,
                                  orient=tk.HORIZONTAL, variable=self.gradient_strength_var,
                                  command=self.update_gradient)
        strength_scale.pack(fill=tk.X)

        tk.Label(strength_frame, textvariable=self.gradient_strength_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Display mode selection
        tk.Label(controls_inner, text="Display Mode:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(10, 5))

        self.gradient_mode_var = tk.StringVar(value='sharpened')

        mode_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        mode_frame.pack(fill=tk.X)

        modes = [
            ('Sharpened Image', 'sharpened'),
            ('Gradient Only', 'gradient'),
            ('Enhanced Edges', 'enhanced')
        ]

        for text, value in modes:
            rb = tk.Radiobutton(mode_frame, text=text, variable=self.gradient_mode_var,
                                value=value, bg=self.colors['white'],
                                font=('Segoe UI', 9), command=self.update_gradient)
            rb.pack(anchor='w', pady=2)

        # Info
        info_frame = tk.Frame(controls_inner, bg='#e8f4f8', relief='solid', bd=1)
        info_frame.pack(fill=tk.X, pady=15)

        info_texts = {
            'sobel': "Sobel operator:\nComputes gradient using\n3×3 convolution kernels\nGood edge detection",
            'prewitt': "Prewitt operator:\nSimilar to Sobel but with\nequal weights\nFast edge detection",
            'roberts': "Roberts operator:\nUses 2×2 kernels\nDiagonal edge detection\nFast but noise-sensitive"
        }

        info_label = tk.Label(info_frame,
                              text=info_texts.get(gradient_type, "Gradient operator"),
                              bg='#e8f4f8', font=('Segoe UI', 8), fg=self.colors['text'],
                              justify='left')
        info_label.pack(pady=8, padx=8)

        # Preset buttons
        tk.Label(controls_inner, text="Quick Presets:", bg=self.colors['white'],
                 font=('Segoe UI', 9, 'bold'), anchor='w').pack(fill=tk.X, pady=(10, 5))

        preset_container = tk.Frame(controls_inner, bg=self.colors['white'])
        preset_container.pack(fill=tk.X)

        presets = [
            ("Subtle", 0.5),
            ("Normal", 1.0),
            ("Strong", 1.5),
            ("Very Strong", 2.5)
        ]

        for i, (name, strength) in enumerate(presets):
            row = i // 2
            col = i % 2
            btn = tk.Button(preset_container, text=name,
                            bg='#ecf0f1', fg=self.colors['text'],
                            font=('Segoe UI', 8),
                            pady=5, relief='raised', cursor='hand2',
                            command=lambda s=strength: self.gradient_strength_var.set(s))
            btn.grid(row=row, column=col, sticky='ew', padx=2, pady=2)

        preset_container.grid_columnconfigure(0, weight=1)
        preset_container.grid_columnconfigure(1, weight=1)

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=15, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply Sharpening",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_gradient_sharpening)
        apply_btn.pack(fill=tk.X, pady=2)

        reset_btn = tk.Button(btn_frame, text="Reset",
                              bg=self.colors['warning'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=lambda: [self.gradient_strength_var.set(1.0),
                                               self.gradient_mode_var.set('sharpened')])
        reset_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

        # Initial preview
        self.update_gradient()

    def update_gradient(self, val=None):
        """Real-time gradient preview"""
        if self.original_cv_image is not None and hasattr(self, 'gradient_strength_var'):
            try:
                strength = self.gradient_strength_var.get()
                mode = self.gradient_mode_var.get()
                gradient_type = self.current_gradient_type

                # Convert to grayscale
                if len(self.original_cv_image.shape) == 3:
                    gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)
                else:
                    gray = self.original_cv_image

                # Apply gradient operator
                if gradient_type == 'sobel':
                    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                elif gradient_type == 'prewitt':
                    # Prewitt kernels
                    kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
                    kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
                    grad_x = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
                    grad_y = cv2.filter2D(gray, cv2.CV_64F, kernel_y)
                elif gradient_type == 'roberts':
                    # Roberts cross kernels
                    kernel_x = np.array([[1, 0], [0, -1]], dtype=np.float32)
                    kernel_y = np.array([[0, 1], [-1, 0]], dtype=np.float32)
                    grad_x = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
                    grad_y = cv2.filter2D(gray, cv2.CV_64F, kernel_y)

                # Compute gradient magnitude
                gradient_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
                gradient_magnitude = np.clip(gradient_magnitude, 0, 255).astype(np.uint8)

                # Apply based on display mode
                if mode == 'gradient':
                    # Show gradient only
                    result = gradient_magnitude
                elif mode == 'enhanced':
                    # Enhanced edges (gradient with threshold)
                    _, result = cv2.threshold(gradient_magnitude, 50, 255, cv2.THRESH_BINARY)
                else:  # sharpened
                    # Add gradient to original image for sharpening
                    if len(self.original_cv_image.shape) == 3:
                        # Color image - convert gradient to 3 channels
                        gradient_3ch = cv2.cvtColor(gradient_magnitude, cv2.COLOR_GRAY2BGR)
                        sharpened = cv2.addWeighted(self.original_cv_image, 1.0,
                                                    gradient_3ch, strength, 0)
                        result = np.clip(sharpened, 0, 255).astype(np.uint8)
                        result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
                    else:
                        sharpened = cv2.addWeighted(gray, 1.0, gradient_magnitude, strength, 0)
                        result = np.clip(sharpened, 0, 255).astype(np.uint8)

                # Convert to PIL and display
                if len(result.shape) == 2:
                    preview_image = Image.fromarray(result)
                else:
                    preview_image = Image.fromarray(result)

                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Gradient preview error: {e}")

    def apply_gradient_sharpening(self):
        """Apply gradient sharpening (Lab 3)"""
        if not hasattr(self, 'gradient_strength_var'):
            return

        strength = self.gradient_strength_var.get()
        mode = self.gradient_mode_var.get()
        gradient_type = self.current_gradient_type

        self.add_log(f"Applying {gradient_type.upper()} gradient sharpening (strength: {strength:.1f}, mode: {mode})")

        try:
            # Convert to grayscale
            if len(self.original_cv_image.shape) == 3:
                gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = self.original_cv_image

            # Apply gradient operator
            if gradient_type == 'sobel':
                grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            elif gradient_type == 'prewitt':
                kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
                kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
                grad_x = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
                grad_y = cv2.filter2D(gray, cv2.CV_64F, kernel_y)
            elif gradient_type == 'roberts':
                kernel_x = np.array([[1, 0], [0, -1]], dtype=np.float32)
                kernel_y = np.array([[0, 1], [-1, 0]], dtype=np.float32)
                grad_x = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
                grad_y = cv2.filter2D(gray, cv2.CV_64F, kernel_y)

            # Compute gradient magnitude
            gradient_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
            gradient_magnitude = np.clip(gradient_magnitude, 0, 255).astype(np.uint8)

            # Apply based on display mode
            if mode == 'gradient':
                result = gradient_magnitude
                result_cv = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            elif mode == 'enhanced':
                _, result = cv2.threshold(gradient_magnitude, 50, 255, cv2.THRESH_BINARY)
                result_cv = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            else:  # sharpened
                if len(self.original_cv_image.shape) == 3:
                    gradient_3ch = cv2.cvtColor(gradient_magnitude, cv2.COLOR_GRAY2BGR)
                    sharpened = cv2.addWeighted(self.original_cv_image, 1.0,
                                                gradient_3ch, strength, 0)
                    result_cv = np.clip(sharpened, 0, 255).astype(np.uint8)
                    result = cv2.cvtColor(result_cv, cv2.COLOR_BGR2RGB)
                else:
                    sharpened = cv2.addWeighted(gray, 1.0, gradient_magnitude, strength, 0)
                    result = np.clip(sharpened, 0, 255).astype(np.uint8)
                    result_cv = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

            # Convert to PIL
            if len(result.shape) == 2:
                self.processed_image = Image.fromarray(result)
            else:
                self.processed_image = Image.fromarray(result)

            self.processed_cv_image = result_cv

            # Display processed image
            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            # Update info
            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

            # Calculate contrast enhancement
            original_std = np.std(gray)
            if mode == 'gradient' or mode == 'enhanced':
                processed_std = np.std(gradient_magnitude)
            else:
                processed_gray = cv2.cvtColor(result_cv, cv2.COLOR_BGR2GRAY) if len(result_cv.shape) == 3 else result
                processed_std = np.std(processed_gray)

            contrast_change = ((processed_std - original_std) / original_std) * 100

            self.add_log(f"Gradient magnitude range: 0-255")
            self.add_log(f"Contrast change: {contrast_change:+.2f}%")
            self.add_log(f"Gradient sharpening completed successfully (Lab 3)")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply gradient sharpening: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def show_laplacian_controls(self):
        """Show Laplacian sharpening controls"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.add_log("Laplacian sharpening controls activated")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        tk.Label(controls_inner, text="Laplacian Sharpening",
                 font=('Segoe UI', 11, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 15))

        # Strength control
        tk.Label(controls_inner, text="Sharpening Strength:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        strength_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        strength_frame.pack(fill=tk.X, pady=5)

        self.laplacian_strength_var = tk.DoubleVar(value=1.0)
        strength_scale = tk.Scale(strength_frame, from_=0.0, to=3.0, resolution=0.1,
                                  orient=tk.HORIZONTAL, variable=self.laplacian_strength_var,
                                  command=self.update_laplacian)
        strength_scale.pack(fill=tk.X)

        tk.Label(strength_frame, textvariable=self.laplacian_strength_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Info
        info_frame = tk.Frame(controls_inner, bg='#e8f4f8', relief='solid', bd=1)
        info_frame.pack(fill=tk.X, pady=15)
        info_label = tk.Label(info_frame,
                              text="Laplacian operator:\nSecond derivative operator\nDetects edges and details\nEnhances fine structures",
                              bg='#e8f4f8', font=('Segoe UI', 8), fg=self.colors['text'],
                              justify='left')
        info_label.pack(pady=8, padx=8)

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=15, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_laplacian)
        apply_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

        self.update_laplacian()

    def update_laplacian(self, val=None):
        """Real-time Laplacian preview"""
        if self.original_cv_image is not None and hasattr(self, 'laplacian_strength_var'):
            try:
                strength = self.laplacian_strength_var.get()

                # Convert to grayscale
                if len(self.original_cv_image.shape) == 3:
                    gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)
                else:
                    gray = self.original_cv_image

                # Apply Laplacian
                laplacian = cv2.Laplacian(gray, cv2.CV_64F)
                laplacian = np.absolute(laplacian)
                laplacian = np.clip(laplacian, 0, 255).astype(np.uint8)

                # Add to original for sharpening
                if len(self.original_cv_image.shape) == 3:
                    laplacian_3ch = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2BGR)
                    sharpened = cv2.addWeighted(self.original_cv_image, 1.0, laplacian_3ch, strength, 0)
                    result = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)
                else:
                    sharpened = cv2.addWeighted(gray, 1.0, laplacian, strength, 0)
                    result = sharpened

                result = np.clip(result, 0, 255).astype(np.uint8)
                preview_image = Image.fromarray(result)
                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Laplacian preview error: {e}")

    def apply_laplacian(self):
        """Apply Laplacian sharpening"""
        if not hasattr(self, 'laplacian_strength_var'):
            return

        strength = self.laplacian_strength_var.get()
        self.add_log(f"Applying Laplacian sharpening (strength: {strength:.1f})")

        try:
            # Convert to grayscale
            if len(self.original_cv_image.shape) == 3:
                gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = self.original_cv_image

            # Apply Laplacian
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            laplacian = np.absolute(laplacian)
            laplacian = np.clip(laplacian, 0, 255).astype(np.uint8)

            # Add to original for sharpening
            if len(self.original_cv_image.shape) == 3:
                laplacian_3ch = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2BGR)
                sharpened = cv2.addWeighted(self.original_cv_image, 1.0, laplacian_3ch, strength, 0)
                result_cv = np.clip(sharpened, 0, 255).astype(np.uint8)
                result = cv2.cvtColor(result_cv, cv2.COLOR_BGR2RGB)
            else:
                sharpened = cv2.addWeighted(gray, 1.0, laplacian, strength, 0)
                result = np.clip(sharpened, 0, 255).astype(np.uint8)
                result_cv = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

            self.processed_image = Image.fromarray(result)
            self.processed_cv_image = result_cv

            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

            self.add_log("Laplacian sharpening completed successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply Laplacian: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def show_unsharp_controls(self):
        """Show unsharp masking controls"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.add_log("Unsharp masking controls activated")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        tk.Label(controls_inner, text="Unsharp Masking",
                 font=('Segoe UI', 11, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 15))

        # Amount control
        tk.Label(controls_inner, text="Amount:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        amount_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        amount_frame.pack(fill=tk.X, pady=5)

        self.unsharp_amount_var = tk.DoubleVar(value=1.5)
        amount_scale = tk.Scale(amount_frame, from_=0.0, to=3.0, resolution=0.1,
                                orient=tk.HORIZONTAL, variable=self.unsharp_amount_var,
                                command=self.update_unsharp)
        amount_scale.pack(fill=tk.X)

        tk.Label(amount_frame, textvariable=self.unsharp_amount_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Radius control
        tk.Label(controls_inner, text="Radius:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(10, 0))

        radius_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        radius_frame.pack(fill=tk.X, pady=5)

        self.unsharp_radius_var = tk.IntVar(value=3)
        radius_scale = tk.Scale(radius_frame, from_=1, to=15, resolution=2,
                                orient=tk.HORIZONTAL, variable=self.unsharp_radius_var,
                                command=self.update_unsharp)
        radius_scale.pack(fill=tk.X)

        tk.Label(radius_frame, textvariable=self.unsharp_radius_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Info
        info_frame = tk.Frame(controls_inner, bg='#e8f4f8', relief='solid', bd=1)
        info_frame.pack(fill=tk.X, pady=15)
        info_label = tk.Label(info_frame,
                              text="Unsharp masking:\nBlur → Subtract → Add back\nEnhances edges and details",
                              bg='#e8f4f8', font=('Segoe UI', 8), fg=self.colors['text'],
                              justify='left')
        info_label.pack(pady=8, padx=8)

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=15, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_unsharp)
        apply_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

        self.update_unsharp()

    def update_unsharp(self, val=None):
        """Real-time unsharp masking preview"""
        if self.original_cv_image is not None and hasattr(self, 'unsharp_amount_var'):
            try:
                amount = self.unsharp_amount_var.get()
                radius = self.unsharp_radius_var.get()

                # Ensure radius is odd
                if radius % 2 == 0:
                    radius += 1

                # Apply Gaussian blur
                blurred = cv2.GaussianBlur(self.original_cv_image, (radius, radius), 0)

                # Create unsharp mask
                unsharp = cv2.addWeighted(self.original_cv_image, 1.0 + amount, blurred, -amount, 0)
                result = np.clip(unsharp, 0, 255).astype(np.uint8)

                # Convert to RGB for display
                if len(result.shape) == 3:
                    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
                else:
                    result_rgb = result

                preview_image = Image.fromarray(result_rgb)
                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Unsharp preview error: {e}")

    def apply_unsharp(self):
        """Apply unsharp masking"""
        if not hasattr(self, 'unsharp_amount_var'):
            return

        amount = self.unsharp_amount_var.get()
        radius = self.unsharp_radius_var.get()

        self.add_log(f"Applying unsharp masking (amount: {amount:.1f}, radius: {radius})")

        try:
            # Ensure radius is odd
            if radius % 2 == 0:
                radius += 1

            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(self.original_cv_image, (radius, radius), 0)

            # Create unsharp mask
            unsharp = cv2.addWeighted(self.original_cv_image, 1.0 + amount, blurred, -amount, 0)
            result_cv = np.clip(unsharp, 0, 255).astype(np.uint8)

            # Convert to RGB for PIL
            if len(result_cv.shape) == 3:
                result_rgb = cv2.cvtColor(result_cv, cv2.COLOR_BGR2RGB)
            else:
                result_rgb = result_cv

            self.processed_image = Image.fromarray(result_rgb)
            self.processed_cv_image = result_cv

            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

            self.add_log("Unsharp masking completed successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply unsharp masking: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def apply_median_filter(self):
        """Show median filter controls"""
        if self.original_cv_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.add_log("Median filter controls activated")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        tk.Label(controls_inner, text="Median Filter",
                 font=('Segoe UI', 11, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 15))

        # Kernel size control
        tk.Label(controls_inner, text="Kernel Size:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        kernel_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        kernel_frame.pack(fill=tk.X, pady=5)

        self.median_kernel_var = tk.IntVar(value=5)
        kernel_scale = tk.Scale(kernel_frame, from_=3, to=15, resolution=2,
                                orient=tk.HORIZONTAL, variable=self.median_kernel_var,
                                command=self.update_median_filter)
        kernel_scale.pack(fill=tk.X)

        tk.Label(kernel_frame, textvariable=self.median_kernel_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Info
        info_frame = tk.Frame(controls_inner, bg='#e8f4f8', relief='solid', bd=1)
        info_frame.pack(fill=tk.X, pady=15)
        info_label = tk.Label(info_frame,
                              text="Median filter:\nRemoves salt & pepper noise\nPreserves edges\nNon-linear filter",
                              bg='#e8f4f8', font=('Segoe UI', 8), fg=self.colors['text'],
                              justify='left')
        info_label.pack(pady=8, padx=8)

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=15, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply Filter",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_median_filter_final)
        apply_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

        self.update_median_filter()

    def update_median_filter(self, val=None):
        """Real-time median filter preview"""
        if self.original_cv_image is not None and hasattr(self, 'median_kernel_var'):
            try:
                kernel_size = self.median_kernel_var.get()

                # Ensure kernel size is odd
                if kernel_size % 2 == 0:
                    kernel_size += 1

                # Apply median filter
                filtered = cv2.medianBlur(self.original_cv_image, kernel_size)

                # Convert BGR to RGB
                filtered_rgb = cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB)

                # Convert to PIL
                preview_image = Image.fromarray(filtered_rgb)

                # Display preview
                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Median filter preview error: {e}")

    def apply_median_filter_final(self):
        """Apply median filter"""
        if not hasattr(self, 'median_kernel_var'):
            return

        kernel_size = self.median_kernel_var.get()

        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1

        self.add_log(f"Applying median filter (kernel size: {kernel_size})...")

        try:
            # Apply median filter
            filtered = cv2.medianBlur(self.original_cv_image, kernel_size)

            # Convert BGR to RGB
            filtered_rgb = cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB)

            # Convert to PIL
            self.processed_image = Image.fromarray(filtered_rgb)
            self.processed_cv_image = filtered

            # Display processed image
            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            # Update info
            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

            self.add_log("Median filter applied successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply median filter: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def apply_gaussian_blur(self):
        """Show Gaussian blur controls"""
        if self.original_cv_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.add_log("Gaussian blur controls activated")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        tk.Label(controls_inner, text="Gaussian Blur",
                 font=('Segoe UI', 11, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 15))

        # Kernel size control
        tk.Label(controls_inner, text="Kernel Size:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        kernel_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        kernel_frame.pack(fill=tk.X, pady=5)

        self.gaussian_kernel_var = tk.IntVar(value=15)
        kernel_scale = tk.Scale(kernel_frame, from_=3, to=31, resolution=2,
                                orient=tk.HORIZONTAL, variable=self.gaussian_kernel_var,
                                command=self.update_gaussian_blur)
        kernel_scale.pack(fill=tk.X)

        tk.Label(kernel_frame, textvariable=self.gaussian_kernel_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Sigma control
        tk.Label(controls_inner, text="Sigma (σ):", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(10, 0))

        sigma_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        sigma_frame.pack(fill=tk.X, pady=5)

        self.gaussian_sigma_var = tk.DoubleVar(value=0)
        sigma_scale = tk.Scale(sigma_frame, from_=0, to=10, resolution=0.5,
                               orient=tk.HORIZONTAL, variable=self.gaussian_sigma_var,
                               command=self.update_gaussian_blur)
        sigma_scale.pack(fill=tk.X)

        tk.Label(sigma_frame, textvariable=self.gaussian_sigma_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Info
        info_frame = tk.Frame(controls_inner, bg='#e8f4f8', relief='solid', bd=1)
        info_frame.pack(fill=tk.X, pady=15)
        info_label = tk.Label(info_frame,
                              text="Gaussian blur:\nSmooths images\nReduces noise\nσ=0: Auto calculate",
                              bg='#e8f4f8', font=('Segoe UI', 8), fg=self.colors['text'],
                              justify='left')
        info_label.pack(pady=8, padx=8)

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=15, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply Filter",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_gaussian_blur_final)
        apply_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

        self.update_gaussian_blur()

    def update_gaussian_blur(self, val=None):
        """Real-time Gaussian blur preview"""
        if self.original_cv_image is not None and hasattr(self, 'gaussian_kernel_var'):
            try:
                kernel_size = self.gaussian_kernel_var.get()
                sigma = self.gaussian_sigma_var.get()

                # Ensure kernel size is odd
                if kernel_size % 2 == 0:
                    kernel_size += 1

                # Apply Gaussian blur
                blurred = cv2.GaussianBlur(self.original_cv_image, (kernel_size, kernel_size), sigma)

                # Convert BGR to RGB
                blurred_rgb = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)

                # Convert to PIL
                preview_image = Image.fromarray(blurred_rgb)

                # Display preview
                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Gaussian blur preview error: {e}")

    def apply_gaussian_blur_final(self):
        """Apply Gaussian blur"""
        if not hasattr(self, 'gaussian_kernel_var'):
            return

        kernel_size = self.gaussian_kernel_var.get()
        sigma = self.gaussian_sigma_var.get()

        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1

        self.add_log(f"Applying Gaussian blur (kernel: {kernel_size}×{kernel_size}, σ={sigma})...")

        try:
            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(self.original_cv_image, (kernel_size, kernel_size), sigma)

            # Convert BGR to RGB
            blurred_rgb = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)

            # Convert to PIL
            self.processed_image = Image.fromarray(blurred_rgb)
            self.processed_cv_image = blurred

            # Display processed image
            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            # Update info
            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

            self.add_log("Gaussian blur applied successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply Gaussian blur: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def apply_sharpen(self):
        """Show sharpen filter controls"""
        if self.original_cv_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.add_log("Sharpen filter controls activated")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        tk.Label(controls_inner, text="Sharpen Filter",
                 font=('Segoe UI', 11, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 15))

        # Strength control
        tk.Label(controls_inner, text="Strength:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        strength_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        strength_frame.pack(fill=tk.X, pady=5)

        self.sharpen_strength_var = tk.DoubleVar(value=1.0)
        strength_scale = tk.Scale(strength_frame, from_=0.1, to=3.0, resolution=0.1,
                                  orient=tk.HORIZONTAL, variable=self.sharpen_strength_var,
                                  command=self.update_sharpen)
        strength_scale.pack(fill=tk.X)

        tk.Label(strength_frame, textvariable=self.sharpen_strength_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Info
        info_frame = tk.Frame(controls_inner, bg='#e8f4f8', relief='solid', bd=1)
        info_frame.pack(fill=tk.X, pady=15)
        info_label = tk.Label(info_frame,
                              text="Sharpen filter:\nEnhances edges\nIncreases detail\nUses convolution kernel",
                              bg='#e8f4f8', font=('Segoe UI', 8), fg=self.colors['text'],
                              justify='left')
        info_label.pack(pady=8, padx=8)

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=15, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply Filter",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_sharpen_final)
        apply_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

        self.update_sharpen()

    def update_sharpen(self, val=None):
        """Real-time sharpen preview"""
        if self.original_cv_image is not None and hasattr(self, 'sharpen_strength_var'):
            try:
                strength = self.sharpen_strength_var.get()

                # Define sharpening kernel with adjustable strength
                kernel = np.array([[-1, -1, -1],
                                   [-1, 8 + strength, -1],
                                   [-1, -1, -1]])

                # Apply sharpening filter
                sharpened = cv2.filter2D(self.original_cv_image, -1, kernel)

                # Convert BGR to RGB
                sharpened_rgb = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)

                # Convert to PIL
                preview_image = Image.fromarray(sharpened_rgb)

                # Display preview
                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Sharpen preview error: {e}")

    def apply_sharpen_final(self):
        """Apply sharpening filter"""
        if not hasattr(self, 'sharpen_strength_var'):
            return

        strength = self.sharpen_strength_var.get()

        self.add_log(f"Applying sharpen filter (strength: {strength:.1f})...")

        try:
            # Define sharpening kernel with adjustable strength
            kernel = np.array([[-1, -1, -1],
                               [-1, 8 + strength, -1],
                               [-1, -1, -1]])

            # Apply sharpening filter
            sharpened = cv2.filter2D(self.original_cv_image, -1, kernel)

            # Convert BGR to RGB
            sharpened_rgb = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)

            # Convert to PIL
            self.processed_image = Image.fromarray(sharpened_rgb)
            self.processed_cv_image = sharpened

            # Display processed image
            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            # Update info
            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

            self.add_log("Sharpen filter applied successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply sharpen filter: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def apply_edge_detection(self):
        """Show edge detection controls"""
        if self.original_cv_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.add_log("Edge detection controls activated")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        tk.Label(controls_inner, text="Edge Detection (Canny)",
                 font=('Segoe UI', 11, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 15))

        # Lower threshold control
        tk.Label(controls_inner, text="Lower Threshold:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        lower_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        lower_frame.pack(fill=tk.X, pady=5)

        self.edge_lower_var = tk.IntVar(value=100)
        lower_scale = tk.Scale(lower_frame, from_=0, to=255,
                               orient=tk.HORIZONTAL, variable=self.edge_lower_var,
                               command=self.update_edge_detection)
        lower_scale.pack(fill=tk.X)

        tk.Label(lower_frame, textvariable=self.edge_lower_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Upper threshold control
        tk.Label(controls_inner, text="Upper Threshold:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(10, 0))

        upper_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        upper_frame.pack(fill=tk.X, pady=5)

        self.edge_upper_var = tk.IntVar(value=200)
        upper_scale = tk.Scale(upper_frame, from_=0, to=255,
                               orient=tk.HORIZONTAL, variable=self.edge_upper_var,
                               command=self.update_edge_detection)
        upper_scale.pack(fill=tk.X)

        tk.Label(upper_frame, textvariable=self.edge_upper_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Info
        info_frame = tk.Frame(controls_inner, bg='#e8f4f8', relief='solid', bd=1)
        info_frame.pack(fill=tk.X, pady=15)
        info_label = tk.Label(info_frame,
                              text="Canny edge detection:\nMulti-stage algorithm\nUpper threshold: strong edges\nLower threshold: weak edges",
                              bg='#e8f4f8', font=('Segoe UI', 8), fg=self.colors['text'],
                              justify='left')
        info_label.pack(pady=8, padx=8)

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=15, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply Detection",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_edge_detection_final)
        apply_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

        self.update_edge_detection()

    def update_edge_detection(self, val=None):
        """Real-time edge detection preview"""
        if self.original_cv_image is not None and hasattr(self, 'edge_lower_var'):
            try:
                lower = self.edge_lower_var.get()
                upper = self.edge_upper_var.get()

                # Convert to grayscale
                gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)

                # Apply Canny edge detection
                edges = cv2.Canny(gray, lower, upper)

                # Convert to PIL
                preview_image = Image.fromarray(edges)

                # Display preview
                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Edge detection preview error: {e}")

    def apply_edge_detection_final(self):
        """Apply edge detection"""
        if not hasattr(self, 'edge_lower_var'):
            return

        lower = self.edge_lower_var.get()
        upper = self.edge_upper_var.get()

        self.add_log(f"Applying Canny edge detection (thresholds: {lower}, {upper})...")

        try:
            # Convert to grayscale
            gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)

            # Apply Canny edge detection
            edges = cv2.Canny(gray, lower, upper)

            # Convert to PIL
            self.processed_image = Image.fromarray(edges)
            self.processed_cv_image = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

            # Display processed image
            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            # Update info
            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

            self.add_log("Edge detection completed successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply edge detection: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def show_threshold_controls(self):
        """Show threshold controls"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.clear_controls()
        self.add_log("Threshold controls activated")

        controls_inner = tk.Frame(self.controls_frame, bg=self.colors['white'])
        controls_inner.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Title
        tk.Label(controls_inner, text="Binary Threshold",
                 font=('Segoe UI', 12, 'bold'),
                 fg=self.colors['text'], bg=self.colors['white']).pack(pady=(0, 20))

        # Threshold control
        tk.Label(controls_inner, text="Threshold Value:", bg=self.colors['white'],
                 font=('Segoe UI', 10, 'bold'), anchor='w').pack(fill=tk.X, pady=(5, 0))

        threshold_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        threshold_frame.pack(fill=tk.X, pady=5)

        self.threshold_var = tk.IntVar(value=127)
        threshold_scale = tk.Scale(threshold_frame, from_=0, to=255,
                                   orient=tk.HORIZONTAL, variable=self.threshold_var,
                                   command=self.update_threshold)
        threshold_scale.pack(fill=tk.X)

        tk.Label(threshold_frame, textvariable=self.threshold_var, bg=self.colors['white'],
                 font=('Segoe UI', 9)).pack()

        # Buttons
        btn_frame = tk.Frame(controls_inner, bg=self.colors['white'])
        btn_frame.pack(pady=20, fill=tk.X)

        apply_btn = tk.Button(btn_frame, text="Apply Threshold",
                              bg=self.colors['success'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.apply_threshold)
        apply_btn.pack(fill=tk.X, pady=2)

        reset_btn = tk.Button(btn_frame, text="Reset",
                              bg=self.colors['warning'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=lambda: self.threshold_var.set(127))
        reset_btn.pack(fill=tk.X, pady=2)

        close_btn = tk.Button(btn_frame, text="Close",
                              bg=self.colors['text_light'], fg=self.colors['white'],
                              font=('Segoe UI', 10, 'bold'),
                              pady=8, relief='flat', cursor='hand2',
                              command=self.clear_controls)
        close_btn.pack(fill=tk.X, pady=2)

    def update_threshold(self, val=None):
        """Real-time threshold preview"""
        if self.original_cv_image is not None and hasattr(self, 'threshold_var'):
            try:
                threshold_val = self.threshold_var.get()

                # Convert to grayscale
                gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)

                # Apply threshold
                _, thresh = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)

                # Convert to PIL
                preview_image = Image.fromarray(thresh)

                # Display preview
                self.display_image(preview_image, self.processed_canvas, 'processed')

            except Exception as e:
                print(f"Threshold preview error: {e}")

    def apply_threshold(self):
        """Apply threshold"""
        if hasattr(self, 'threshold_var'):
            threshold_val = self.threshold_var.get()
            self.add_log(f"Applying binary threshold: {threshold_val}")

            try:
                # Convert to grayscale
                gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)

                # Apply threshold
                _, thresh = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY)

                # Convert to PIL
                self.processed_image = Image.fromarray(thresh)
                self.processed_cv_image = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

                # Display processed image
                self.display_image(self.processed_image, self.processed_canvas, 'processed')

                # Update info
                info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
                self.processed_info_label.config(text=info_text)

                self.add_log("Threshold applied successfully")

            except Exception as e:
                messagebox.showerror("Error", f"Failed to apply threshold: {str(e)}")
                self.add_log(f"ERROR: {str(e)}")

    def apply_morphology(self, operation):
        """Apply morphological operations"""
        if self.original_cv_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        operations = {
            'erosion': 'Erosion',
            'dilation': 'Dilation',
            'opening': 'Opening',
            'closing': 'Closing'
        }

        self.add_log(f"Applying {operations[operation]}...")

        try:
            # Convert to grayscale and threshold
            gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

            # Define kernel
            kernel = np.ones((5, 5), np.uint8)

            # Apply morphological operation
            if operation == 'erosion':
                result = cv2.erode(binary, kernel, iterations=1)
            elif operation == 'dilation':
                result = cv2.dilate(binary, kernel, iterations=1)
            elif operation == 'opening':
                result = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            elif operation == 'closing':
                result = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

            # Convert to PIL
            self.processed_image = Image.fromarray(result)
            self.processed_cv_image = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

            # Display processed image
            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            # Update info
            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

            self.add_log(f"{operations[operation]} completed successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply morphology: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def show_histogram(self):
        """Display histogram of the image"""
        if self.original_cv_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.add_log("Generating histogram...")

        try:
            # Clear previous histogram
            for widget in self.histogram_frame.winfo_children():
                widget.destroy()

            # Create figure with smaller size for the panel
            fig, ax = plt.subplots(figsize=(4, 3), dpi=80)
            fig.patch.set_facecolor('white')

            # Calculate histogram
            if len(self.original_cv_image.shape) == 3:
                # Color image - show RGB histograms
                colors = ('b', 'g', 'r')
                labels = ('Blue', 'Green', 'Red')
                for i, (color, label) in enumerate(zip(colors, labels)):
                    hist = cv2.calcHist([self.original_cv_image], [i], None, [256], [0, 256])
                    ax.plot(hist, color=color, label=label, linewidth=1.5, alpha=0.7)
                ax.legend(loc='upper right', fontsize=8)
            else:
                # Grayscale image
                hist = cv2.calcHist([self.original_cv_image], [0], None, [256], [0, 256])
                ax.plot(hist, color='black', linewidth=1.5)

            ax.set_xlabel('Intensity', fontsize=9)
            ax.set_ylabel('Frequency', fontsize=9)
            ax.set_title('Image Histogram', fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3, linewidth=0.5)
            ax.tick_params(labelsize=8)

            # Tight layout to maximize space usage
            plt.tight_layout()

            # Embed in tkinter
            canvas = FigureCanvasTkAgg(fig, master=self.histogram_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            self.add_log("Histogram generated successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate histogram: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def calculate_statistics(self):
        """Calculate and display image statistics"""
        if self.original_cv_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.add_log("Calculating image statistics...")

        try:
            # Convert to grayscale for statistics
            if len(self.original_cv_image.shape) == 3:
                gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = self.original_cv_image

            # Calculate statistics
            mean_val = np.mean(gray)
            std_val = np.std(gray)
            min_val = np.min(gray)
            max_val = np.max(gray)
            median_val = np.median(gray)

            # Calculate entropy
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = hist / hist.sum()
            hist = hist[hist > 0]
            entropy = -np.sum(hist * np.log2(hist))

            # Display statistics
            self.add_log("Image Statistics:")
            self.add_log(f"  Mean intensity: {mean_val:.2f}")
            self.add_log(f"  Median intensity: {median_val:.2f}")
            self.add_log(f"  Standard deviation: {std_val:.2f}")
            self.add_log(f"  Min value: {min_val}")
            self.add_log(f"  Max value: {max_val}")
            self.add_log(f"  Entropy: {entropy:.2f} bits")
            self.add_log("Statistics calculation completed successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to calculate statistics: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def detect_features(self):
        """Detect features in the image"""
        if self.original_cv_image is None:
            messagebox.showwarning("Warning", "Please load an image first")
            return

        self.add_log("Detecting features...")

        try:
            # Convert to grayscale
            gray = cv2.cvtColor(self.original_cv_image, cv2.COLOR_BGR2GRAY)

            # Detect corners using Harris corner detector
            corners = cv2.cornerHarris(gray, 2, 3, 0.04)
            corner_count = np.sum(corners > 0.01 * corners.max())

            # Detect edges using Canny
            edges = cv2.Canny(gray, 100, 200)
            edge_count = np.count_nonzero(edges)

            # Simple blob detection using thresholding
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            blob_count = len(contours)

            # Display results
            self.add_log("Features detected:")
            self.add_log(f"  Corner points: {int(corner_count)}")
            self.add_log(f"  Edge pixels: {edge_count}")
            self.add_log(f"  Blobs/Contours: {blob_count}")
            self.add_log("Feature detection completed successfully")

            # Draw detected features on image
            result_image = self.original_cv_image.copy()

            # Mark corners in red
            result_image[corners > 0.01 * corners.max()] = [0, 0, 255]

            # Convert BGR to RGB
            result_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)

            # Convert to PIL and display
            self.processed_image = Image.fromarray(result_rgb)
            self.processed_cv_image = result_image
            self.display_image(self.processed_image, self.processed_canvas, 'processed')

            # Update info
            info_text = f"{self.processed_image.size[0]} × {self.processed_image.size[1]} pixels"
            self.processed_info_label.config(text=info_text)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to detect features: {str(e)}")
            self.add_log(f"ERROR: {str(e)}")

    def save_image(self):
        """Save the processed image"""
        if self.processed_image is None:
            messagebox.showwarning("Warning", "No processed image to save")
            self.add_log("ERROR: No processed image to save")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG files", "*.png"),
                ("JPEG files", "*.jpg"),
                ("BMP files", "*.bmp"),
                ("All files", "*.*")
            ]
        )

        if file_path:
            try:
                self.processed_image.save(file_path)
                filename = os.path.basename(file_path)
                self.add_log(f"Image saved successfully: {filename}")
                messagebox.showinfo("Success", f"Image saved as {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")
                self.add_log(f"ERROR: Failed to save image - {str(e)}")

    def export_results(self):
        """Export processing results to a text file"""
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("=" * 70 + "\n")
                    f.write("IMAGE PROCESSING LABORATORY - OPERATION LOG\n")
                    f.write("=" * 70 + "\n\n")
                    f.write(f"Export Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                    f.write("OPERATION LOG:\n")
                    f.write("-" * 70 + "\n")
                    f.write(self.log_text.get('1.0', tk.END))
                    f.write("\n" + "=" * 70 + "\n")

                filename = os.path.basename(file_path)
                self.add_log(f"Results exported successfully: {filename}")
                messagebox.showinfo("Success", f"Results exported as {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export results: {str(e)}")
                self.add_log(f"ERROR: Failed to export results - {str(e)}")

    def clear_controls(self):
        """Clear and hide the controls frame"""
        for widget in self.controls_frame.winfo_children():
            widget.destroy()


def main():
    """Main function to run the application"""
    root = tk.Tk()
    app = ImageProcessingLab(root)

    # Center window on screen
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')

    root.mainloop()


if __name__ == "__main__":
    main()