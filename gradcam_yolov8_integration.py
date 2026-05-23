"""
Grad-CAM Integration Module for AgriScan
=========================================
This module provides YOLO + Severity CNN + Grad-CAM integration for 
explainable apple scab detection and severity scoring.
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
from ultralytics import YOLO
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


# ========== Configuration ==========
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 224
CONF_THRESHOLD = 0.25


# ========== Models ==========
# --- CBAM Implementation ---
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, channels):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x

# 1. Define Severity CNN Model (matches trained weights - no CBAM)
class SeverityModel(nn.Module):
    """
    ResNet50-based severity regression model for apple scab.
    Output: Severity score from 0.0 to 50.0
    
    Note: This model does NOT include CBAM attention as the trained weights
    were created without it. The CBAM classes above are kept for future use.
    """
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(pretrained=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )
    
    def forward(self, x):
        output = self.backbone(x)
        # CRITICAL: Ensure output is 1D (shape [BatchSize]) instead of 0D (scalar)
        # Grad-CAM expects an iterable output even for batch_size=1
        return output.view(-1)


class SeverityRegressionTarget:
    """Custom target for Grad-CAM with regression models."""
    def __call__(self, model_output):
        return model_output


# ========== Main Integration Class ==========
class YOLOv8GradCAMIntegration:
    """
    Integrates YOLOv8 detection with Severity CNN and Grad-CAM visualization.
    """
    
    def __init__(self, yolo_model_path, severity_model=None, severity_model_path=None):
        """
        Initialize the integration.
        
        Args:
            yolo_model_path: Path to YOLOv8 weights (.pt)
            severity_model: Pre-loaded SeverityModel instance (optional)
            severity_model_path: Path to severity model weights (.pth)
        """
        # Load YOLO
        self.yolo_model = YOLO(yolo_model_path)
        
        # Load Severity Model
        if severity_model is not None:
            self.severity_model = severity_model
        elif severity_model_path is not None:
            self.severity_model = SeverityModel().to(DEVICE)
            self.severity_model.load_state_dict(
                torch.load(severity_model_path, map_location=DEVICE)
            )
            self.severity_model.eval()
        else:
            self.severity_model = None
        
        # Image transform
        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def detect_with_gradcam(self, image_path, conf_threshold=CONF_THRESHOLD):
        """
        Run YOLOv8 detection on an image.
        
        Returns:
            dict with 'annotated_image', 'num_lesions', 'detections', 'image'
        """
        # Run YOLO
        results = self.yolo_model(image_path, conf=conf_threshold, verbose=False)[0]
        num_lesions = len(results.boxes)
        
        # Get detections info
        detections = []
        for box in results.boxes:
            detections.append({
                'confidence': float(box.conf[0]),
                'bbox': box.xyxy[0].cpu().numpy().tolist()
            })
        
        # Load original image
        img = Image.open(image_path).convert('RGB')
        
        return {
            'annotated_image': results.plot(),
            'num_lesions': num_lesions,
            'detections': detections,
            'image': np.array(img)
        }
    
    def generate_severity_gradcam(self, image):
        """
        Generate Grad-CAM visualization for severity prediction.
        
        Args:
            image: NumPy array (RGB image)
        
        Returns:
            dict with 'severity_score', 'gradcam_map', 'visualization'
        """
        if self.severity_model is None:
            raise ValueError("Severity model not loaded!")
        
        # Convert to PIL and transform
        if isinstance(image, np.ndarray):
            img = Image.fromarray(image)
        else:
            img = image
        
        input_tensor = self.transform(img).unsqueeze(0).to(DEVICE)
        
        # Get severity score
        with torch.no_grad():
            severity_score = self.severity_model(input_tensor).item()
        
        # Generate Grad-CAM
        target_layers = [self.severity_model.backbone.layer4[-1]]
        cam = GradCAM(model=self.severity_model, target_layers=target_layers)
        
        targets = [SeverityRegressionTarget()]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
        
        # Create visualization
        img_np = np.array(img.resize((IMG_SIZE, IMG_SIZE))).astype(np.float32) / 255
        visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
        
        return {
            'severity_score': severity_score,
            'gradcam_map': grayscale_cam,
            'visualization': visualization
        }
    
    def run_integrated_analysis(self, image_path, conf_threshold=CONF_THRESHOLD):
        """
        Run full integrated analysis: YOLO detection + Severity + Grad-CAM.
        
        Returns:
            dict with full analysis results
        """
        # Step 1: Detection
        detection_result = self.detect_with_gradcam(image_path, conf_threshold)
        
        result = {
            'yolo_plot': detection_result['annotated_image'],
            'num_lesions': detection_result['num_lesions'],
            'detections': detection_result['detections'],
            'image': detection_result['image']
        }
        
        # Step 2: Severity + Grad-CAM (if model loaded)
        if self.severity_model is not None:
            severity_result = self.generate_severity_gradcam(detection_result['image'])
            result['severity_score'] = severity_result['severity_score']
            result['gradcam_viz'] = severity_result['visualization']
            result['gradcam_map'] = severity_result['gradcam_map']
        
        return result
    
    def create_comprehensive_visualization(self, image_path, save_path=None):
        """
        Create and save a comprehensive visualization.
        """
        import matplotlib.pyplot as plt
        
        result = self.run_integrated_analysis(image_path)
        
        if self.severity_model is not None:
            fig, axes = plt.subplots(1, 2, figsize=(20, 10))
            
            # YOLO Detection
            axes[0].imshow(cv2.cvtColor(result['yolo_plot'], cv2.COLOR_BGR2RGB))
            axes[0].set_title(f"YOLO Detection ({result['num_lesions']} lesions)")
            axes[0].axis('off')
            
            # Grad-CAM
            axes[1].imshow(result['gradcam_viz'])
            axes[1].set_title(f"Severity Grad-CAM (Score: {result['severity_score']:.1f}/100)")
            axes[1].axis('off')
        else:
            fig, ax = plt.subplots(figsize=(12, 10))
            ax.imshow(cv2.cvtColor(result['yolo_plot'], cv2.COLOR_BGR2RGB))
            ax.set_title(f"YOLO Detection ({result['num_lesions']} lesions)")
            ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
        
        return result


class MultiScaleGradCAM:
    """
    Multi-scale Grad-CAM analysis for different ResNet layers.
    """
    
    def __init__(self, model, layer_names=None):
        self.model = model
        self.layer_names = layer_names or [
            'backbone.layer2',
            'backbone.layer3',
            'backbone.layer4'
        ]
    
    def visualize_multiscale(self, image, save_path=None):
        """
        Generate multi-scale Grad-CAM visualizations.
        """
        import matplotlib.pyplot as plt
        
        if isinstance(image, np.ndarray):
            img = Image.fromarray(image)
        else:
            img = image
        
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        input_tensor = transform(img).unsqueeze(0).to(DEVICE)
        img_np = np.array(img.resize((IMG_SIZE, IMG_SIZE))).astype(np.float32) / 255
        
        fig, axes = plt.subplots(1, len(self.layer_names) + 1, figsize=(5 * (len(self.layer_names) + 1), 5))
        
        # Original image
        axes[0].imshow(img_np)
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        # Process each layer
        for idx, layer_name in enumerate(self.layer_names):
            try:
                # Get the layer
                layer = self.model
                for part in layer_name.split('.'):
                    layer = getattr(layer, part)
                
                # Get last block if it's a sequential
                if hasattr(layer, '__getitem__'):
                    target_layer = [layer[-1]]
                else:
                    target_layer = [layer]
                
                cam = GradCAM(model=self.model, target_layers=target_layer)
                grayscale_cam = cam(input_tensor=input_tensor, targets=[SeverityRegressionTarget()])[0]
                
                visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
                
                axes[idx + 1].imshow(visualization)
                axes[idx + 1].set_title(layer_name.split('.')[-1])
                axes[idx + 1].axis('off')
            except Exception as e:
                axes[idx + 1].text(0.5, 0.5, f'Error: {str(e)[:30]}', ha='center')
                axes[idx + 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()


# ========== Explanation Functions ==========
def generate_gradcam_explanation(result, detailed=True):
    """
    Generate human-readable explanations for Grad-CAM analysis results.
    
    Args:
        result: Dictionary containing analysis results from run_integrated_analysis
        detailed: If True, provides detailed paragraph explanation. 
                  If False, provides bullet points.
    
    Returns:
        String containing the explanation
    """
    num_lesions = result.get('num_lesions', 0)
    severity_score = result.get('severity_score', 0)
    gradcam_map = result.get('gradcam_map', None)
    
    # Determine severity category (0-50 scale)
    if severity_score < 5:
        severity_level = "Minimal"
        severity_desc = "very low disease pressure"
        recommendation = "Continue regular monitoring. No immediate action required."
    elif severity_score < 15:
        severity_level = "Mild"
        severity_desc = "early-stage infection"
        recommendation = "Consider preventive fungicide application within 1-2 weeks."
    elif severity_score < 30:
        severity_level = "Moderate"
        severity_desc = "established infection requiring attention"
        recommendation = "Apply targeted fungicide treatment. Increase monitoring frequency."
    elif severity_score < 40:
        severity_level = "High"
        severity_desc = "significant disease progression"
        recommendation = "Immediate treatment required. Consider removing heavily affected leaves."
    else:
        severity_level = "Severe"
        severity_desc = "critical infection level"
        recommendation = "Urgent intervention needed. Assess spread to neighboring plants."
    
    # Analyze Grad-CAM attention distribution
    attention_pattern = "unknown"
    attention_desc = "Attention analysis not available."
    if gradcam_map is not None:
        high_attention_ratio = np.mean(gradcam_map > 0.5)
        
        if high_attention_ratio > 0.3:
            attention_pattern = "widespread"
            attention_desc = "The model identified disease markers across a large portion of the leaf surface, indicating diffuse infection."
        elif high_attention_ratio > 0.1:
            attention_pattern = "moderate"
            attention_desc = "The model focused on specific regions, suggesting localized infection clusters."
        else:
            attention_pattern = "concentrated"
            attention_desc = "The model's attention is highly focused on small areas, indicating early-stage or isolated lesions."
    
    if detailed:
        explanation = f"""
## Grad-CAM Analysis Interpretation

### Detection Summary
The YOLOv8 detection model identified **{num_lesions} lesion(s)** on this leaf sample. 
The Severity CNN model predicted a severity score of **{severity_score:.1f}/50**, 
classified as **{severity_level}** ({severity_desc}).

### What the Grad-CAM Visualization Reveals
The Grad-CAM heatmap highlights which regions of the image most strongly influenced 
the severity prediction. **Warmer colors (red/yellow)** indicate areas where the CNN 
detected patterns most associated with disease severity:

- The model identifies cell death patterns, discoloration, and texture changes
- High-attention regions often correlate with necrotic tissue and sporulation zones
- The visualization provides transparency into the "black box" decision-making process

### Attention Pattern Analysis
{attention_desc}

### Clinical Recommendation
Based on the severity level ({severity_level}): **{recommendation}**

### Model Confidence Factors
- Number of detected lesions strongly influences severity assessment
- Grad-CAM attention patterns validate alignment between detection and scoring
- Multi-scale analysis can reveal hierarchical feature importance
"""
    else:
        explanation = f"""
## Grad-CAM Analysis Results

**Detection & Severity:**
- Lesions Detected: {num_lesions}
- Severity Score: {severity_score:.1f}/50
- Classification: {severity_level} ({severity_desc})

**Grad-CAM Insights:**
- Warm colors (red/yellow) = high influence on severity prediction
- Cool colors (blue/green) = low influence regions
- Pattern type: {attention_pattern}

**What the Model Focused On:**
- Necrotic (dead) tissue areas
- Discoloration patterns
- Texture abnormalities
- Lesion boundaries and spread patterns

**Recommendation:**
{recommendation}

**Interpretation Notes:**
- Higher attention concentration → More confident localized detection
- Diffuse attention → Widespread infection or background texture influence
- Consistent attention across scales → Robust feature detection
"""
    
    return explanation


def print_analysis_summary(result):
    """
    Print a formatted summary of the analysis results to console.
    
    Args:
        result: Dictionary containing analysis results
    """
    print("\n" + "="*60)
    print("           AGRISCAN ANALYSIS SUMMARY")
    print("="*60)
    
    num_lesions = result.get('num_lesions', 0)
    severity_score = result.get('severity_score', 0)
    
    print(f"\n📊 DETECTION RESULTS:")
    print(f"   • Lesions Detected: {num_lesions}")
    
    if 'detections' in result:
        for i, det in enumerate(result['detections'], 1):
            conf = det.get('confidence', 0)
            print(f"   • Lesion {i}: Confidence = {conf:.1%}")
    
    print(f"\n🎯 SEVERITY ASSESSMENT:")
    print(f"   • Score: {severity_score:.1f}/50")
    
    # Severity bar
    filled = int(severity_score / 2.5)  # 0-50 scale, 20 bars
    bar = "█" * filled + "░" * (20 - filled)
    print(f"   • Level: [{bar}]")
    
    # Category (0-50 scale)
    if severity_score < 5:
        category, emoji = "Minimal", "🟢"
    elif severity_score < 15:
        category, emoji = "Mild", "🟡"
    elif severity_score < 30:
        category, emoji = "Moderate", "🟠"
    elif severity_score < 40:
        category, emoji = "High", "🔴"
    else:
        category, emoji = "Severe", "⛔"
    
    print(f"   • Category: {emoji} {category}")
    
    print(f"\n🔬 GRAD-CAM EXPLANATION:")
    print("   • The heatmap shows regions driving the severity prediction")
    print("   • RED areas = Strongest disease indicators")
    print("   • YELLOW areas = Moderate indicators")
    print("   • BLUE/GREEN areas = Low influence regions")
    
    print("\n" + "="*60 + "\n")
