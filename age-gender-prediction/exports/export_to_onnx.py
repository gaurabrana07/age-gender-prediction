#!/usr/bin/env python3
"""
ONNX Export Module.

This module handles exporting the PyTorch model to ONNX format
with optimization and quantization options.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple
import logging

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.model import AgeGenderModel, create_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ONNXExporter:
    """
    Export PyTorch models to ONNX format.
    
    Features:
    - Dynamic or fixed input shapes
    - Optimization
    - Quantization (INT8)
    """
    
    def __init__(
        self,
        model: nn.Module,
        input_size: Tuple[int, int] = (224, 224),
        opset_version: int = 14
    ):
        """
        Initialize exporter.
        
        Args:
            model: PyTorch model to export
            input_size: Input image size (H, W)
            opset_version: ONNX opset version
        """
        self.model = model
        self.input_size = input_size
        self.opset_version = opset_version
        
        # Put model in eval mode
        self.model.eval()
    
    def export(
        self,
        output_path: str,
        dynamic_batch: bool = True,
        simplify: bool = True,
        optimize: bool = True
    ) -> str:
        """
        Export model to ONNX.
        
        Args:
            output_path: Path for output ONNX file
            dynamic_batch: Use dynamic batch size
            simplify: Simplify the ONNX graph
            optimize: Apply optimizations
            
        Returns:
            Path to exported model
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create dummy input
        dummy_input = torch.randn(1, 3, *self.input_size)
        
        if next(self.model.parameters()).is_cuda:
            dummy_input = dummy_input.cuda()
        
        # Dynamic axes for batch size
        dynamic_axes = {}
        if dynamic_batch:
            dynamic_axes = {
                'input': {0: 'batch_size'},
                'age': {0: 'batch_size'},
                'gender': {0: 'batch_size'}
            }
        
        # Export
        logger.info(f"Exporting model to {output_path}")
        
        # Wrapper to handle multi-output
        class ONNXWrapper(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
            
            def forward(self, x):
                output = self.model(x)
                return output['age'], output['gender']
        
        wrapped_model = ONNXWrapper(self.model)
        wrapped_model.eval()
        
        torch.onnx.export(
            wrapped_model,
            dummy_input,
            str(output_path),
            export_params=True,
            opset_version=self.opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['age', 'gender'],
            dynamic_axes=dynamic_axes,
            verbose=False
        )
        
        logger.info(f"Exported base ONNX model")
        
        # Simplify if requested
        if simplify:
            try:
                import onnx
                from onnxsim import simplify as onnx_simplify
                
                model_onnx = onnx.load(str(output_path))
                model_simp, check = onnx_simplify(model_onnx)
                
                if check:
                    onnx.save(model_simp, str(output_path))
                    logger.info("Simplified ONNX model")
                else:
                    logger.warning("Simplification check failed, keeping original")
                    
            except ImportError:
                logger.warning("onnxsim not installed, skipping simplification")
        
        # Optimize if requested
        if optimize:
            self._optimize_onnx(output_path)
        
        # Print model info
        self._print_model_info(output_path)
        
        return str(output_path)
    
    def _optimize_onnx(self, model_path: Path):
        """Apply ONNX optimizations."""
        try:
            import onnx
            from onnxruntime.transformers import optimizer
            
            # Load model
            model = onnx.load(str(model_path))
            
            # Basic optimizations through ONNX Runtime
            optimized_path = model_path.with_suffix('.optimized.onnx')
            
            from onnxruntime import InferenceSession, SessionOptions, GraphOptimizationLevel
            
            options = SessionOptions()
            options.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL
            options.optimized_model_filepath = str(optimized_path)
            
            # Create session to trigger optimization
            session = InferenceSession(str(model_path), options)
            
            if optimized_path.exists():
                # Replace original with optimized
                import shutil
                shutil.move(str(optimized_path), str(model_path))
                logger.info("Applied ONNX optimizations")
            
        except Exception as e:
            logger.warning(f"Optimization failed: {e}")
    
    def _print_model_info(self, model_path: Path):
        """Print model information."""
        import os
        
        size_mb = os.path.getsize(model_path) / 1024 / 1024
        
        logger.info(f"\nExported Model Info:")
        logger.info(f"  Path: {model_path}")
        logger.info(f"  Size: {size_mb:.2f} MB")
        logger.info(f"  Input shape: (batch, 3, {self.input_size[0]}, {self.input_size[1]})")
        logger.info(f"  Outputs: age (batch,), gender (batch, 2)")


def quantize_onnx(
    input_path: str,
    output_path: Optional[str] = None,
    quant_type: str = 'dynamic'
) -> str:
    """
    Quantize ONNX model to reduce size and improve inference speed.
    
    Args:
        input_path: Path to input ONNX model
        output_path: Path for quantized model
        quant_type: Quantization type ('dynamic', 'static')
        
    Returns:
        Path to quantized model
    """
    from onnxruntime.quantization import quantize_dynamic, quantize_static
    from onnxruntime.quantization import QuantType
    
    input_path = Path(input_path)
    
    if output_path is None:
        output_path = input_path.with_suffix('.quantized.onnx')
    else:
        output_path = Path(output_path)
    
    logger.info(f"Quantizing model: {quant_type}")
    
    if quant_type == 'dynamic':
        quantize_dynamic(
            str(input_path),
            str(output_path),
            weight_type=QuantType.QUInt8
        )
    else:
        # Static quantization requires calibration data
        # This is a simplified version
        logger.warning("Static quantization requires calibration data")
        quantize_dynamic(
            str(input_path),
            str(output_path),
            weight_type=QuantType.QUInt8
        )
    
    # Print size comparison
    import os
    original_size = os.path.getsize(input_path) / 1024 / 1024
    quantized_size = os.path.getsize(output_path) / 1024 / 1024
    
    logger.info(f"Original size: {original_size:.2f} MB")
    logger.info(f"Quantized size: {quantized_size:.2f} MB")
    logger.info(f"Compression ratio: {original_size / quantized_size:.2f}x")
    
    return str(output_path)


def export_model(
    checkpoint_path: str,
    output_dir: str = 'exports',
    quantize: bool = True,
    optimize: bool = True
) -> dict:
    """
    Main export function.
    
    Args:
        checkpoint_path: Path to PyTorch checkpoint
        output_dir: Output directory
        quantize: Whether to quantize the model
        optimize: Whether to optimize the model
        
    Returns:
        Dictionary with paths to exported models
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = create_model(
        backbone='efficientnet_b0',
        pretrained=False,
        device='cpu'  # Export on CPU for compatibility
    )
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    logger.info(f"Loaded model from {checkpoint_path}")
    
    # Export to ONNX
    exporter = ONNXExporter(model)
    
    onnx_path = output_dir / 'model.onnx'
    exporter.export(
        str(onnx_path),
        dynamic_batch=True,
        simplify=True,
        optimize=optimize
    )
    
    result = {'onnx': str(onnx_path)}
    
    # Quantize if requested
    if quantize:
        quantized_path = quantize_onnx(str(onnx_path))
        result['onnx_quantized'] = quantized_path
    
    logger.info("\nExport complete!")
    logger.info(f"Files saved to: {output_dir}")
    
    return result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--output-dir", type=str, default="exports",
                        help="Output directory")
    parser.add_argument("--no-quantize", action="store_true",
                        help="Skip quantization")
    parser.add_argument("--no-optimize", action="store_true",
                        help="Skip optimization")
    
    args = parser.parse_args()
    
    result = export_model(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        quantize=not args.no_quantize,
        optimize=not args.no_optimize
    )
    
    print("\nExported models:")
    for name, path in result.items():
        print(f"  {name}: {path}")
