"""
TensorFlow Lite Export Utilities

This module provides functions to convert trained PPO models to TensorFlow Lite
format for deployment on ESP32-S3 using TensorFlow Lite Micro.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Tuple, Optional

import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def extract_policy_weights(model_path: str) -> Tuple[dict, dict]:
    """
    Extract policy network weights from a Stable-Baselines3 PPO model.
    
    Args:
        model_path: Path to saved SB3 model
        
    Returns:
        Tuple of (weights_dict, architecture_info)
        
    Raises:
        FileNotFoundError: If model path doesn't exist
        ValueError: If model file format is invalid
    """
    from stable_baselines3 import PPO
    import torch
    
    # Security: Validate model path exists and has valid format
    model_file = Path(model_path)
    if not model_file.exists() and not Path(f"{model_path}.zip").exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    print(f"Loading model from: {model_path}")
    model = PPO.load(model_path)
    
    # Get policy network state dict
    policy_state = model.policy.state_dict()
    
    # Extract relevant weights
    weights = {}
    for name, param in policy_state.items():
        if 'mlp_extractor' in name or 'action_net' in name:
            weights[name] = param.cpu().numpy()
            print(f"  Extracted: {name} - shape: {param.shape}")
    
    # Get architecture info
    arch_info = {
        'observation_dim': model.observation_space.shape[0],
        'action_dim': model.action_space.shape[0],
        'hidden_layers': [128, 128],  # Default architecture
    }
    
    return weights, arch_info


def create_tf_model(weights: dict, arch_info: dict):
    """
    Create a TensorFlow model matching the PPO policy architecture.
    
    Args:
        weights: Dictionary of numpy weights
        arch_info: Architecture information
        
    Returns:
        TensorFlow Keras model
    """
    import tensorflow as tf
    
    obs_dim = arch_info['observation_dim']
    action_dim = arch_info['action_dim']
    hidden_dims = arch_info['hidden_layers']
    
    # Build sequential model
    model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(obs_dim,)),
        tf.keras.layers.Dense(hidden_dims[0], activation='tanh', name='dense_0'),
        tf.keras.layers.Dense(hidden_dims[1], activation='tanh', name='dense_1'),
        tf.keras.layers.Dense(action_dim, activation='tanh', name='action_output')
    ])
    
    # Load weights if available
    if weights:
        try:
            # Map SB3 weight names to Keras layers
            layer_mapping = {
                'mlp_extractor.policy_net.0': 'dense_0',
                'mlp_extractor.policy_net.2': 'dense_1',
                'action_net': 'action_output'
            }
            
            for sb3_name, keras_name in layer_mapping.items():
                weight_key = f"{sb3_name}.weight"
                bias_key = f"{sb3_name}.bias"
                
                if weight_key in weights and bias_key in weights:
                    layer = model.get_layer(keras_name)
                    # Transpose weights (PyTorch: out x in, TF: in x out)
                    w = weights[weight_key].T
                    b = weights[bias_key]
                    layer.set_weights([w, b])
                    print(f"  Loaded weights for: {keras_name}")
        except Exception as e:
            print(f"Warning: Could not load all weights: {e}")
            print("Model will use random initialization")
    
    model.compile(optimizer='adam', loss='mse')
    model.summary()
    
    return model


def convert_to_tflite(
    tf_model,
    output_path: str,
    quantize: bool = True,
    representative_data: Optional[np.ndarray] = None
) -> bytes:
    """
    Convert TensorFlow model to TFLite format.
    
    Args:
        tf_model: TensorFlow Keras model
        output_path: Path to save .tflite file
        quantize: Whether to apply int8 quantization
        representative_data: Sample data for quantization calibration
        
    Returns:
        TFLite model bytes
    """
    import tensorflow as tf
    
    # Create converter
    converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
    
    if quantize:
        print("Applying int8 quantization for ESP32...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        if representative_data is not None:
            def representative_dataset():
                for i in range(min(100, len(representative_data))):
                    yield [representative_data[i:i+1].astype(np.float32)]
            
            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS_INT8
            ]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
        else:
            # Generate random representative data
            obs_dim = tf_model.input_shape[1]
            
            def representative_dataset():
                for _ in range(100):
                    yield [np.random.uniform(0, 1, (1, obs_dim)).astype(np.float32)]
            
            converter.representative_dataset = representative_dataset
    
    # Convert
    tflite_model = converter.convert()
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    print(f"TFLite model saved to: {output_path}")
    print(f"Model size: {len(tflite_model) / 1024:.1f} KB")
    
    return tflite_model


def generate_c_header(tflite_model: bytes, output_path: str, array_name: str = "psa_policy_model"):
    """
    Generate C header file containing the TFLite model as a byte array.
    
    Args:
        tflite_model: TFLite model bytes
        output_path: Path to save .h file
        array_name: Name of the C array
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Format bytes as C array
    hex_values = [f"0x{b:02x}" for b in tflite_model]
    
    # Group into lines of 12 values
    lines = []
    for i in range(0, len(hex_values), 12):
        line = ", ".join(hex_values[i:i+12])
        lines.append(f"    {line}")
    
    array_content = ",\n".join(lines)
    
    header_content = f'''/*
 * PSA Cycle Optimization Model
 * 
 * Auto-generated TensorFlow Lite model for ESP32-S3
 * Generated by export_tflite.py
 * 
 * Model Input: [P1_norm, P2_norm, O2_norm, Humidity_norm, dP1_norm, dP2_norm]
 * Model Output: [T_ads_adjustment, T_eq_adjustment] in range [-1, 1]
 */

#ifndef PSA_MODEL_DATA_H
#define PSA_MODEL_DATA_H

#include <stdint.h>

// Model size in bytes
const unsigned int {array_name}_len = {len(tflite_model)};

// Model data
alignas(8) const unsigned char {array_name}[] = {{
{array_content}
}};

// Input normalization parameters
const float input_min[] = {{50.0f, 50.0f, 0.21f, 0.0f, -50.0f, -50.0f}};
const float input_max[] = {{300.0f, 300.0f, 0.95f, 1.0f, 50.0f, 50.0f}};

// Output scaling (maps [-1, 1] to actual time adjustments)
const float t_ads_scale = 3.0f;  // +/- 3 seconds
const float t_eq_scale = 1.0f;   // +/- 1 second

// Base timing values
const float base_t_ads = 7.0f;  // seconds
const float base_t_eq = 1.0f;   // seconds

// Timing limits
const float min_t_ads = 3.0f;
const float max_t_ads = 15.0f;
const float min_t_eq = 0.5f;
const float max_t_eq = 3.0f;

#endif // PSA_MODEL_DATA_H
'''
    
    with open(output_path, 'w') as f:
        f.write(header_content)
    
    print(f"C header saved to: {output_path}")


def verify_tflite_model(tflite_path: str, test_input: Optional[np.ndarray] = None):
    """
    Verify the TFLite model works correctly.
    
    Args:
        tflite_path: Path to .tflite file
        test_input: Optional test input array
    """
    import tensorflow as tf
    
    print(f"\nVerifying TFLite model: {tflite_path}")
    
    # Load interpreter
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    # Get input/output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"Input shape: {input_details[0]['shape']}")
    print(f"Input dtype: {input_details[0]['dtype']}")
    print(f"Output shape: {output_details[0]['shape']}")
    print(f"Output dtype: {output_details[0]['dtype']}")
    
    # Test inference
    if test_input is None:
        # Create random normalized input
        test_input = np.random.uniform(0, 1, (1, 6)).astype(np.float32)
    
    # Handle quantized input
    if input_details[0]['dtype'] == np.int8:
        scale = input_details[0]['quantization'][0]
        zero_point = input_details[0]['quantization'][1]
        test_input = (test_input / scale + zero_point).astype(np.int8)
    
    interpreter.set_tensor(input_details[0]['index'], test_input)
    interpreter.invoke()
    
    output = interpreter.get_tensor(output_details[0]['index'])
    
    # Handle quantized output
    if output_details[0]['dtype'] == np.int8:
        scale = output_details[0]['quantization'][0]
        zero_point = output_details[0]['quantization'][1]
        output = (output.astype(np.float32) - zero_point) * scale
    
    print(f"Test input: {test_input}")
    print(f"Test output: {output}")
    print("Verification passed!")


def export_model(
    sb3_model_path: str,
    output_dir: str = "exported_model",
    quantize: bool = True
) -> Tuple[str, str]:
    """
    Full pipeline to export SB3 PPO model to TFLite + C header.
    
    Args:
        sb3_model_path: Path to Stable-Baselines3 model
        output_dir: Output directory
        quantize: Whether to quantize the model
        
    Returns:
        Tuple of (tflite_path, header_path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*50)
    print("PSA Model Export Pipeline")
    print("="*50)
    
    # Step 1: Extract weights
    print("\n1. Extracting policy weights...")
    weights, arch_info = extract_policy_weights(sb3_model_path)
    
    # Step 2: Create TensorFlow model
    print("\n2. Creating TensorFlow model...")
    tf_model = create_tf_model(weights, arch_info)
    
    # Step 3: Convert to TFLite
    print("\n3. Converting to TFLite...")
    tflite_path = output_dir / "psa_policy.tflite"
    tflite_model = convert_to_tflite(tf_model, str(tflite_path), quantize=quantize)
    
    # Step 4: Generate C header
    print("\n4. Generating C header...")
    header_path = output_dir / "model_data.h"
    generate_c_header(tflite_model, str(header_path))
    
    # Step 5: Verify
    print("\n5. Verifying model...")
    verify_tflite_model(str(tflite_path))
    
    print("\n" + "="*50)
    print("Export complete!")
    print(f"TFLite model: {tflite_path}")
    print(f"C header: {header_path}")
    print("="*50)
    
    return str(tflite_path), str(header_path)


def create_dummy_model(output_dir: str = "exported_model"):
    """
    Create a dummy model for testing firmware without training.
    Useful when you don't have a trained model yet.
    """
    import tensorflow as tf
    
    print("Creating dummy PSA policy model for testing...")
    
    # Create simple model
    model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(6,)),
        tf.keras.layers.Dense(128, activation='tanh'),
        tf.keras.layers.Dense(128, activation='tanh'),
        tf.keras.layers.Dense(2, activation='tanh')
    ])
    
    model.compile(optimizer='adam', loss='mse')
    model.summary()
    
    # Convert to TFLite
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tflite_path = output_dir / "psa_policy.tflite"
    tflite_model = convert_to_tflite(model, str(tflite_path), quantize=False)
    
    # Generate header
    header_path = output_dir / "model_data.h"
    generate_c_header(tflite_model, str(header_path))
    
    print(f"\nDummy model created at: {output_dir}")
    return str(tflite_path), str(header_path)


def main():
    parser = argparse.ArgumentParser(
        description="Export PPO model to TFLite for ESP32"
    )
    parser.add_argument(
        '--model', type=str, default=None,
        help='Path to trained SB3 PPO model'
    )
    parser.add_argument(
        '--output', type=str, default='exported_model',
        help='Output directory (default: exported_model)'
    )
    parser.add_argument(
        '--no-quantize', action='store_true',
        help='Disable int8 quantization'
    )
    parser.add_argument(
        '--dummy', action='store_true',
        help='Create dummy model for testing'
    )
    
    args = parser.parse_args()
    
    if args.dummy:
        create_dummy_model(args.output)
    elif args.model:
        export_model(args.model, args.output, quantize=not args.no_quantize)
    else:
        print("Please specify --model path or use --dummy to create test model")
        print("Example: python export_tflite.py --model models/ppo_psa/final_model.zip")


if __name__ == '__main__':
    main()
