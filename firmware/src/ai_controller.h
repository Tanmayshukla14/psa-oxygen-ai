/*
 * AI Controller Header
 * 
 * TensorFlow Lite Micro inference for adaptive PSA cycle timing.
 */

#ifndef AI_CONTROLLER_H
#define AI_CONTROLLER_H

#include <Arduino.h>
#include "config.h"
#include "sensors.h"

/**
 * AI inference output structure
 */
struct AIOutput {
    float t_ads;     // Recommended adsorption time (seconds)
    float t_eq;      // Recommended equalization time (seconds)
    bool valid;      // True if inference succeeded
};

/**
 * AI Controller Class
 * 
 * Uses TensorFlow Lite Micro to run the trained PPO policy.
 */
class AIController {
public:
    /**
     * Initialize the AI controller and load model
     * @return true if initialization successful
     */
    bool begin();
    
    /**
     * Run inference with current sensor data
     * @param sensors Current sensor readings
     * @return AIOutput with recommended timing
     */
    AIOutput infer(const SensorData& sensors);
    
    /**
     * Check if AI controller is ready
     */
    bool isReady() const { return modelLoaded; }
    
    /**
     * Get model information
     */
    void printModelInfo() const;
    
private:
    bool modelLoaded;
    
    // Current timing values (accumulated adjustments)
    float currentTads;
    float currentTeq;
    
    // TensorFlow Lite internals (opaque pointers)
    void* interpreter;
    void* model;
    void* tensorArena;
    
    // Arena size for TF Lite Micro
    static const int TENSOR_ARENA_SIZE = 8 * 1024;  // 8KB
    
    /**
     * Normalize sensor inputs for the model
     */
    void normalizeInputs(const SensorData& sensors, float* inputs);
    
    /**
     * Interpret model outputs
     */
    void interpretOutputs(const float* outputs, float& t_ads_adj, float& t_eq_adj);
    
    /**
     * Clamp timing values to valid range
     */
    float clampTiming(float value, float min_val, float max_val);
};

#endif // AI_CONTROLLER_H
