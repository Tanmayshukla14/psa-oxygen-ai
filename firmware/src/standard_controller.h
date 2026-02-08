/*
 * Standard Controller Header
 * 
 * Fixed "Golden Cycle" controller for Standard Mode operation.
 */

#ifndef STANDARD_CONTROLLER_H
#define STANDARD_CONTROLLER_H

#include <Arduino.h>
#include "config.h"
#include "valve_controller.h"

/**
 * Standard Controller Class
 * 
 * Implements a fixed-timing "Golden Cycle" for the PSA system.
 * Used as fallback when AI mode is disabled or during manual override.
 */
class StandardController {
public:
    /**
     * Initialize the standard controller
     */
    void begin();
    
    /**
     * Run the Golden Cycle
     * @param valveController Pointer to valve controller
     * @return Current PSA state
     */
    PSAState runCycle(ValveController* valveController);
    
    /**
     * Get current Golden Cycle timing
     */
    float getTads() const { return goldenTads; }
    float getTeq() const { return goldenTeq; }
    
    /**
     * Update Golden Cycle timing (for calibration)
     */
    void setTiming(float t_ads, float t_eq);
    
private:
    // Fixed timing values
    float goldenTads;
    float goldenTeq;
    
    // Cycle tracking
    unsigned long cycleStartTime;
    int halfCycleCount;
};

#endif // STANDARD_CONTROLLER_H
