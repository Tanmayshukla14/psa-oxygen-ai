/*
 * Standard Controller Implementation
 * 
 * Fixed "Golden Cycle" controller for Standard Mode operation.
 */

#include "standard_controller.h"

void StandardController::begin() {
    // Initialize with default Golden Cycle values
    goldenTads = GOLDEN_CYCLE_T_ADS;
    goldenTeq = GOLDEN_CYCLE_T_EQ;
    
    cycleStartTime = millis();
    halfCycleCount = 0;
    
    Serial.println("Standard controller initialized");
    Serial.printf("  Golden Cycle: %.1fs ads / %.1fs eq\n", goldenTads, goldenTeq);
}

PSAState StandardController::runCycle(ValveController* valveController) {
    // Run the fixed Golden Cycle timing
    return valveController->runCycle(goldenTads, goldenTeq);
}

void StandardController::setTiming(float t_ads, float t_eq) {
    // Validate timing parameters
    if (t_ads >= MIN_T_ADS && t_ads <= MAX_T_ADS) {
        goldenTads = t_ads;
    }
    
    if (t_eq >= MIN_T_EQ && t_eq <= MAX_T_EQ) {
        goldenTeq = t_eq;
    }
    
    Serial.printf("Golden Cycle updated: %.1fs ads / %.1fs eq\n", goldenTads, goldenTeq);
}
